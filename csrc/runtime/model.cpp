#include "tinyserve/model.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/gemm.h"
#include "tinyserve/kernels.h"

namespace {

std::vector<float> download_half(const half* p, size_t n) {
    std::vector<half> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
    return f;
}

std::vector<float> download_float(const float* p, size_t n) {
    std::vector<float> f(n);
    CUDA_CHECK(cudaMemcpy(f.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return f;
}

}  // namespace

GPT2Model::GPT2Model(const std::string& weights_path, int max_tokens)
    : max_tokens_(max_tokens), w_(load_gpt2_weights(weights_path, cfg_)) {
    if (max_tokens < 1 || max_tokens > cfg_.max_seq)
        throw std::invalid_argument("GPT2Model: max_tokens must be in [1, 1024]");
    CUBLAS_CHECK(cublasCreate(&cublas_));

    const size_t N = max_tokens, C = cfg_.n_embd, F = cfg_.mlp_hidden, H = cfg_.n_head,
                 V = cfg_.vocab_size;
    const size_t bytes = 2 * N * sizeof(int)          // ids, pos
                         + 7 * N * C * sizeof(half)   // x, ln, q, k, v, att, proj
                         + N * 3 * C * sizeof(half)   // qkv
                         + N * F * sizeof(half)       // fc
                         + H * N * N * sizeof(float)  // naive attention scores
                         + N * V * sizeof(float)      // logits (all positions, FP32)
                         + 16 * 256;                  // alignment slack
    arena_ = std::make_unique<DeviceArena>(bytes);
    auto halfs = [&](size_t n) { return static_cast<half*>(arena_->alloc(n * sizeof(half))); };
    ids_ = static_cast<int*>(arena_->alloc(N * sizeof(int)));
    pos_ = static_cast<int*>(arena_->alloc(N * sizeof(int)));
    x_ = halfs(N * C);
    ln_ = halfs(N * C);
    qkv_ = halfs(N * 3 * C);
    q_ = halfs(N * C);
    k_ = halfs(N * C);
    v_ = halfs(N * C);
    att_ = halfs(N * C);
    proj_ = halfs(N * C);
    fc_ = halfs(N * F);
    scores_ = static_cast<float*>(arena_->alloc(H * N * N * sizeof(float)));
    logits_ = static_cast<float*>(arena_->alloc(N * V * sizeof(float)));
}

GPT2Model::~GPT2Model() {
    if (cublas_) cublasDestroy(cublas_);
    free_gpt2_weights(w_);
}

// The forward pass of plan §8.2, for one sequence of T tokens.
void GPT2Model::run(const std::vector<int32_t>& ids, bool all_logits, Capture* capture) {
    const int T = static_cast<int>(ids.size());
    if (T < 1 || T > max_tokens_)
        throw std::invalid_argument("GPT2Model: sequence length must be in [1, max_tokens]");
    for (int32_t id : ids)
        if (id < 0 || id >= cfg_.vocab_size) throw std::invalid_argument("GPT2Model: bad token id");
    const int C = cfg_.n_embd, H = cfg_.n_head, D = cfg_.head_dim, F = cfg_.mlp_hidden,
              V = cfg_.vocab_size;
    const float eps = cfg_.ln_eps, q_scale = 1.f / std::sqrt(static_cast<float>(D));
    auto keep = [&](const char* name, const half* p, size_t n) {
        if (capture) (*capture)[name] = download_half(p, n);
    };

    std::vector<int32_t> pos(T);
    std::iota(pos.begin(), pos.end(), 0);
    CUDA_CHECK(cudaMemcpy(ids_, ids.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pos_, pos.data(), T * sizeof(int), cudaMemcpyHostToDevice));

    launch_embedding(ids_, pos_, w_.wte, w_.wpe, x_, T, C);
    keep("embed", x_, (size_t)T * C);
    launch_layernorm(x_, w_.layers[0].ln1_g, w_.layers[0].ln1_b, ln_, T, C, eps);
    keep("ln1_0", ln_, (size_t)T * C);

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& L = w_.layers[l];
        // Attention half: ln_ already holds LN1(x) for this layer.
        gemm_xw(cublas_, ln_, L.w_qkv, qkv_, T, C, 3 * C);
        launch_split_qkv(qkv_, L.b_qkv, q_, k_, v_, T, H, D, q_scale);
        launch_attention_naive(q_, k_, v_, att_, scores_, T, H, D);
        gemm_xw(cublas_, att_, L.w_attn_proj, proj_, T, C, C);
        // x += proj + b;  ln_ = LN2(x)
        launch_residual_bias_layernorm(x_, proj_, L.b_attn_proj, L.ln2_g, L.ln2_b, ln_, T, C, eps);

        // MLP half.
        gemm_xw(cublas_, ln_, L.w_fc, fc_, T, C, F);
        launch_bias_gelu(fc_, L.b_fc, T, F);
        gemm_xw(cublas_, fc_, L.w_mlp_proj, proj_, T, F, C);
        // x += proj + b;  ln_ = next layer's LN1(x), or the final ln_f after the last layer.
        const bool last = (l == cfg_.n_layer - 1);
        const half* g = last ? w_.lnf_g : w_.layers[l + 1].ln1_g;
        const half* b = last ? w_.lnf_b : w_.layers[l + 1].ln1_b;
        launch_residual_bias_layernorm(x_, proj_, L.b_mlp_proj, g, b, ln_, T, C, eps);
        if (capture) (*capture)["block_" + std::to_string(l)] = download_half(x_, (size_t)T * C);
    }
    keep("ln_f", ln_, (size_t)T * C);

    // LM head (tied weights): logits = ln_f(x) · wteᵀ. Without all_logits only the last
    // position is computed: for a T-token prompt that is T times less work (plan §8.2).
    if (all_logits)
        gemm_x_wT(cublas_, ln_, w_.wte, logits_, T, C, V);
    else
        gemm_x_wT(cublas_, ln_ + (size_t)(T - 1) * C, w_.wte, logits_, 1, C, V);
    CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<float> GPT2Model::forward_logits(const std::vector<int32_t>& ids, bool all_positions) {
    run(ids, all_positions, nullptr);
    const size_t rows = all_positions ? ids.size() : 1;
    return download_float(logits_, rows * cfg_.vocab_size);
}

std::map<std::string, std::vector<float>> GPT2Model::forward_debug(
    const std::vector<int32_t>& ids) {
    Capture capture;
    run(ids, /*all_logits=*/true, &capture);
    capture["logits"] = download_float(logits_, ids.size() * cfg_.vocab_size);
    return capture;
}

std::vector<int32_t> GPT2Model::generate_greedy(std::vector<int32_t> ids, int max_new_tokens,
                                                bool stop_at_eos) {
    std::vector<int32_t> out;
    for (int step = 0; step < max_new_tokens && (int)ids.size() < max_tokens_; ++step) {
        std::vector<float> logits = forward_logits(ids);
        // Greedy = pick the highest logit (first one on an exact tie, like torch.argmax).
        const int32_t next =
            static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        out.push_back(next);
        ids.push_back(next);
        if (stop_at_eos && next == cfg_.eos_token) break;
    }
    return out;
}
