#include "tinyserve/model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/gemm.h"
#include "tinyserve/kernels.h"
#include "tinyserve/nvtx.h"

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

// "layer_0" ... "layer_11", built once so NVTX ranges cost no allocation per step.
const char* layer_name(int l) {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (int i = 0; i < 64; ++i) v.push_back("layer_" + std::to_string(i));
        return v;
    }();
    return names[l].c_str();
}

}  // namespace

GPT2Model::GPT2Model(const std::string& weights_path, int max_tokens, int num_slots)
    : max_tokens_(max_tokens) {
    if (max_tokens < 1 || max_tokens > cfg_.max_seq)
        throw std::invalid_argument("GPT2Model: max_tokens must be in [1, 1024]");
    if (num_slots < 1) throw std::invalid_argument("GPT2Model: num_slots must be >= 1");
    w_ = load_gpt2_weights(weights_path, cfg_);
    try {
        // The KV cache holds max_tokens positions per slot (plan §10.1).
        kv_ = std::make_unique<KVCache>(cfg_.n_layer, num_slots, cfg_.n_head, max_tokens,
                                        cfg_.head_dim);
    } catch (...) {
        free_gpt2_weights(w_);  // the destructor won't run if the constructor throws
        throw;
    }
    CUBLAS_CHECK(cublasCreate(&cublas_));

    const size_t N = max_tokens, C = cfg_.n_embd, F = cfg_.mlp_hidden, H = cfg_.n_head,
                 V = cfg_.vocab_size;
    const size_t S = num_slots;
    const size_t bytes = S * sizeof(int)              // next_tok (argmax output)
                         + S * C * sizeof(half)       // last_hidden (gathered LM-head input)
                         + 5 * N * C * sizeof(half)   // x, ln, q, att, proj
                         + N * 3 * C * sizeof(half)   // qkv
                         + N * F * sizeof(half)       // fc
                         + H * N * N * sizeof(float)  // naive attention scores
                         + S * V * sizeof(float)      // logits, one row per sequence (FP32)
                         + 16 * 256;                  // alignment slack
    arena_ = std::make_unique<DeviceArena>(bytes);
    auto halfs = [&](size_t n) { return static_cast<half*>(arena_->alloc(n * sizeof(half))); };

    // Step metadata: one device block and its pinned host mirror (see model.h).
    meta_count_ = 3 * N + 3 * S;
    CUDA_CHECK(cudaMalloc(&meta_, meta_count_ * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&meta_host_, meta_count_ * sizeof(int)));
    ids_ = meta_;
    pos_ = meta_ + N;
    slot_ = meta_ + 2 * N;
    seq_slot_ = meta_ + 3 * N;
    seq_len_ = meta_ + 3 * N + S;
    last_idx_ = meta_ + 3 * N + 2 * S;

    next_tok_ = static_cast<int*>(arena_->alloc(S * sizeof(int)));
    last_hidden_ = halfs(S * C);
    x_ = halfs(N * C);
    ln_ = halfs(N * C);
    qkv_ = halfs(N * 3 * C);
    q_ = halfs(N * C);
    att_ = halfs(N * C);
    proj_ = halfs(N * C);
    fc_ = halfs(N * F);
    scores_ = static_cast<float*>(arena_->alloc(H * N * N * sizeof(float)));
    logits_ = static_cast<float*>(arena_->alloc(S * V * sizeof(float)));
}

GPT2Model::~GPT2Model() {
    if (debug_logits_) cudaFree(debug_logits_);
    if (meta_host_) cudaFreeHost(meta_host_);
    if (meta_) cudaFree(meta_);
    if (cublas_) cublasDestroy(cublas_);
    free_gpt2_weights(w_);
}

float* GPT2Model::debug_logits(int rows) {
    if (rows > debug_logits_rows_) {  // first use: allocate for the longest possible prompt
        if (cudaMalloc(&debug_logits_, (size_t)max_tokens_ * cfg_.vocab_size * sizeof(float)) !=
            cudaSuccess) {
            cudaGetLastError();  // clear the error so later CUDA calls are unaffected
            debug_logits_ = nullptr;
            throw std::runtime_error("GPT2Model: no GPU memory for the all-positions logits");
        }
        debug_logits_rows_ = max_tokens_;
    }
    return debug_logits_;
}

// The forward pass of plan §8.2 for one BatchPlan: N tokens in total, B sequences.
GPT2Model::Logits GPT2Model::run(const BatchPlan& plan, bool all_logits, Capture* capture) {
    validate_plan(plan, max_tokens_, kv_->num_slots(), cfg_.vocab_size);
    const int T = plan.num_tokens(), B = plan.num_seqs();  // T = N, all tokens of this step
    NvtxRange step_range(plan.is_prefill ? "prefill" : "decode");
    if (T > max_tokens_) throw std::invalid_argument("GPT2Model: more tokens than max_tokens");
    const int C = cfg_.n_embd, H = cfg_.n_head, D = cfg_.head_dim, F = cfg_.mlp_hidden,
              V = cfg_.vocab_size;
    const float eps = cfg_.ln_eps, q_scale = 1.f / std::sqrt(static_cast<float>(D));
    auto keep = [&](const char* name, const half* p, size_t n) {
        if (capture) (*capture)[name] = download_half(p, n);
    };

    // Metadata: per token its id, absolute position (for wpe and the cache) and cache slot;
    // per sequence its slot, its length including the new tokens, and its last token's index.
    // Written into the pinned host block, then uploaded with ONE asynchronous copy (plan §8.1;
    // until Day 14 this was 5-6 separate blocking copies, one of them in the middle of the step).
    {
        NvtxRange r("upload metadata");
        const int N = max_tokens_, S = kv_->num_slots();
        int* h = meta_host_;
        int *h_slot = h + 2 * N, *h_seq_slot = h + 3 * N, *h_seq_len = h + 3 * N + S,
            *h_last = h + 3 * N + 2 * S;
        std::copy(plan.token_ids.begin(), plan.token_ids.end(), h);
        std::copy(plan.positions.begin(), plan.positions.end(), h + N);
        for (int i = 0; i < B; ++i) {
            const SeqEntry& e = plan.seqs[i];
            std::fill_n(h_slot + e.token_offset, e.num_tokens, e.slot);
            h_seq_slot[i] = e.slot;
            h_seq_len[i] = e.start_pos + e.num_tokens;
            h_last[i] = e.token_offset + e.num_tokens - 1;
        }
        // The whole block is 12 KB at N = 1024. Reusing the host buffer next step is safe: every
        // public call ends with a blocking copy back to the CPU, which waits for this upload too.
        CUDA_CHECK(
            cudaMemcpyAsync(meta_, meta_host_, meta_count_ * sizeof(int), cudaMemcpyHostToDevice));
    }

    {
        NvtxRange r("embedding");
        launch_embedding(ids_, pos_, w_.wte, w_.wpe, x_, T, C);
        keep("embed", x_, (size_t)T * C);
        launch_layernorm(x_, w_.layers[0].ln1_g, w_.layers[0].ln1_b, ln_, T, C, eps);
        keep("ln1_0", ln_, (size_t)T * C);
    }

    for (int l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& L = w_.layers[l];
        NvtxRange layer_range(layer_name(l));
        {
            NvtxRange r("attention");
            // ln_ already holds LN1(x) for this layer.
            gemm_xw(cublas_, ln_, L.w_qkv, qkv_, T, C, 3 * C);
            // k and v go into the cache first; attention then reads ALL of this slot's keys and
            // values (earlier calls' and this one's) from there.
            launch_split_qkv_cache(qkv_, L.b_qkv, q_, kv_->k(l), kv_->v(l), slot_, pos_, T, H, D,
                                   kv_->max_seq(), q_scale);
            if (plan.is_prefill) {  // one sequence, T new tokens: naive causal attention
                const SeqEntry& e = plan.seqs[0];
                launch_attention_naive_cache(q_, kv_->k(l), kv_->v(l), att_, scores_, e.slot,
                                             e.start_pos, e.num_tokens, H, D, kv_->max_seq());
            } else {  // B sequences, one new token each: O(length) decode attention
                launch_decode_attention(q_, kv_->k(l), kv_->v(l), att_, seq_slot_, seq_len_, B, H,
                                        D, kv_->max_seq());
            }
            gemm_xw(cublas_, att_, L.w_attn_proj, proj_, T, C, C);
            // x += proj + b;  ln_ = LN2(x)
            launch_residual_bias_layernorm(x_, proj_, L.b_attn_proj, L.ln2_g, L.ln2_b, ln_, T, C,
                                           eps);
        }
        {
            NvtxRange r("mlp");
            gemm_xw(cublas_, ln_, L.w_fc, fc_, T, C, F);
            launch_bias_gelu(fc_, L.b_fc, T, F);
            gemm_xw(cublas_, fc_, L.w_mlp_proj, proj_, T, F, C);
            // x += proj + b;  ln_ = next layer's LN1(x), or the final ln_f after the last layer.
            const bool last = (l == cfg_.n_layer - 1);
            const half* g = last ? w_.lnf_g : w_.layers[l + 1].ln1_g;
            const half* b = last ? w_.lnf_b : w_.layers[l + 1].ln1_b;
            launch_residual_bias_layernorm(x_, proj_, L.b_mlp_proj, g, b, ln_, T, C, eps);
        }
        if (capture) (*capture)["block_" + std::to_string(l)] = download_half(x_, (size_t)T * C);
    }
    keep("ln_f", ln_, (size_t)T * C);

    // LM head (tied weights): logits = ln_f(x) · wteᵀ. Only each sequence's LAST token needs
    // logits, so those B rows are gathered first (plan §8.2): for a T-token prompt the LM head
    // does T times less work. In a decode step every token is already the last of its sequence.
    // (Padding V to 50304 was measured on Day 11 and does not help at these few rows.)
    NvtxRange r("lm_head");
    const int rows = all_logits ? T : B;
    float* out = all_logits ? debug_logits(T) : logits_;
    const half* lm_in = ln_;
    if (!all_logits && T != B) {  // prefill: gather each sequence's last token first
        launch_gather_rows(ln_, last_idx_, last_hidden_, B, C);
        lm_in = last_hidden_;
    }
    gemm_x_wT(cublas_, lm_in, w_.wte, out, rows, C, V);
    // No synchronization here: the caller's copy back to the CPU waits for the whole step.
    return {out, rows};
}

std::vector<float> GPT2Model::forward(const BatchPlan& plan) {
    const Logits l = run(plan, /*all_logits=*/false, nullptr);
    NvtxRange r("wait for GPU");  // the blocking copy waits for the whole step
    return download_float(l.data, (size_t)l.rows * cfg_.vocab_size);
}

std::vector<int32_t> GPT2Model::forward_greedy(const BatchPlan& plan) {
    const Logits l = run(plan, /*all_logits=*/false, nullptr);
    // Queued right behind the LM head: the GPU goes straight on (until Day 14 the CPU waited for
    // the step to finish before even launching this, leaving the GPU idle in between).
    launch_argmax(l.data, l.rows, cfg_.vocab_size, next_tok_);
    std::vector<int32_t> next(l.rows);  // B int32s instead of B x 50257 floats
    NvtxRange r("wait for GPU");        // the blocking copy waits for the whole step
    CUDA_CHECK(
        cudaMemcpy(next.data(), next_tok_, l.rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
    return next;
}

std::vector<float> GPT2Model::forward_logits(const std::vector<int32_t>& ids, bool all_positions) {
    return forward_cached(/*slot=*/0, /*start_pos=*/0, ids, all_positions);
}

std::vector<float> GPT2Model::forward_cached(int slot, int start_pos,
                                             const std::vector<int32_t>& ids, bool all_positions) {
    const Logits l = run(BatchPlan::prefill(slot, start_pos, ids), all_positions, nullptr);
    return download_float(l.data, (size_t)l.rows * cfg_.vocab_size);
}

std::map<std::string, std::vector<float>> GPT2Model::forward_debug(
    const std::vector<int32_t>& ids) {
    Capture capture;
    const Logits l =
        run(BatchPlan::prefill(/*slot=*/0, /*start_pos=*/0, ids), /*all_logits=*/true, &capture);
    capture["logits"] = download_float(l.data, (size_t)l.rows * cfg_.vocab_size);
    return capture;
}

// KV-cached generation (Day 9). The prompt runs once (prefill); after that each step feeds
// only the newest token, which reads all earlier keys/values from the cache. Greedy steps pick
// the token on the GPU (Day 11) and copy back 4 bytes; sampling copies the logits row and draws
// on the CPU with a Sampler seeded from params.seed. Same stopping rules as
// generate_greedy_recompute.
std::vector<int32_t> GPT2Model::generate(const std::vector<int32_t>& ids, int max_new_tokens,
                                         const SamplingParams& params, bool stop_at_eos) {
    Sampler sampler(params);  // validates params before any GPU work
    constexpr int kSlot = 0;
    std::vector<int32_t> out;
    int len = static_cast<int>(ids.size());  // tokens in the sequence so far
    for (int step = 0; step < max_new_tokens && len < max_tokens_; ++step) {
        const BatchPlan plan = (step == 0)
                                   ? BatchPlan::prefill(kSlot, 0, ids)
                                   // The newest token is at position len - 1, not cached yet.
                                   : BatchPlan::decode({{kSlot, len - 1, out.back()}});
        int32_t next;
        if (params.greedy()) {
            next = forward_greedy(plan)[0];
        } else {
            const std::vector<float> logits = forward(plan);
            NvtxRange r("sample (CPU)");
            next = sampler.sample(logits.data(), cfg_.vocab_size);
        }
        out.push_back(next);
        ++len;
        if (stop_at_eos && next == cfg_.eos_token) break;
    }
    return out;
}

std::vector<int32_t> GPT2Model::generate_greedy(const std::vector<int32_t>& ids, int max_new_tokens,
                                                bool stop_at_eos) {
    SamplingParams greedy;
    greedy.temperature = 0.f;
    return generate(ids, max_new_tokens, greedy, stop_at_eos);
}

// Day 6 version, kept as the reference: re-runs the whole sequence for every new token.
std::vector<int32_t> GPT2Model::generate_greedy_recompute(std::vector<int32_t> ids,
                                                          int max_new_tokens, bool stop_at_eos) {
    std::vector<int32_t> out;
    for (int step = 0; step < max_new_tokens && (int)ids.size() < max_tokens_; ++step) {
        // CPU argmax on purpose: an independent check of the GPU argmax used by generate().
        const std::vector<float> logits = forward_logits(ids);
        const int32_t next = argmax_cpu(logits.data(), cfg_.vocab_size);
        out.push_back(next);
        ids.push_back(next);
        if (stop_at_eos && next == cfg_.eos_token) break;
    }
    return out;
}
