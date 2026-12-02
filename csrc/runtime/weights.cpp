#include "tinyserve/weights.h"

#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"
#include "tinyserve/safetensors.h"

namespace {

struct Slot {
    std::string name;            // name without the optional "transformer." prefix
    std::vector<int64_t> shape;  // expected shape
    half** dst;                  // where to store the device pointer
};

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
}

}  // namespace

GPT2Weights load_gpt2_weights(const std::string& path, const GPT2Config& cfg) {
    if (cfg.n_layer != 12) throw std::runtime_error("load_gpt2_weights: only 12 layers supported");
    const int64_t V = cfg.vocab_size, T = cfg.max_seq, C = cfg.n_embd, F = cfg.mlp_hidden;

    GPT2Weights w;

    // ---- 1. The list of tensors we expect (plan §3.3) ------------------------
    std::vector<Slot> slots = {
        {"wte.weight", {V, C}, &w.wte},
        {"wpe.weight", {T, C}, &w.wpe},
        {"ln_f.weight", {C}, &w.lnf_g},
        {"ln_f.bias", {C}, &w.lnf_b},
    };
    for (int l = 0; l < cfg.n_layer; ++l) {
        LayerWeights& L = w.layers[l];
        const std::string p = "h." + std::to_string(l) + ".";
        slots.push_back({p + "ln_1.weight", {C}, &L.ln1_g});
        slots.push_back({p + "ln_1.bias", {C}, &L.ln1_b});
        slots.push_back({p + "attn.c_attn.weight", {C, 3 * C}, &L.w_qkv});
        slots.push_back({p + "attn.c_attn.bias", {3 * C}, &L.b_qkv});
        slots.push_back({p + "attn.c_proj.weight", {C, C}, &L.w_attn_proj});
        slots.push_back({p + "attn.c_proj.bias", {C}, &L.b_attn_proj});
        slots.push_back({p + "ln_2.weight", {C}, &L.ln2_g});
        slots.push_back({p + "ln_2.bias", {C}, &L.ln2_b});
        slots.push_back({p + "mlp.c_fc.weight", {C, F}, &L.w_fc});
        slots.push_back({p + "mlp.c_fc.bias", {F}, &L.b_fc});
        slots.push_back({p + "mlp.c_proj.weight", {F, C}, &L.w_mlp_proj});
        slots.push_back({p + "mlp.c_proj.bias", {C}, &L.b_mlp_proj});
    }

    // ---- 2. Parse the file and match names -----------------------------------
    SafetensorsFile file(path);
    std::map<std::string, const SafetensorEntry*> by_name;  // stripped name -> entry
    for (const auto& kv : file.tensors()) {
        std::string name = kv.first;
        const std::string prefix = "transformer.";
        if (name.compare(0, prefix.size(), prefix) == 0) name = name.substr(prefix.size());
        // Causal-mask buffers and the tied LM head are not parameters we load.
        if (ends_with(name, ".attn.bias") || ends_with(name, ".attn.masked_bias") ||
            name == "lm_head.weight")
            continue;
        by_name[name] = &kv.second;
    }

    std::set<std::string> expected;
    size_t total_bytes = 0, max_numel = 0;
    std::vector<const SafetensorEntry*> entries;
    for (const Slot& s : slots) {
        expected.insert(s.name);
        auto it = by_name.find(s.name);
        if (it == by_name.end()) throw std::runtime_error("weights: missing tensor " + s.name);
        const SafetensorEntry& e = *it->second;
        if (e.dtype != "F32")
            throw std::runtime_error("weights: expected F32 for " + s.name + ", got " + e.dtype);
        if (e.shape != s.shape)
            throw std::runtime_error("weights: " + s.name + " has shape " + shape_str(e.shape) +
                                     ", expected " + shape_str(s.shape));
        entries.push_back(&e);
        const size_t n = static_cast<size_t>(e.numel());
        total_bytes += (n * sizeof(half) + 255) / 256 * 256;  // 256-byte aligned per tensor
        if (n > max_numel) max_numel = n;
    }
    for (const auto& kv : by_name)
        if (!expected.count(kv.first))
            throw std::runtime_error("weights: unexpected tensor " + kv.first);

    // ---- 3. One contiguous FP16 allocation + reusable FP32 staging buffers ---
    // A small guard frees everything if reading or converting throws halfway (e.g. a truncated
    // file), so a failed load doesn't leak ~250 MB of GPU memory.
    struct Staging {
        float* d = nullptr;  // FP32 copy of one tensor on the GPU
        float* h = nullptr;  // pinned host buffer: faster host->device copies
        void* weights = nullptr;
        ~Staging() {
            if (d) cudaFree(d);
            if (h) cudaFreeHost(h);
            if (weights) cudaFree(weights);  // only still set if we never reached `return`
        }
    } st;
    CUDA_CHECK(cudaMalloc(&st.weights, total_bytes));
    CUDA_CHECK(cudaMalloc(&st.d, max_numel * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&st.h, max_numel * sizeof(float)));

    // ---- 4. For each tensor: file -> host -> GPU (F32) -> convert -> FP16 ----
    char* cursor = static_cast<char*>(st.weights);
    for (size_t i = 0; i < slots.size(); ++i) {
        const SafetensorEntry& e = *entries[i];
        const size_t n = static_cast<size_t>(e.numel());
        file.read_raw(e, st.h);
        // cudaMemcpy is synchronous, so the host buffer is free to reuse once it returns; the
        // conversion kernel runs on the same (default) stream, so the next copy into the
        // device staging buffer waits for it.
        CUDA_CHECK(cudaMemcpy(st.d, st.h, n * sizeof(float), cudaMemcpyHostToDevice));
        half* dst = reinterpret_cast<half*>(cursor);
        launch_f32_to_f16(st.d, dst, n);
        *slots[i].dst = dst;
        cursor += (n * sizeof(half) + 255) / 256 * 256;
        w.total_params += n;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    w.device_buffer = st.weights;  // success: ownership moves to the returned struct
    w.device_bytes = total_bytes;
    st.weights = nullptr;
    return w;
}

void free_gpt2_weights(GPT2Weights& w) {
    if (w.device_buffer) CUDA_CHECK(cudaFree(w.device_buffer));
    w = GPT2Weights{};
}
