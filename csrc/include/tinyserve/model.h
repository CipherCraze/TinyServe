#pragma once
// The GPT-2 forward pass (plan §8). Day 6 version: one sequence at a time, no KV cache, naive
// attention. Every call recomputes the whole prompt. The KV cache (Day 8) and batching (Day 20)
// change how tokens are fed in, not the layer structure below.

#include <cublas_v2.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tinyserve/arena.h"
#include "tinyserve/config.h"
#include "tinyserve/weights.h"

class GPT2Model {
public:
    // Loads the weights and preallocates every buffer for sequences up to max_tokens long.
    explicit GPT2Model(const std::string& weights_path, int max_tokens = 1024);
    ~GPT2Model();
    GPT2Model(const GPT2Model&) = delete;
    GPT2Model& operator=(const GPT2Model&) = delete;

    const GPT2Config& config() const { return cfg_; }
    int max_tokens() const { return max_tokens_; }

    // Runs the model on token ids (positions 0..T-1). Returns FP32 logits for the last position
    // ([V]) or, with all_positions, for every position ([T, V], row-major).
    std::vector<float> forward_logits(const std::vector<int32_t>& ids, bool all_positions = false);

    // Same pass, also returning the activations that scripts/dump_reference.py records:
    // "embed", "ln1_0", "block_0" ... "block_11", "ln_f" ([T, C] each) and "logits" ([T, V]).
    std::map<std::string, std::vector<float>> forward_debug(const std::vector<int32_t>& ids);

    // Greedy decoding, recomputing the full prefix every step (slow but simple; Day 9 makes it
    // fast with the KV cache). Returns only the new tokens. Stops at EOS if stop_at_eos.
    std::vector<int32_t> generate_greedy(std::vector<int32_t> ids, int max_new_tokens,
                                         bool stop_at_eos = true);

private:
    using Capture = std::map<std::string, std::vector<float>>;
    void run(const std::vector<int32_t>& ids, bool all_logits, Capture* capture);

    GPT2Config cfg_;
    int max_tokens_;
    GPT2Weights w_;
    cublasHandle_t cublas_{};
    std::unique_ptr<DeviceArena> arena_;

    // Workspace, carved out of arena_ once in the constructor (plan §7.2).
    int *ids_ = nullptr, *pos_ = nullptr;
    half *x_ = nullptr, *ln_ = nullptr, *qkv_ = nullptr, *q_ = nullptr, *k_ = nullptr,
         *v_ = nullptr, *att_ = nullptr, *proj_ = nullptr, *fc_ = nullptr;
    float *scores_ = nullptr, *logits_ = nullptr;
};
