#pragma once
// The GPT-2 forward pass (plan §8). One sequence at a time, naive attention.
// Day 8: every layer writes its keys/values into a KV-cache slot and attention reads them back
// from there, so forward_cached() can continue a sequence where an earlier call left off.
// Batching (Day 20) changes how tokens are fed in, not the layer structure below.

#include <cublas_v2.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tinyserve/arena.h"
#include "tinyserve/config.h"
#include "tinyserve/kv_cache.h"
#include "tinyserve/weights.h"

class GPT2Model {
public:
    // Loads the weights and preallocates every buffer for sequences up to max_tokens long,
    // plus a KV cache of num_slots sequences × max_tokens positions (~36 MB per slot at 1024).
    explicit GPT2Model(const std::string& weights_path, int max_tokens = 1024, int num_slots = 8);
    ~GPT2Model();
    GPT2Model(const GPT2Model&) = delete;
    GPT2Model& operator=(const GPT2Model&) = delete;

    const GPT2Config& config() const { return cfg_; }
    int max_tokens() const { return max_tokens_; }
    const KVCache& kv_cache() const { return *kv_; }

    // Runs the model on token ids (positions 0..T-1). Returns FP32 logits for the last position
    // ([V]) or, with all_positions, for every position ([T, V], row-major).
    // Uses KV-cache slot 0 as scratch: whatever was stored there is overwritten.
    std::vector<float> forward_logits(const std::vector<int32_t>& ids, bool all_positions = false);

    // Runs ids at positions start_pos .. start_pos+T-1 of KV-cache `slot`, attending to the keys
    // and values that earlier calls stored there for positions 0 .. start_pos-1. For example a
    // prompt can be fed in two chunks: forward_cached(s, 0, part1) then
    // forward_cached(s, part1.size(), part2). Returns logits like forward_logits.
    std::vector<float> forward_cached(int slot, int start_pos, const std::vector<int32_t>& ids,
                                      bool all_positions = false);

    // Same pass, also returning the activations that scripts/dump_reference.py records:
    // "embed", "ln1_0", "block_0" ... "block_11", "ln_f" ([T, C] each) and "logits" ([T, V]).
    std::map<std::string, std::vector<float>> forward_debug(const std::vector<int32_t>& ids);

    // Greedy decoding, recomputing the full prefix every step (slow but simple; Day 9 makes it
    // fast with the KV cache). Returns only the new tokens. Stops at EOS if stop_at_eos.
    std::vector<int32_t> generate_greedy(std::vector<int32_t> ids, int max_new_tokens,
                                         bool stop_at_eos = true);

private:
    using Capture = std::map<std::string, std::vector<float>>;
    void run(int slot, int start_pos, const std::vector<int32_t>& ids, bool all_logits,
             Capture* capture);

    GPT2Config cfg_;
    int max_tokens_;
    GPT2Weights w_;
    cublasHandle_t cublas_{};
    std::unique_ptr<DeviceArena> arena_;
    std::unique_ptr<KVCache> kv_;

    // Workspace, carved out of arena_ once in the constructor (plan §7.2).
    // slot_ and pos_ tell the QKV split where each token's k and v go in the cache.
    int *ids_ = nullptr, *pos_ = nullptr, *slot_ = nullptr;
    half *x_ = nullptr, *ln_ = nullptr, *qkv_ = nullptr, *q_ = nullptr, *att_ = nullptr,
         *proj_ = nullptr, *fc_ = nullptr;
    float *scores_ = nullptr, *logits_ = nullptr;
};
