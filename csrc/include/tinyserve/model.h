#pragma once
// The GPT-2 forward pass (plan §8), driven by a BatchPlan (plan §8.1).
// Day 8: every layer writes its keys/values into a KV-cache slot and attention reads them back
// from there, so a sequence can be continued where an earlier call left off.
// Day 9: decode steps (one new token per sequence) use the O(length) decode attention kernel;
// generate_greedy = one prefill + one decode step per new token.
// Day 11: LM head only on each sequence's last token (gather), GPU argmax, CPU sampling.

#include <cublas_v2.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tinyserve/arena.h"
#include "tinyserve/batch_plan.h"
#include "tinyserve/config.h"
#include "tinyserve/kv_cache.h"
#include "tinyserve/sampler.h"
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

    // One step of the engine: runs every token of the plan and returns FP32 logits for the last
    // token of each sequence, [B, V] row-major. Throws std::invalid_argument for a bad plan.
    // Decode plans with B > 1 run through the same code; batched decode is verified on Day 20.
    std::vector<float> forward(const BatchPlan& plan);

    // Same step, but returns the greedy next token of each sequence ([B]), chosen on the GPU:
    // only B int32s are copied back instead of B x V floats.
    std::vector<int32_t> forward_greedy(const BatchPlan& plan);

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

    // Generation with the KV cache (slot 0): one prefill, then one decode step per new token.
    // temperature 0 = greedy on the GPU; otherwise temperature / top-k / top-p sampling on the
    // CPU, reproducible for a given params.seed. Returns only the new tokens. Stops at EOS if
    // stop_at_eos, or when the sequence reaches max_tokens. Throws on invalid params.
    std::vector<int32_t> generate(const std::vector<int32_t>& ids, int max_new_tokens,
                                  const SamplingParams& params, bool stop_at_eos = true);

    // generate() with temperature 0.
    std::vector<int32_t> generate_greedy(const std::vector<int32_t>& ids, int max_new_tokens,
                                         bool stop_at_eos = true);

    // The Day 6 reference: same output, but re-runs the whole sequence for every new token.
    std::vector<int32_t> generate_greedy_recompute(std::vector<int32_t> ids, int max_new_tokens,
                                                   bool stop_at_eos = true);

private:
    using Capture = std::map<std::string, std::vector<float>>;
    struct Logits {
        const float* data;  // FP32 [rows, V] on the GPU
        int rows;
    };
    // Issues one step on the GPU and returns where its logits will be: each sequence's last
    // token, or every token with all_logits. It does NOT wait for the GPU: every caller ends
    // with a blocking copy to the CPU, which waits for the whole step (one sync per step).
    Logits run(const BatchPlan& plan, bool all_logits, Capture* capture);
    float* debug_logits(int rows);  // the all-positions buffer, allocated on first use

    GPT2Config cfg_;
    int max_tokens_;
    GPT2Weights w_;
    cublasHandle_t cublas_{};
    std::unique_ptr<DeviceArena> arena_;
    std::unique_ptr<KVCache> kv_;

    // Step metadata (plan §8.1): one block of int32 on the GPU, filled from a pinned host copy
    // with ONE asynchronous upload per step. Layout: ids_[N], pos_[N], slot_[N] per token, then
    // seq_slot_[S], seq_len_[S], last_idx_[S] per sequence (N = max_tokens, S = num_slots).
    // slot_ and pos_ tell the QKV split where each token's k and v go in the cache; seq_slot_
    // and seq_len_ tell decode attention where each sequence's keys/values are; last_idx_ picks
    // each sequence's last token for the LM head.
    int* meta_ = nullptr;
    int* meta_host_ = nullptr;  // pinned (cudaMallocHost), same layout
    size_t meta_count_ = 0;
    int *ids_ = nullptr, *pos_ = nullptr, *slot_ = nullptr, *seq_slot_ = nullptr,
        *seq_len_ = nullptr, *last_idx_ = nullptr;

    // Workspace, carved out of arena_ once in the constructor (plan §7.2).
    // next_tok_: GPU argmax output; last_hidden_: the gathered LM-head input.
    int* next_tok_ = nullptr;
    half* last_hidden_ = nullptr;
    half *x_ = nullptr, *ln_ = nullptr, *qkv_ = nullptr, *q_ = nullptr, *att_ = nullptr,
         *proj_ = nullptr, *fc_ = nullptr;
    float* scores_ = nullptr;
    float* logits_ = nullptr;  // one row per sequence (num_slots rows): what generation needs

    // Logits for every position of a prompt (forward_debug, forward_logits(all_positions)):
    // up to 1024 x 50257 FP32 = 196 MiB, so it is allocated only when a debug/test call asks
    // for it, not at startup (measured on Day 13: it was a third of TinyServe's memory).
    float* debug_logits_ = nullptr;
    int debug_logits_rows_ = 0;
};
