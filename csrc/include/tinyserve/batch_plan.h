#pragma once
// The BatchPlan (plan §8.1): what one forward step processes. Tokens of all sequences are
// flattened into one list (no padding); `seqs` says which tokens belong to which sequence, which
// KV-cache slot it uses and where in the sequence the tokens go.
//
//   prefill step: one sequence, num_tokens = T new tokens at positions start_pos .. start_pos+T-1
//   decode step : B sequences, one token each, at position = current length - 1
//
// A step is either all-prefill or all-decode (plan §4.2). For now prefill takes exactly one
// sequence: several per step comes with the tiled prefill kernel (Day 15).

#include <cstdint>
#include <vector>

struct SeqEntry {
    int slot;          // KV cache slot index
    int start_pos;     // position of the first token in this step (0 for a fresh prefill)
    int num_tokens;    // tokens of this sequence in this step (prompt length, or 1 for decode)
    int token_offset;  // where they start in the flattened token list
};

struct BatchPlan {
    std::vector<int32_t> token_ids;  // length N = sum(num_tokens)
    std::vector<int32_t> positions;  // length N
    std::vector<SeqEntry> seqs;      // length B
    bool is_prefill = true;

    int num_tokens() const { return static_cast<int>(token_ids.size()); }
    int num_seqs() const { return static_cast<int>(seqs.size()); }

    // ids at positions start_pos .. start_pos + ids.size() - 1 of `slot`.
    static BatchPlan prefill(int slot, int start_pos, const std::vector<int32_t>& ids);

    // One new token per sequence: `token` goes to position `pos` of `slot`, and attends to
    // positions 0 .. pos of that slot.
    struct DecodeItem {
        int slot;
        int pos;
        int32_t token;
    };
    static BatchPlan decode(const std::vector<DecodeItem>& items);
};

// Throws std::invalid_argument if the plan is inconsistent (offsets, positions, duplicate
// slots, ...) or does not fit (slot >= num_slots, position >= max_seq, token >= vocab_size).
// Runs on the CPU before anything is sent to the GPU, so a bad plan never corrupts the cache.
void validate_plan(const BatchPlan& plan, int max_seq, int num_slots, int vocab_size);
