#pragma once
// The KV cache (plan §10): keys and values of every token seen so far, so that generating the
// next token does not recompute the whole prompt.
//
// Fixed slots: the cache holds `num_slots` sequences of up to `max_seq` tokens each. A sequence
// gets a slot when it starts (SlotAllocator) and keeps it until it finishes. Layout per layer:
//
//     k(layer), v(layer) : half[num_slots][n_head][max_seq][head_dim]
//
// so the keys of one (slot, head) are one contiguous [max_seq, head_dim] block. Decode attention
// (Day 9) reads them with coalesced loads.
//
// Size: 2 (k, v) × n_layer × num_slots × max_seq × n_head × head_dim × 2 bytes
//     = 36 KB per token for GPT-2 small, ≈ 36 MB per 1024-token slot.

#include <cuda_fp16.h>

#include <cstddef>
#include <optional>
#include <vector>

// CPU-side bookkeeping of which slots are free. O(1) acquire and release; no GPU needed.
//
// release() does not clear the slot's memory, and doesn't need to: attention only reads
// positions < the sequence's current length, and those are always written (by the sequence's
// own prefill/decode) before they are read. Old data beyond that is never looked at.
class SlotAllocator {
public:
    explicit SlotAllocator(int num_slots);  // all slots start free
    std::optional<int> acquire();           // lowest free slot first; nullopt if all are taken
    void release(int slot);                 // throws on an out-of-range or already-free slot
    int free_count() const { return static_cast<int>(free_.size()); }
    int capacity() const { return static_cast<int>(in_use_.size()); }

private:
    std::vector<int> free_;     // stack of free slot ids
    std::vector<bool> in_use_;  // catches double release
};

// The cache memory itself: one cudaMalloc for all layers, made once at startup.
class KVCache {
public:
    KVCache(int n_layer, int num_slots, int n_head, int max_seq, int head_dim);
    ~KVCache();
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    // Bytes the cache needs for this shape (to check it fits before allocating).
    static size_t bytes_for(int n_layer, int num_slots, int n_head, int max_seq, int head_dim);

    half* k(int layer) const { return base_ + (2 * (size_t)layer) * per_tensor_; }
    half* v(int layer) const { return base_ + (2 * (size_t)layer + 1) * per_tensor_; }

    int n_layer() const { return n_layer_; }
    int num_slots() const { return num_slots_; }
    int n_head() const { return n_head_; }
    int max_seq() const { return max_seq_; }
    int head_dim() const { return head_dim_; }
    size_t bytes() const { return 2 * (size_t)n_layer_ * per_tensor_ * sizeof(half); }

private:
    int n_layer_, num_slots_, n_head_, max_seq_, head_dim_;
    size_t per_tensor_;  // halves in one k(layer) or v(layer) tensor
    half* base_ = nullptr;
};
