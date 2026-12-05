#include "tinyserve/kv_cache.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

// ---- SlotAllocator ----------------------------------------------------------------------------

SlotAllocator::SlotAllocator(int num_slots) {
    if (num_slots < 1) throw std::invalid_argument("SlotAllocator: num_slots must be >= 1");
    in_use_.assign(num_slots, false);
    // Push in reverse so that pop_back() hands out slot 0 first (easier to read in logs/tests).
    for (int s = num_slots - 1; s >= 0; --s) free_.push_back(s);
}

std::optional<int> SlotAllocator::acquire() {
    if (free_.empty()) return std::nullopt;
    const int s = free_.back();
    free_.pop_back();
    in_use_[s] = true;
    return s;
}

void SlotAllocator::release(int slot) {
    if (slot < 0 || slot >= capacity())
        throw std::invalid_argument("SlotAllocator: slot " + std::to_string(slot) +
                                    " out of range");
    if (!in_use_[slot])
        throw std::invalid_argument("SlotAllocator: slot " + std::to_string(slot) +
                                    " is already free");
    in_use_[slot] = false;
    free_.push_back(slot);
}

// ---- KVCache ----------------------------------------------------------------------------------

size_t KVCache::bytes_for(int n_layer, int num_slots, int n_head, int max_seq, int head_dim) {
    return 2 * (size_t)n_layer * num_slots * n_head * max_seq * head_dim * sizeof(half);
}

KVCache::KVCache(int n_layer, int num_slots, int n_head, int max_seq, int head_dim)
    : n_layer_(n_layer),
      num_slots_(num_slots),
      n_head_(n_head),
      max_seq_(max_seq),
      head_dim_(head_dim),
      per_tensor_((size_t)num_slots * n_head * max_seq * head_dim) {
    // Checked before touching the GPU, so these errors are testable on a CPU-only machine.
    if (n_layer < 1 || num_slots < 1 || n_head < 1 || max_seq < 1 || head_dim < 1)
        throw std::invalid_argument("KVCache: every dimension must be >= 1");
    // The memory is NOT zeroed: positions are always written before attention reads them
    // (see SlotAllocator), so the initial contents never matter.
    const cudaError_t e = cudaMalloc(&base_, bytes());
    if (e != cudaSuccess) {
        base_ = nullptr;
        cudaGetLastError();  // clear the sticky error so later CUDA calls are unaffected
        throw std::runtime_error("KVCache: cannot allocate " +
                                 std::to_string(bytes() / (1024 * 1024)) +
                                 " MB on the GPU (try fewer slots): " + cudaGetErrorString(e));
    }
}

KVCache::~KVCache() {
    if (base_) cudaFree(base_);
}
