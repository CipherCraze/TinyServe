#include "tinyserve/arena.h"

#include <cstdio>
#include <cstdlib>

#include "tinyserve/cuda_utils.h"

DeviceArena::DeviceArena(size_t bytes) : cap_(bytes) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&base_), bytes));
}

DeviceArena::~DeviceArena() {
    if (base_) cudaFree(base_);
}

void* DeviceArena::alloc(size_t bytes, size_t align) {
    // Round the current offset up to a multiple of `align` (align must be a power of two).
    size_t start = (off_ + align - 1) & ~(align - 1);
    if (start + bytes > cap_) {
        fprintf(stderr, "DeviceArena out of memory: requested %zu bytes, %zu of %zu used\n", bytes,
                off_, cap_);
        std::abort();
    }
    off_ = start + bytes;
    return base_ + start;
}
