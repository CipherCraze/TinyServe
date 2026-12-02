#pragma once
// Device workspace "bump" allocator (plan §7.2).
// One cudaMalloc at startup; alloc() just moves an offset forward; reset() rewinds it.
// This keeps cudaMalloc (slow and synchronizing) out of the per-step hot path.

#include <cstddef>

class DeviceArena {
public:
    explicit DeviceArena(size_t bytes);  // one cudaMalloc
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    void* alloc(size_t bytes, size_t align = 256);  // aborts if the arena is full
    void reset() { off_ = 0; }                      // called at the start of each forward

    size_t capacity() const { return cap_; }
    size_t used() const { return off_; }

private:
    char* base_ = nullptr;
    size_t cap_ = 0, off_ = 0;
};
