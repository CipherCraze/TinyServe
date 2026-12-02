#pragma once
// A minimal, non-owning view of a block of memory interpreted as a tensor (plan §7.1).
// It does not allocate or free anything: it just describes where data lives and its shape.

#include <array>
#include <cstddef>
#include <cstdint>

enum class DType { F16, F32, I32 };

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::F16:
            return 2;
        case DType::F32:
            return 4;
        case DType::I32:
            return 4;
    }
    return 0;
}

struct TensorView {
    void* data = nullptr;
    DType dtype = DType::F16;
    std::array<int64_t, 4> shape{1, 1, 1, 1};  // unused dims = 1
    int ndim = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
    size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype); }
    template <typename T>
    T* as() const {
        return static_cast<T*>(data);
    }
};
