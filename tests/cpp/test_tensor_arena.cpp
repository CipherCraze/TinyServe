#include <gtest/gtest.h>

#include <cstdint>

#include "tinyserve/arena.h"
#include "tinyserve/cuda_utils.h"
#include "tinyserve/tensor.h"

TEST(TensorView, NumelAndBytes) {
    TensorView t;
    t.dtype = DType::F16;
    t.shape = {4, 12, 64, 1};
    t.ndim = 3;
    EXPECT_EQ(t.numel(), 4 * 12 * 64);
    EXPECT_EQ(t.nbytes(), 4u * 12 * 64 * 2);

    TensorView scalar;  // ndim 0 -> one element
    EXPECT_EQ(scalar.numel(), 1);
}

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

TEST(DeviceArena, AlignsAndResets) {
    if (!has_gpu()) GTEST_SKIP() << "no CUDA device";
    DeviceArena arena(1 << 20);  // 1 MiB
    auto* a = static_cast<char*>(arena.alloc(10));
    auto* b = static_cast<char*>(arena.alloc(10));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % 256, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(b) % 256, 0u);
    EXPECT_EQ(b - a, 256);  // second block starts at the next 256-byte boundary
    EXPECT_EQ(arena.used(), 266u);

    arena.reset();
    EXPECT_EQ(arena.used(), 0u);
    EXPECT_EQ(arena.alloc(10), a);  // memory is reused after reset

    // The memory is real device memory: write and read it back.
    CUDA_CHECK(cudaMemset(a, 0x7f, 10));
    char h[10];
    CUDA_CHECK(cudaMemcpy(h, a, 10, cudaMemcpyDeviceToHost));
    for (char c : h) EXPECT_EQ(c, 0x7f);
}
