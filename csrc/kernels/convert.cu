// FP32 -> FP16 conversion, run on the GPU at weight-load time (plan §7.3).

#include <algorithm>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

__global__ void f32_to_f16_kernel(const float* __restrict__ in, half* __restrict__ out, size_t n) {
    // Grid-stride loop: works for any n regardless of grid size.
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        out[i] = __float2half_rn(in[i]);
    }
}

void launch_f32_to_f16(const float* in, half* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    constexpr int kThreads = 256;
    const size_t blocks_needed = (n + kThreads - 1) / kThreads;
    const int blocks = static_cast<int>(std::min<size_t>(blocks_needed, 65535));
    f32_to_f16_kernel<<<blocks, kThreads, 0, stream>>>(in, out, n);
    KERNEL_CHECK();
}
