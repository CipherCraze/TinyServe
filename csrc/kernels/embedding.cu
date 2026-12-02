// Token + position embedding: out[t, :] = wte[ids[t], :] + wpe[pos[t], :]   (plan §9.1)
//
// One thread per pair of values (half2), so each thread does one 4-byte load from each table.
// C = 768 is even, so a row is exactly C/2 half2 values.

#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

__global__ void embedding_kernel(const int* __restrict__ ids, const int* __restrict__ pos,
                                 const half2* __restrict__ wte, const half2* __restrict__ wpe,
                                 half2* __restrict__ out, int N, int C2 /* = C/2 */) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C2) return;
    int t = idx / C2, c = idx % C2;
    half2 a = wte[(size_t)ids[t] * C2 + c];
    half2 b = wpe[(size_t)pos[t] * C2 + c];
    out[idx] = __hadd2(a, b);
}

void launch_embedding(const int* ids, const int* pos, const half* wte, const half* wpe, half* out,
                      int N, int C, cudaStream_t stream) {
    if (C % 2 != 0) throw std::invalid_argument("embedding: C must be even");
    if (N == 0) return;
    const int C2 = C / 2;
    constexpr int kThreads = 256;
    embedding_kernel<<<ceil_div(N * C2, kThreads), kThreads, 0, stream>>>(
        ids, pos, reinterpret_cast<const half2*>(wte), reinterpret_cast<const half2*>(wpe),
        reinterpret_cast<half2*>(out), N, C2);
    KERNEL_CHECK();
}
