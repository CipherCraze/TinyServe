// Kernels around the LM head (plan §8.2, §9.9, §11)
//
//   gather_rows : dst[b, :] = src[idx[b], :]. Collects each sequence's LAST token's hidden state
//                 so the LM head (a [B, 768] x [768, 50257] GEMM) runs on B rows, not on every
//                 prompt token. For a 512-token prompt that is 512x less LM-head work.
//   argmax      : index of the largest logit in each row (greedy sampling). Only B int32s go
//                 back to the CPU instead of B x 50257 floats (200 KB per row).

#include <math_constants.h>

#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {

constexpr int kArgmaxThreads = 512;

// Is (v, i) a better argmax candidate than (best, best_i)? Larger value wins; on an exact tie
// the LOWER index wins, like torch.argmax and std::max_element. NaN never wins (comparisons
// with NaN are false); our logits never contain NaN.
__device__ __forceinline__ bool better(float v, int i, float best, int best_i) {
    return v > best || (v == best && i < best_i);
}

__global__ void __launch_bounds__(kArgmaxThreads)
    argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out) {
    const float* row = logits + (size_t)blockIdx.x * V;
    // Start "worse than anything": -inf with an index past the end, so even a row of all -inf
    // returns index 0 (as torch.argmax does).
    float best = -CUDART_INF_F;
    int best_i = V;
    for (int i = threadIdx.x; i < V; i += kArgmaxThreads) {  // coalesced strided scan
        const float v = row[i];
        if (better(v, i, best, best_i)) best = v, best_i = i;
    }
    // Warp reduction carrying (value, index) pairs.
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
        if (better(ov, oi, best, best_i)) best = ov, best_i = oi;
    }
    // Cross-warp reduction through shared memory.
    __shared__ float s_val[kArgmaxThreads / 32];
    __shared__ int s_idx[kArgmaxThreads / 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) s_val[warp] = best, s_idx[warp] = best_i;
    __syncthreads();
    if (warp == 0) {
        best = lane < kArgmaxThreads / 32 ? s_val[lane] : -CUDART_INF_F;
        best_i = lane < kArgmaxThreads / 32 ? s_idx[lane] : V;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, best_i, o);
            if (better(ov, oi, best, best_i)) best = ov, best_i = oi;
        }
        if (lane == 0) out[blockIdx.x] = best_i < V ? best_i : 0;  // all-NaN row: 0
    }
}

__global__ void gather_rows_kernel(const half2* __restrict__ src, const int* __restrict__ idx,
                                   half2* __restrict__ dst, int B, int C2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over B * C2
    if (i >= B * C2) return;
    const int b = i / C2, c = i % C2;
    dst[i] = src[(size_t)idx[b] * C2 + c];
}

}  // namespace

void launch_argmax(const float* logits, int B, int V, int* out, cudaStream_t stream) {
    if (V < 1) throw std::invalid_argument("argmax: V must be >= 1");
    if (B == 0) return;
    argmax_kernel<<<B, kArgmaxThreads, 0, stream>>>(logits, V, out);
    KERNEL_CHECK();
}

void launch_gather_rows(const half* src, const int* idx, half* dst, int B, int C,
                        cudaStream_t stream) {
    if (C % 2 != 0) throw std::invalid_argument("gather_rows: C must be even");
    if (B == 0) return;
    const int C2 = C / 2;
    constexpr int kThreads = 256;
    gather_rows_kernel<<<ceil_div(B * C2, kThreads), kThreads, 0, stream>>>(
        reinterpret_cast<const half2*>(src), idx, reinterpret_cast<half2*>(dst), B, C2);
    KERNEL_CHECK();
}
