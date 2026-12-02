// Naive causal self-attention, the simplest correct version   (plan §9.5)
//
// For one sequence of T tokens and each head h:
//     S[i, j] = q_i · k_j            (q already scaled by 1/sqrt(D))
//     S[i, j] = -inf for j > i       (causal mask: a token can't see the future)
//     P       = softmax over each row of S
//     out_i   = Σ_j P[i, j] · v_j
//
// It materializes the full T×T score matrix per head in a float scratch buffer, so it uses
// O(H·T²) memory and is slow. That's fine: it is kept forever as the reference that the fast
// FlashAttention-style kernel (Day 15) is tested against.

#include <math_constants.h>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

// 1) Scores. One thread per (h, i, j).
__global__ void attn_scores_kernel(const half* __restrict__ q, const half* __restrict__ k,
                                   float* __restrict__ S, int T, int H, int D) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;  // over H * T * T
    if (idx >= (size_t)H * T * T) return;
    int h = (int)(idx / ((size_t)T * T));
    int i = (int)((idx / T) % T);
    int j = (int)(idx % T);
    if (j > i) {
        S[idx] = -CUDART_INF_F;
        return;
    }
    const half* qi = q + ((size_t)i * H + h) * D;
    const half* kj = k + ((size_t)j * H + h) * D;
    float acc = 0.f;
    for (int d = 0; d < D; ++d) acc += __half2float(qi[d]) * __half2float(kj[d]);
    S[idx] = acc;
}

// 2) Row softmax in place. One warp per row (h, i); only columns j <= i are non-zero.
__global__ void attn_softmax_kernel(float* __restrict__ S, int T, int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    int i = row % T;  // query position: columns 0..i are visible
    float* s = S + (size_t)row * T;

    float m = -CUDART_INF_F;
    for (int j = lane; j <= i; j += 32) m = fmaxf(m, s[j]);
    m = warp_reduce_max(m);
    float sum = 0.f;
    for (int j = lane; j <= i; j += 32) {
        float e = __expf(s[j] - m);  // subtracting the max keeps exp() from overflowing
        s[j] = e;
        sum += e;
    }
    const float inv = 1.f / warp_reduce_sum(sum);
    for (int j = lane; j < T; j += 32) s[j] = (j <= i) ? s[j] * inv : 0.f;
}

// 3) Weighted sum of values. One thread per (i, h, d); out is [T, H, D] = [T, C].
__global__ void attn_pv_kernel(const float* __restrict__ P, const half* __restrict__ v,
                               half* __restrict__ out, int T, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over T * H * D
    if (idx >= T * H * D) return;
    int i = idx / (H * D), h = (idx / D) % H, d = idx % D;
    const float* p = P + ((size_t)h * T + i) * T;
    float acc = 0.f;
    for (int j = 0; j <= i; ++j) acc += p[j] * __half2float(v[((size_t)j * H + h) * D + d]);
    out[idx] = __float2half(acc);
}

void launch_attention_naive(const half* q, const half* k, const half* v, half* out, float* scores,
                            int T, int H, int D, cudaStream_t stream) {
    if (T == 0) return;
    constexpr int kThreads = 256;
    const size_t n_scores = (size_t)H * T * T;
    attn_scores_kernel<<<(unsigned)((n_scores + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        q, k, scores, T, H, D);
    KERNEL_CHECK();
    const int rows = H * T;
    attn_softmax_kernel<<<ceil_div(rows, kThreads / 32), kThreads, 0, stream>>>(scores, T, rows);
    KERNEL_CHECK();
    attn_pv_kernel<<<ceil_div(T * H * D, kThreads), kThreads, 0, stream>>>(scores, v, out, T, H, D);
    KERNEL_CHECK();
}
