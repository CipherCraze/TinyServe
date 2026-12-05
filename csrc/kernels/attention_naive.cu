// Naive causal self-attention, the simplest correct version   (plan §9.5)
//
// For one sequence and each head h, with T queries at absolute positions q_start .. q_start+T-1
// and Tk = q_start + T keys at positions 0 .. Tk-1:
//     S[i, j] = q_i · k_j            (q already scaled by 1/sqrt(D))
//     S[i, j] = -inf for j > q_start + i   (causal mask: a token can't see the future)
//     P       = softmax over each row of S
//     out_i   = Σ_j P[i, j] · v_j
//
// It materializes the full T×Tk score matrix per head in a float scratch buffer, so it uses
// O(H·T·Tk) memory and is slow. That's fine: it is kept forever as the reference that the fast
// FlashAttention-style kernel (Day 15) is tested against.
//
// Day 8: keys and values are read through two strides, so one set of kernels serves both
// layouts:
//   separate buffers [T, H, D]      : pos_stride = H*D, head_stride = D            (Day 5)
//   KV cache [slot][H][max_seq][D]  : pos_stride = D,   head_stride = max_seq*D    (Day 8)

#include <math_constants.h>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {

// Where to find key/value j of head h: kv + h * head_stride + j * pos_stride (+ d).
struct KVLayout {
    size_t pos_stride, head_stride;
};

// 1) Scores. One thread per (h, i, j). S is [H, T, Tk].
__global__ void attn_scores_kernel(const half* __restrict__ q, const half* __restrict__ k,
                                   float* __restrict__ S, int T, int Tk, int q_start, int H, int D,
                                   KVLayout kv) {
    size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;  // over H * T * Tk
    if (idx >= (size_t)H * T * Tk) return;
    int h = (int)(idx / ((size_t)T * Tk));
    int i = (int)((idx / Tk) % T);
    int j = (int)(idx % Tk);
    if (j > q_start + i) {  // masked: never read k_j, it may not be written yet
        S[idx] = -CUDART_INF_F;
        return;
    }
    const half* qi = q + ((size_t)i * H + h) * D;
    const half* kj = k + h * kv.head_stride + j * kv.pos_stride;
    float acc = 0.f;
    for (int d = 0; d < D; ++d) acc += __half2float(qi[d]) * __half2float(kj[d]);
    S[idx] = acc;
}

// 2) Row softmax in place. One warp per row (h, i); only columns j <= q_start + i are non-zero.
__global__ void attn_softmax_kernel(float* __restrict__ S, int T, int Tk, int q_start, int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;
    int last = q_start + row % T;  // last visible key for this query
    float* s = S + (size_t)row * Tk;

    float m = -CUDART_INF_F;
    for (int j = lane; j <= last; j += 32) m = fmaxf(m, s[j]);
    m = warp_reduce_max(m);
    float sum = 0.f;
    for (int j = lane; j <= last; j += 32) {
        float e = __expf(s[j] - m);  // subtracting the max keeps exp() from overflowing
        s[j] = e;
        sum += e;
    }
    const float inv = 1.f / warp_reduce_sum(sum);
    for (int j = lane; j < Tk; j += 32) s[j] = (j <= last) ? s[j] * inv : 0.f;
}

// 3) Weighted sum of values. One thread per (i, h, d); out is [T, H, D] = [T, C].
__global__ void attn_pv_kernel(const float* __restrict__ P, const half* __restrict__ v,
                               half* __restrict__ out, int T, int Tk, int q_start, int H, int D,
                               KVLayout kv) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over T * H * D
    if (idx >= T * H * D) return;
    int i = idx / (H * D), h = (idx / D) % H, d = idx % D;
    const float* p = P + ((size_t)h * T + i) * Tk;
    const half* vh = v + h * kv.head_stride + d;
    float acc = 0.f;
    for (int j = 0; j <= q_start + i; ++j) acc += p[j] * __half2float(vh[j * kv.pos_stride]);
    out[idx] = __float2half(acc);
}

void attention_naive(const half* q, const half* k, const half* v, half* out, float* scores, int T,
                     int q_start, int H, int D, KVLayout kv, cudaStream_t stream) {
    if (T == 0) return;
    const int Tk = q_start + T;
    constexpr int kThreads = 256;
    const size_t n_scores = (size_t)H * T * Tk;
    attn_scores_kernel<<<(unsigned)((n_scores + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        q, k, scores, T, Tk, q_start, H, D, kv);
    KERNEL_CHECK();
    const int rows = H * T;
    attn_softmax_kernel<<<ceil_div(rows, kThreads / 32), kThreads, 0, stream>>>(scores, T, Tk,
                                                                                q_start, rows);
    KERNEL_CHECK();
    attn_pv_kernel<<<ceil_div(T * H * D, kThreads), kThreads, 0, stream>>>(scores, v, out, T, Tk,
                                                                           q_start, H, D, kv);
    KERNEL_CHECK();
}

}  // namespace

void launch_attention_naive(const half* q, const half* k, const half* v, half* out, float* scores,
                            int T, int H, int D, cudaStream_t stream) {
    attention_naive(q, k, v, out, scores, T, /*q_start=*/0, H, D, {(size_t)H * D, (size_t)D},
                    stream);
}

void launch_attention_naive_cache(const half* q, const half* k_cache, const half* v_cache,
                                  half* out, float* scores, int slot, int start_pos, int T, int H,
                                  int D, int max_seq, cudaStream_t stream) {
    const size_t slot_offset = (size_t)slot * H * max_seq * D;
    attention_naive(q, k_cache + slot_offset, v_cache + slot_offset, out, scores, T, start_pos, H,
                    D, {(size_t)D, (size_t)max_seq * D}, stream);
}
