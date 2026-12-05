// Decode attention: ONE new query per sequence, against all its cached keys   (plan §9.7)
//
// During decoding each sequence adds one token per step. Its query q (pre-scaled by 1/sqrt(D))
// attends to the T = seq_len keys/values of its KV-cache slot (positions 0 .. T-1, the newest
// one written by split_qkv_cache just before):
//     s_j = q · k_j,   p = softmax(s),   out = Σ_j p_j · v_j
// No causal mask is needed: the one query is the newest token, so it may see every key.
//
// Grid (H, B): one block of 128 threads per (head, sequence).
//   1. q (D values) -> shared memory.
//   2. Scores: thread t takes keys j = t, t+128, ...; s_j -> shared memory (T <= max_seq floats).
//   3. Block-reduce max m; p_j = exp(s_j - m); block-reduce the sum l.
//   4. Output: the 128 threads form 128/D groups of D (2 groups for D = 64). Thread (g, d) sums
//      p_j · V[j][d] over j = g, g+G, ...: neighbouring threads read neighbouring d, so each
//      V row is read with one coalesced access. The groups are then added in shared memory.
//
// Cost is O(T) per (sequence, head) instead of the O(T²) of re-running naive attention.
// Simple on purpose; Day 16+ can optimize (vector loads, split-K "flash-decoding" for small B).

#include <math_constants.h>

#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

// Every thread gets the result. `red` is kWarps floats of shared scratch.
__device__ float block_reduce_max(float v, float* red) {
    v = warp_reduce_max(v);
    __syncthreads();  // `red` may still be in use by a previous reduction
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    v = (threadIdx.x % 32 < kWarps) ? red[threadIdx.x % 32] : -CUDART_INF_F;
    return warp_reduce_max(v);
}

__device__ float block_reduce_sum(float v, float* red) {
    v = warp_reduce_sum(v);
    __syncthreads();
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    v = (threadIdx.x % 32 < kWarps) ? red[threadIdx.x % 32] : 0.f;
    return warp_reduce_sum(v);
}

__global__ void __launch_bounds__(kThreads)
    decode_attention_kernel(const half* __restrict__ q, const half* __restrict__ k_cache,
                            const half* __restrict__ v_cache, half* __restrict__ out,
                            const int* __restrict__ seq_slot, const int* __restrict__ seq_len,
                            int H, int D, int max_seq) {
    extern __shared__ float smem[];
    float* s = smem;               // [max_seq] scores, then probabilities
    float* qs = s + max_seq;       // [D] the query
    float* part = qs + D;          // [kThreads] per-group partial outputs
    float* red = part + kThreads;  // [kWarps] reduction scratch

    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int T = seq_len[b];
    const size_t base = ((size_t)seq_slot[b] * H + h) * max_seq * D;  // (slot, head, pos 0)
    const half* K = k_cache + base;
    const half* V = v_cache + base;
    const size_t qo = ((size_t)b * H + h) * D;  // q and out are [B, H, D]

    for (int d = tid; d < D; d += kThreads) qs[d] = __half2float(q[qo + d]);
    __syncthreads();

    // 2. Scores. Only positions < T are read: anything after is stale or unwritten.
    float m = -CUDART_INF_F;
    for (int j = tid; j < T; j += kThreads) {
        const half* kj = K + (size_t)j * D;
        float acc = 0.f;
        for (int d = 0; d < D; ++d) acc += qs[d] * __half2float(kj[d]);
        s[j] = acc;
        m = fmaxf(m, acc);
    }
    // 3. Softmax statistics.
    m = block_reduce_max(m, red);
    float l = 0.f;
    for (int j = tid; j < T; j += kThreads) {
        const float e = __expf(s[j] - m);
        s[j] = e;
        l += e;
    }
    l = block_reduce_sum(l, red);  // its __syncthreads() also make every s[j] visible

    // 4. out[d] = Σ_j p_j V[j][d] / l, with G groups of D threads splitting the j range.
    const int G = kThreads / D, g = tid / D, d = tid % D;
    float acc = 0.f;
    if (g < G)
        for (int j = g; j < T; j += G) acc += s[j] * __half2float(V[(size_t)j * D + d]);
    part[tid] = acc;
    __syncthreads();
    if (tid < D) {
        float total = 0.f;
        for (int gg = 0; gg < G; ++gg) total += part[gg * D + tid];
        out[qo + tid] = __float2half(total / l);
    }
}

}  // namespace

void launch_decode_attention(const half* q, const half* k_cache, const half* v_cache, half* out,
                             const int* seq_slot, const int* seq_len, int B, int H, int D,
                             int max_seq, cudaStream_t stream) {
    if (D < 1 || D > kThreads)
        throw std::invalid_argument("decode_attention: head_dim must be in [1, 128]");
    const size_t smem = ((size_t)max_seq + D + kThreads + kWarps) * sizeof(float);
    if (max_seq < 1 || smem > 48 * 1024)
        throw std::invalid_argument("decode_attention: max_seq must be in [1, ~12000]");
    if (B == 0) return;
    decode_attention_kernel<<<dim3(H, B), kThreads, smem, stream>>>(
        q, k_cache, v_cache, out, seq_slot, seq_len, H, D, max_seq);
    KERNEL_CHECK();
}
