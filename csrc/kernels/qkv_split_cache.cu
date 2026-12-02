// Split the fused QKV GEMM output into q, k, v and add the bias   (plan §9.4)
//
// Input qkv[N, 3C] holds, for each token, 768 query values, then 768 key values, then 768 value
// values (HF's c_attn output order). Each part is [H, D] = 12 heads × 64 dims.
// q is pre-multiplied by q_scale (1/sqrt(D)) here so attention doesn't have to do it.
//
// Day 5 version: k and v go to separate [N, H, D] buffers. On Day 8 this kernel also writes
// k and v into the KV cache.

#include "tinyserve/cuda_utils.h"
#include "tinyserve/kernels.h"

__global__ void split_qkv_kernel(const half* __restrict__ qkv, const half* __restrict__ b_qkv,
                                 half* __restrict__ q_out, half* __restrict__ k_out,
                                 half* __restrict__ v_out, int N, int C, float q_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over N * C
    if (idx >= N * C) return;
    int t = idx / C, c = idx % C;  // [N, C] and [N, H, D] share the same flat index
    const half* row = qkv + (size_t)t * 3 * C;
    float qv = __half2float(row[c]) + __half2float(b_qkv[c]);
    float kv = __half2float(row[C + c]) + __half2float(b_qkv[C + c]);
    float vv = __half2float(row[2 * C + c]) + __half2float(b_qkv[2 * C + c]);
    q_out[idx] = __float2half(qv * q_scale);
    k_out[idx] = __float2half(kv);
    v_out[idx] = __float2half(vv);
}

void launch_split_qkv(const half* qkv, const half* b_qkv, half* q, half* k, half* v, int N, int H,
                      int D, float q_scale, cudaStream_t stream) {
    if (N == 0) return;
    const int C = H * D;
    constexpr int kThreads = 256;
    split_qkv_kernel<<<ceil_div(N * C, kThreads), kThreads, 0, stream>>>(qkv, b_qkv, q, k, v, N, C,
                                                                         q_scale);
    KERNEL_CHECK();
}
