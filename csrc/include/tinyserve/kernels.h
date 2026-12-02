#pragma once
// Launch functions for every TinyServe CUDA kernel (plan §5).
// Each kernel lives in csrc/kernels/*.cu; this header is plain C++ so .cpp files can call them.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

// csrc/kernels/convert.cu — used by the weight loader (plan §7.3, step 3).
void launch_f32_to_f16(const float* in, half* out, size_t n, cudaStream_t stream = 0);

// csrc/kernels/embedding.cu (plan §9.1): out[t] = wte[ids[t]] + wpe[pos[t]].
// ids, pos: device int32 [N]; wte [V, C], wpe [T_max, C], out [N, C]. C must be even.
void launch_embedding(const int* ids, const int* pos, const half* wte, const half* wpe, half* out,
                      int N, int C, cudaStream_t stream = 0);

// csrc/kernels/layernorm.cu (plan §9.2): per-row LayerNorm, FP32 statistics. C <= 1024.
// x, out: [rows, C]; gamma, beta: [C]. out must not alias x.
void launch_layernorm(const half* x, const half* gamma, const half* beta, half* out, int rows,
                      int C, float eps, cudaStream_t stream = 0);

// csrc/kernels/layernorm.cu (plan §9.2), fused:
//   x_inout = x_inout + delta + bias  (in place);  ln_out = LayerNorm(x_inout; gamma, beta)
// x_inout, delta, ln_out: [rows, C]; bias, gamma, beta: [C]. C <= 1024. No aliasing.
void launch_residual_bias_layernorm(half* x_inout, const half* delta, const half* bias,
                                    const half* gamma, const half* beta, half* ln_out, int rows,
                                    int C, float eps, cudaStream_t stream = 0);

// csrc/kernels/qkv_split_cache.cu (plan §9.4, Day 5 version without the KV cache):
// qkv [N, 3C] (no bias) -> q, k, v [N, H, D] with bias added; q also multiplied by q_scale.
void launch_split_qkv(const half* qkv, const half* b_qkv, half* q, half* k, half* v, int N, int H,
                      int D, float q_scale, cudaStream_t stream = 0);

// csrc/kernels/attention_naive.cu (plan §9.5): causal attention for ONE sequence of T tokens.
// q (pre-scaled by 1/sqrt(D)), k, v: [T, H, D]; out: [T, H, D] = [T, C].
// scores: float scratch of H * T * T elements.
void launch_attention_naive(const half* q, const half* k, const half* v, half* out, float* scores,
                            int T, int H, int D, cudaStream_t stream = 0);

// csrc/kernels/bias_act.cu (plan §9.3). x: [rows, C] updated in place; b: [C]. C must be even.
void launch_bias_add(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
void launch_bias_gelu(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
