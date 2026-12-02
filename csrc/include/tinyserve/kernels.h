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

// csrc/kernels/bias_act.cu (plan §9.3). x: [rows, C] updated in place; b: [C]. C must be even.
void launch_bias_add(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
void launch_bias_gelu(half* x, const half* b, int rows, int C, cudaStream_t stream = 0);
