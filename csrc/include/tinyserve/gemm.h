#pragma once
// Row-major matrix multiplies on top of column-major cuBLAS (plan §8.3).
//
// cuBLAS assumes column-major storage. A row-major matrix M[r, c] read as column-major is Mᵀ,
// so we use (A·B)ᵀ = Bᵀ·Aᵀ: asking cuBLAS for "W·X" in its view gives us X·W in ours.
// All inputs/outputs are FP16; accumulation is FP32 (CUBLAS_COMPUTE_32F).

#include <cublas_v2.h>
#include <cuda_fp16.h>

// Y[M, out] = X[M, in] · W[in, out]
// For GPT-2's Conv1D weights, which HF stores as [in_features, out_features].
void gemm_xw(cublasHandle_t h, const half* X, const half* W, half* Y, int M, int in, int out);

// Y[M, N] = X[M, K] · Wtᵀ, where Wt is stored [N, K]
// For the LM head: logits[B, V] = hidden[B, C] · wteᵀ, with wte stored [V, C].
void gemm_x_wT(cublasHandle_t h, const half* X, const half* Wt, half* Y, int M, int K, int N);

// Same as above but writes FP32 output. Used for the LM head: logits are around -100, where FP16
// can only represent steps of 0.0625, enough to turn a near-tie into a tie and flip greedy argmax.
void gemm_x_wT(cublasHandle_t h, const half* X, const half* Wt, float* Y, int M, int K, int N);
