#include "tinyserve/gemm.h"

#include "tinyserve/cuda_utils.h"

void gemm_xw(cublasHandle_t h, const half* X, const half* W, half* Y, int M, int in, int out) {
    // Column-major view: Yᵀ(out×M) = Wᵀ(out×in) · Xᵀ(in×M), i.e. "colmajor(W) · colmajor(X)".
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N,
                              /*m=*/out, /*n=*/M, /*k=*/in, &alpha, W, CUDA_R_16F, /*lda=*/out, X,
                              CUDA_R_16F, /*ldb=*/in, &beta, Y, CUDA_R_16F, /*ldc=*/out,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void gemm_x_wT(cublasHandle_t h, const half* X, const half* Wt, half* Y, int M, int K, int N) {
    // Wt is row-major [N, K] = column-major [K, N]; OP_T turns it into the [N, K] we need.
    // Column-major view: Yᵀ(N×M) = Wt(N×K) · Xᵀ(K×M).
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                              /*m=*/N, /*n=*/M, /*k=*/K, &alpha, Wt, CUDA_R_16F, /*lda=*/K, X,
                              CUDA_R_16F, /*ldb=*/K, &beta, Y, CUDA_R_16F, /*ldc=*/N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void gemm_x_wT(cublasHandle_t h, const half* X, const half* Wt, float* Y, int M, int K, int N) {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                              /*m=*/N, /*n=*/M, /*k=*/K, &alpha, Wt, CUDA_R_16F, /*lda=*/K, X,
                              CUDA_R_16F, /*ldb=*/K, &beta, Y, CUDA_R_32F, /*ldc=*/N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
