#pragma once
// Launch functions for every TinyServe CUDA kernel (plan §5).
// Each kernel lives in csrc/kernels/*.cu; this header is plain C++ so .cpp files can call them.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

// csrc/kernels/convert.cu — used by the weight loader (plan §7.3, step 3).
void launch_f32_to_f16(const float* in, half* out, size_t n, cudaStream_t stream = 0);
