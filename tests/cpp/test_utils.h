#pragma once
// Shared helpers for the GoogleTest kernel tests.

#include <cuda_fp16.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "tinyserve/cuda_utils.h"

namespace testutil {

inline bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

inline std::string source_dir() {
    return TINYSERVE_SOURCE_DIR;
}

inline std::string weights_path() {
    if (const char* p = std::getenv("TINYSERVE_WEIGHTS")) return p;
    return source_dir() + "/weights/gpt2/model.safetensors";
}

// Reference dumps from scripts/dump_reference.py; precision is "fp32" or "fp16".
inline std::string ref_dir(const std::string& precision) {
    if (const char* p = std::getenv("TINYSERVE_REF")) return std::string(p) + "/" + precision;
    return source_dir() + "/ref/" + precision;
}

inline bool exists(const std::string& path) {
    return std::filesystem::exists(path);
}

// RAII device buffer: cudaMalloc in the constructor, cudaFree in the destructor.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t n) : n_(n) { CUDA_CHECK(cudaMalloc(&p_, n * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) { upload(host); }
    ~DeviceBuffer() { cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return p_; }
    size_t size() const { return n_; }
    void upload(const std::vector<T>& host) {
        CUDA_CHECK(cudaMemcpy(p_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(n_);
        CUDA_CHECK(cudaMemcpy(host.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

inline std::vector<half> to_half(const std::vector<float>& v) {
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

inline std::vector<float> to_float(const std::vector<half>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = __half2float(v[i]);
    return f;
}

// Rounds through FP16, so CPU references see exactly the values the GPU sees.
inline std::vector<float> round_to_half(const std::vector<float>& v) {
    return to_float(to_half(v));
}

}  // namespace testutil
