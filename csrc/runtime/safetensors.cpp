#include "tinyserve/safetensors.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

size_t dtype_bytes(const std::string& dtype) {
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    throw std::runtime_error("safetensors: unknown dtype " + dtype);
}

}  // namespace

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("safetensors: cannot open " + path);
    file_size_ = static_cast<uint64_t>(f.tellg());
    f.seekg(0);

    // 1) First 8 bytes: little-endian header length.
    unsigned char len_bytes[8];
    if (file_size_ < 8 || !f.read(reinterpret_cast<char*>(len_bytes), 8))
        throw std::runtime_error("safetensors: file too small: " + path);
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | len_bytes[i];
    if (header_len > 100ull * 1024 * 1024 || 8 + header_len > file_size_)
        throw std::runtime_error("safetensors: bad header length in " + path);
    data_start_ = 8 + header_len;

    // 2) JSON header.
    std::string header(header_len, '\0');
    if (!f.read(header.data(), static_cast<std::streamsize>(header_len)))
        throw std::runtime_error("safetensors: truncated header in " + path);
    nlohmann::json j = nlohmann::json::parse(header);

    // 3) One entry per tensor. "__metadata__" is optional free-form info; skip it.
    const uint64_t data_size = file_size_ - data_start_;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& v = it.value();
        SafetensorEntry e;
        e.dtype = v.at("dtype").get<std::string>();
        e.shape = v.at("shape").get<std::vector<int64_t>>();
        auto offs = v.at("data_offsets").get<std::vector<uint64_t>>();
        if (offs.size() != 2) throw std::runtime_error("safetensors: bad offsets for " + it.key());
        e.begin = offs[0];
        e.end = offs[1];
        if (e.end < e.begin || e.end > data_size)
            throw std::runtime_error("safetensors: offsets out of range for " + it.key());
        if (e.nbytes() != static_cast<uint64_t>(e.numel()) * dtype_bytes(e.dtype))
            throw std::runtime_error("safetensors: size/shape mismatch for " + it.key());
        tensors_.emplace(it.key(), std::move(e));
    }
}

const SafetensorEntry& SafetensorsFile::at(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
    return it->second;
}

void SafetensorsFile::read_raw(const SafetensorEntry& e, void* dst) const {
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("safetensors: cannot reopen " + path_);
    f.seekg(static_cast<std::streamoff>(data_start_ + e.begin));
    if (!f.read(static_cast<char*>(dst), static_cast<std::streamsize>(e.nbytes())))
        throw std::runtime_error("safetensors: short read in " + path_);
}
