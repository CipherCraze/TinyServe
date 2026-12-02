#pragma once
// Reader for the .safetensors file format (plan §7.3).
//
//   [ 8 bytes: uint64 little-endian N ][ N bytes: UTF-8 JSON header ][ raw tensor bytes ... ]
//   JSON: { "wte.weight": {"dtype":"F32","shape":[50257,768],"data_offsets":[begin,end]}, ...,
//           "__metadata__": {...} }
//   Offsets are relative to the start of the data section (8 + N).
//
// This class only parses the header and reads raw bytes; it knows nothing about GPT-2.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct SafetensorEntry {
    std::string dtype;            // e.g. "F32", "F16"
    std::vector<int64_t> shape;   // e.g. {50257, 768}
    uint64_t begin = 0, end = 0;  // byte offsets inside the data section

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
    uint64_t nbytes() const { return end - begin; }
};

class SafetensorsFile {
public:
    // Opens the file and parses the header. Throws std::runtime_error on malformed input.
    explicit SafetensorsFile(const std::string& path);

    const std::map<std::string, SafetensorEntry>& tensors() const { return tensors_; }
    const SafetensorEntry& at(const std::string& name) const;  // throws if missing
    bool contains(const std::string& name) const { return tensors_.count(name) != 0; }

    // Copies the raw bytes of one tensor into host memory at `dst` (must hold e.nbytes()).
    void read_raw(const SafetensorEntry& e, void* dst) const;

private:
    std::string path_;
    uint64_t data_start_ = 0;  // 8 + header length
    uint64_t file_size_ = 0;
    std::map<std::string, SafetensorEntry> tensors_;
};
