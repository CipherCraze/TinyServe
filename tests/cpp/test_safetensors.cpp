// CPU-only tests for the safetensors parser: they build a tiny file by hand, so they need
// neither a GPU nor the real GPT-2 weights, and they run in CI.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyserve/safetensors.h"

namespace {

std::string write_file(const std::string& name, const std::string& header,
                       const std::vector<char>& data) {
    auto path = (std::filesystem::temp_directory_path() / name).string();
    std::ofstream f(path, std::ios::binary);
    uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) f.put(static_cast<char>((n >> (8 * i)) & 0xff));  // little-endian
    f.write(header.data(), header.size());
    f.write(data.data(), data.size());
    return path;
}

std::vector<char> floats_to_bytes(const std::vector<float>& v) {
    std::vector<char> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

}  // namespace

TEST(Safetensors, ParsesHeaderAndReadsData) {
    // Two tensors: a [2,3] matrix (24 bytes) followed by a [2] vector (8 bytes).
    std::vector<float> a = {1, 2, 3, 4, 5, 6}, b = {-1.5f, 7.25f};
    std::vector<char> data = floats_to_bytes(a);
    auto bb = floats_to_bytes(b);
    data.insert(data.end(), bb.begin(), bb.end());
    std::string header = R"({"__metadata__":{"format":"pt"},)"
                         R"("a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
                         R"("b":{"dtype":"F32","shape":[2],"data_offsets":[24,32]}})";
    auto path = write_file("ts_ok.safetensors", header, data);

    SafetensorsFile f(path);
    ASSERT_EQ(f.tensors().size(), 2u);  // __metadata__ is not a tensor
    const auto& ea = f.at("a");
    EXPECT_EQ(ea.dtype, "F32");
    EXPECT_EQ(ea.shape, (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(ea.numel(), 6);

    std::vector<float> out(2);
    f.read_raw(f.at("b"), out.data());
    EXPECT_EQ(out, b);
    EXPECT_FALSE(f.contains("c"));
    EXPECT_THROW(f.at("c"), std::runtime_error);
    std::remove(path.c_str());
}

TEST(Safetensors, RejectsShapeSizeMismatch) {
    // Shape says 3 floats (12 bytes) but offsets cover only 8 bytes.
    std::vector<char> data(8, 0);
    std::string header = R"({"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})";
    auto path = write_file("ts_bad_size.safetensors", header, data);
    EXPECT_THROW(SafetensorsFile{path}, std::runtime_error);
    std::remove(path.c_str());
}

TEST(Safetensors, RejectsOffsetsPastEndOfFile) {
    std::vector<char> data(8, 0);
    std::string header = R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    auto path = write_file("ts_bad_range.safetensors", header, data);
    EXPECT_THROW(SafetensorsFile{path}, std::runtime_error);
    std::remove(path.c_str());
}

TEST(Safetensors, MissingFileThrows) {
    EXPECT_THROW(SafetensorsFile{"definitely_not_here.safetensors"}, std::runtime_error);
}
