#include "tinyserve/ref_dump.h"

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

RefTensor load_ref(const std::string& dir, const std::string& stem) {
    const std::string base = dir + "/" + stem;
    std::ifstream jf(base + ".json");
    if (!jf) throw std::runtime_error("ref: cannot open " + base + ".json");
    nlohmann::json j = nlohmann::json::parse(jf);

    RefTensor r;
    r.shape = j.at("shape").get<std::vector<int64_t>>();
    r.ids = j.at("ids").get<std::vector<int32_t>>();
    r.prompt = j.value("prompt", "");

    std::ifstream bf(base + ".bin", std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("ref: cannot open " + base + ".bin");
    const auto bytes = static_cast<size_t>(bf.tellg());
    if (bytes != static_cast<size_t>(r.numel()) * sizeof(float))
        throw std::runtime_error("ref: " + base + ".bin has " + std::to_string(bytes) +
                                 " bytes, expected " + std::to_string(r.numel() * 4));
    r.data.resize(static_cast<size_t>(r.numel()));
    bf.seekg(0);
    bf.read(reinterpret_cast<char*>(r.data.data()), static_cast<std::streamsize>(bytes));
    return r;
}

CompareStats compare(const float* got, const float* ref, size_t n) {
    double dot = 0, ng = 0, nr = 0, max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i], b = ref[i];
        dot += a * b;
        ng += a * a;
        nr += b * b;
        max_abs = std::fmax(max_abs, std::fabs(a - b));
        max_ref = std::fmax(max_ref, std::fabs(b));
    }
    CompareStats s;
    s.cosine = (ng > 0 && nr > 0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : (ng == nr ? 1.0 : 0.0);
    s.max_abs = max_abs;
    s.rel_max = max_ref > 0 ? max_abs / max_ref : max_abs;
    return s;
}
