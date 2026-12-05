// Python bindings for the TinyServe engine (pybind11). Built as the `_tinyserve` module.
// Day 6: exposes GPT2Model so Python tests can compare it with Hugging Face directly.
// Day 8: KV-cache slots (num_slots, forward_cached). Day 9: decode steps, KV-cached generation.
// Day 11: sampling (temperature / top-k / top-p, seeded).
// Day 13: greedy prefill/decode steps and device/memory info for scripts/bench_e2e.py.

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <stdexcept>

#include "tinyserve/cuda_utils.h"
#include "tinyserve/model.h"

namespace py = pybind11;

namespace {

py::array_t<float> to_numpy(const std::vector<float>& v, std::vector<py::ssize_t> shape) {
    py::array_t<float> a(shape);
    std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(float));
    return a;
}

}  // namespace

PYBIND11_MODULE(_tinyserve, m) {
    m.doc() = "TinyServe: GPT-2 inference engine in C++/CUDA";

    m.def(
        "gpu_memory_info",
        [] {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            return py::make_tuple(free_b, total_b);
        },
        "(free, total) bytes of GPU memory on the current device (cudaMemGetInfo), the same "
        "call torch.cuda.mem_get_info() makes.");
    m.def(
        "device_info",
        [] {
            int dev = 0, driver = 0, runtime = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            cudaDeviceProp p{};
            CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
            CUDA_CHECK(cudaDriverGetVersion(&driver));
            CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
            py::dict d;
            d["name"] = std::string(p.name);
            d["sm"] = p.major * 10 + p.minor;
            d["cuda_driver_api"] =
                std::to_string(driver / 1000) + "." + std::to_string(driver % 1000 / 10);
            d["cuda_runtime"] =
                std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10);
            return d;
        },
        "GPU name, compute capability and CUDA driver/runtime versions.");

    py::class_<GPT2Model>(m, "GPT2Model")
        .def(py::init<const std::string&, int, int>(), py::arg("weights_path"),
             py::arg("max_tokens") = 1024, py::arg("num_slots") = 8,
             "Load model.safetensors onto the GPU and preallocate all buffers, including a KV "
             "cache of num_slots sequences x max_tokens positions.")
        .def_property_readonly("vocab_size",
                               [](const GPT2Model& s) { return s.config().vocab_size; })
        .def_property_readonly("n_layer", [](const GPT2Model& s) { return s.config().n_layer; })
        .def_property_readonly("max_tokens", &GPT2Model::max_tokens)
        .def_property_readonly("num_slots",
                               [](const GPT2Model& s) { return s.kv_cache().num_slots(); })
        .def_property_readonly("kv_cache_bytes",
                               [](const GPT2Model& s) { return s.kv_cache().bytes(); })
        .def(
            "forward_logits",
            [](GPT2Model& self, const std::vector<int32_t>& ids, bool all_positions) {
                std::vector<float> logits;
                {
                    py::gil_scoped_release release;  // let other Python threads run meanwhile
                    logits = self.forward_logits(ids, all_positions);
                }
                const py::ssize_t V = self.config().vocab_size;
                if (all_positions) return to_numpy(logits, {(py::ssize_t)ids.size(), V});
                return to_numpy(logits, {V});
            },
            py::arg("ids"), py::arg("all_positions") = false,
            "FP32 logits: shape [V] for the last position, or [T, V] with all_positions=True.")
        .def(
            "forward_cached",
            [](GPT2Model& self, int slot, int start_pos, const std::vector<int32_t>& ids,
               bool all_positions) {
                std::vector<float> logits;
                {
                    py::gil_scoped_release release;
                    logits = self.forward_cached(slot, start_pos, ids, all_positions);
                }
                const py::ssize_t V = self.config().vocab_size;
                if (all_positions) return to_numpy(logits, {(py::ssize_t)ids.size(), V});
                return to_numpy(logits, {V});
            },
            py::arg("slot"), py::arg("start_pos"), py::arg("ids"), py::arg("all_positions") = false,
            "Run ids at positions start_pos.. of KV-cache `slot`, reusing the keys/values earlier "
            "calls stored there for positions < start_pos. Logits as in forward_logits.")
        .def(
            "forward_debug",
            [](GPT2Model& self, const std::vector<int32_t>& ids) {
                std::map<std::string, std::vector<float>> acts;
                {
                    py::gil_scoped_release release;
                    acts = self.forward_debug(ids);
                }
                py::dict out;
                const py::ssize_t T = ids.size();
                for (auto& [name, v] : acts) {
                    const py::ssize_t cols = (py::ssize_t)v.size() / T;
                    out[py::str(name)] = to_numpy(v, {T, cols});
                }
                return out;
            },
            py::arg("ids"),
            "Activations by name (embed, ln1_0, block_0..block_11, ln_f, logits), each [T, *].")
        .def(
            "prefill_greedy",
            [](GPT2Model& self, int slot, const std::vector<int32_t>& ids) {
                py::gil_scoped_release release;
                return self.forward_greedy(BatchPlan::prefill(slot, 0, ids))[0];
            },
            py::arg("slot"), py::arg("ids"),
            "Prefill a fresh sequence into KV-cache `slot` and return its greedy next token "
            "(GPU argmax; only 4 bytes come back).")
        .def(
            "decode_greedy",
            [](GPT2Model& self, const std::vector<int>& slots, const std::vector<int>& positions,
               const std::vector<int32_t>& tokens) {
                if (slots.size() != positions.size() || slots.size() != tokens.size())
                    throw std::invalid_argument(
                        "decode_greedy: slots, positions, tokens differ in length");
                std::vector<BatchPlan::DecodeItem> items;
                for (size_t i = 0; i < slots.size(); ++i)
                    items.push_back({slots[i], positions[i], tokens[i]});
                py::gil_scoped_release release;
                return self.forward_greedy(BatchPlan::decode(items));
            },
            py::arg("slots"), py::arg("positions"), py::arg("tokens"),
            "One decode step like decode(), returning the greedy next token of each sequence "
            "(GPU argmax) instead of the logits.")
        .def(
            "decode",
            [](GPT2Model& self, const std::vector<int>& slots, const std::vector<int>& positions,
               const std::vector<int32_t>& tokens) {
                if (slots.size() != positions.size() || slots.size() != tokens.size())
                    throw std::invalid_argument(
                        "decode: slots, positions, tokens differ in length");
                std::vector<BatchPlan::DecodeItem> items;
                for (size_t i = 0; i < slots.size(); ++i)
                    items.push_back({slots[i], positions[i], tokens[i]});
                std::vector<float> logits;
                {
                    py::gil_scoped_release release;
                    logits = self.forward(BatchPlan::decode(items));
                }
                return to_numpy(logits, {(py::ssize_t)slots.size(), self.config().vocab_size});
            },
            py::arg("slots"), py::arg("positions"), py::arg("tokens"),
            "One decode step: tokens[i] goes to position positions[i] of KV-cache slot slots[i] "
            "and attends to that slot's positions 0..positions[i]. Returns logits [B, V].")
        .def(
            "generate",
            [](GPT2Model& self, const std::vector<int32_t>& ids, int max_new_tokens,
               float temperature, int top_k, float top_p, uint64_t seed, bool stop_at_eos) {
                SamplingParams p;
                p.temperature = temperature;
                p.top_k = top_k;
                p.top_p = top_p;
                p.seed = seed;
                py::gil_scoped_release release;
                return self.generate(ids, max_new_tokens, p, stop_at_eos);
            },
            py::arg("ids"), py::arg("max_new_tokens"), py::arg("temperature") = 1.0f,
            py::arg("top_k") = 0, py::arg("top_p") = 1.0f, py::arg("seed") = 0,
            py::arg("stop_at_eos") = true,
            "KV-cached generation. temperature=0 is greedy (GPU argmax); otherwise sample from "
            "softmax(logits/temperature) limited by top_k (0 = off) and top_p (1 = off). The same "
            "seed gives the same tokens. Returns the new tokens.")
        .def("generate_greedy", &GPT2Model::generate_greedy, py::arg("ids"),
             py::arg("max_new_tokens"), py::arg("stop_at_eos") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Greedy decoding with the KV cache (one prefill, then one decode step per token). "
             "Returns the new tokens.")
        .def("generate_greedy_recompute", &GPT2Model::generate_greedy_recompute, py::arg("ids"),
             py::arg("max_new_tokens"), py::arg("stop_at_eos") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Day 6 reference: greedy decoding that re-runs the whole sequence for every token.");
}
