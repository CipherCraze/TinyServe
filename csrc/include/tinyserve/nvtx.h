#pragma once
// NVTX ranges: named spans ("layer_3", "attention", "lm_head") that Nsight Systems shows on its
// timeline above the GPU kernels, so a profile is readable (plan §15.1).
//
//   { NvtxRange r("lm_head"); ... }   // the range lasts until the end of the scope
//
// NVTX 3 is header-only and ships with the CUDA toolkit. Without a profiler attached a range
// costs a few nanoseconds (one check of a function pointer). Build with
// -DTINYSERVE_NVTX=OFF to compile them out completely.
//
// Note: ranges mark when the CPU *issues* work. The GPU runs it a bit later; Nsight Systems
// draws both, and the engine synchronizes at the end of every step, so a step's GPU work always
// finishes inside the step's range.

#ifdef TINYSERVE_NVTX
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX  // nvToolsExt.h includes <windows.h>, whose min/max macros break std::min/max
#endif
#include <nvtx3/nvToolsExt.h>

class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
#else
class NvtxRange {
public:
    explicit NvtxRange(const char*) {}
};
#endif
