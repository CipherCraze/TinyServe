# Building TinyServe on Windows (local RTX 3050)

You need four things. Two are already installed on this machine.

| Tool | Status | What it does |
|---|---|---|
| NVIDIA driver | ✅ installed (supports CUDA up to 13.2) | Lets programs talk to the GPU |
| MSVC compiler (VS 2026 Build Tools) | ✅ installed | Compiles the C++ parts; `nvcc` needs it on Windows |
| **CUDA Toolkit** | ❌ **install this** | Provides `nvcc` (the CUDA compiler), cuBLAS, Nsight tools |
| CMake + Ninja | ✅ installed into `.venv` via pip | Build system |

## 1. Install the CUDA Toolkit (one time, ~3 GB)

1. Download **CUDA Toolkit 13.2 Update 2 (13.2.2)** from the archive:
   https://developer.nvidia.com/cuda-toolkit-archive → 13.2.2 → Windows → x86_64 → 11 →
   exe (local). The driver on this machine supports up to CUDA 13.2, so newer toolkits
   (13.3, 13.4) would need a driver update. 13.2 officially supports Visual Studio 2026.
2. Run it and choose **Express** install. It also installs Nsight Systems and Nsight Compute.
3. Open a **new** terminal and check: `nvcc --version`.

> The plan says CUDA 12.x; 13.x works the same for this project and still supports the T4 (sm_75),
> your RTX 3050 (sm_86) and the L4 (sm_89). CI keeps using a 12.4 container.

## 2. Build

Open **"x64 Native Tools Command Prompt for VS"** from the Start menu (this puts MSVC on the PATH),
then:

```bat
cd C:\Users\LENOVO\Music\TinyServe
.venv\Scripts\activate
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DTINYSERVE_BUILD_PYTHON=OFF
cmake --build build
```

The first configure downloads nlohmann/json and GoogleTest, so it needs internet access.

If `nvcc` complains about an *unsupported Microsoft Visual Studio version*, reconfigure with:

```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DTINYSERVE_BUILD_PYTHON=OFF -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler"
```

## 3. Run (Day 1 and Day 2 checkpoints)

```bat
build\device_info.exe          :: Day 1: prints GPU name, SM count, memory, sm_86
build\tinyserve_tests.exe      :: Day 2: Weights.LoadsGPT2AndMatchesFile must PASS (not SKIP)
```

The weights test needs `weights\gpt2\model.safetensors`. Get it with
`python scripts\download_weights.py`, then cross-check with `python scripts\inspect_weights.py`.
Its sample values should match the ones the C++ test prints.

## Python for PyTorch (Day 3 onwards)

The system Python is 3.15. PyTorch may not ship wheels for it yet, so for the reference dumps
create a separate **Python 3.12** environment and install `requirements-ref.txt` plus the CUDA
build of torch from https://pytorch.org.
