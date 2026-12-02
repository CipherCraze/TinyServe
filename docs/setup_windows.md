# Building TinyServe on Windows (local RTX 3050)

Status on this machine: everything below is installed and the build passes (7/7 tests).

| Tool | Status | What it does |
|---|---|---|
| NVIDIA driver | ✅ installed (supports CUDA up to 13.2) | Lets programs talk to the GPU |
| MSVC compiler (VS 2026 Build Tools) | ✅ installed, **plus the v14.50 toolset** | Compiles the C++ parts; `nvcc` needs it on Windows |
| CUDA Toolkit 13.2 | ✅ installed | Provides `nvcc` (the CUDA compiler), cuBLAS, Nsight tools |
| CMake + Ninja | ✅ installed into `.venv` via pip | Build system |

## 1. Install the CUDA Toolkit (one time, ~3 GB)

1. Download **CUDA Toolkit 13.2 Update 2 (13.2.2)** from the archive:
   https://developer.nvidia.com/cuda-toolkit-archive → 13.2.2 → Windows → x86_64 → 11 →
   exe (local). The driver on this machine supports up to CUDA 13.2, so newer toolkits
   (13.3, 13.4) would need a driver update.
2. Run it and choose **Express** install. It also installs Nsight Systems and Nsight Compute.
   The "Nsight for Visual Studio ... not found" message is harmless: that is an add-on for the
   full Visual Studio IDE, which we don't use.
3. Open a **new** terminal and check: `nvcc --version`.

> The plan says CUDA 12.x; 13.x works the same for this project and still supports the T4 (sm_75),
> your RTX 3050 (sm_86) and the L4 (sm_89). CI keeps using a 12.4 container.

## 2. Build

**Easiest:** from any cmd window, run

```bat
C:\Users\LENOVO\Music\TinyServe\scripts\build_windows.bat
```

It sets up the compiler, builds everything and runs `device_info` and the tests.

### ⚠️ Known problem: MSVC 14.52 crashes nvcc

CUDA 13.x's front end crashes with the newest MSVC toolset (14.52, from a Visual Studio 2026
update) on *any* file, even an empty `main()`:

```
nvcc error   : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)
```

Fix: install the older toolset side by side (Visual Studio Installer → Build Tools 2026 →
Modify → Individual components → "MSVC Build Tools for x64/x86 (v14.50)") and select it with
`vcvars64.bat -vcvars_ver=14.50`. `build_windows.bat` already does this.

### Manual build

In a cmd window:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.50
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64;%PATH%"
cd C:\Users\LENOVO\Music\TinyServe
.venv\Scripts\activate
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DTINYSERVE_BUILD_PYTHON=OFF
cmake --build build
```

The first configure downloads nlohmann/json and GoogleTest, so it needs internet access.

## 3. Run (Day 1 and Day 2 checkpoints)

```bat
build\device_info.exe          :: Day 1: prints GPU name, SM count, memory, sm_86
build\tinyserve_tests.exe      :: Day 2: Weights.LoadsGPT2AndMatchesFile must PASS (not SKIP)
```

The weights test needs `weights\gpt2\model.safetensors`. Get it with
`python scripts\download_weights.py`, then cross-check with `python scripts\inspect_weights.py`.
Its sample values should match the ones the C++ test prints.

## Python for PyTorch (Day 3 onwards)

The system default Python is 3.15, which PyTorch may not support yet, so the reference dumps use
a separate **Python 3.13** environment, `.venv-ref` (Python 3.13 is already installed here):

```bat
uv venv -p 3.13 .venv-ref
uv pip install -p .venv-ref torch --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv-ref transformers tiktoken numpy safetensors
.venv-ref\Scripts\python scripts\dump_reference.py
```

The dump script loads the weights from `weights\gpt2`, so nothing is downloaded twice.
