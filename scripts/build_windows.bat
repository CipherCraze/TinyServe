@echo off
REM Build TinyServe on Windows and run the tests.
REM Usage (from any cmd window):  scripts\build_windows.bat
REM
REM Uses MSVC 14.50 on purpose: CUDA 13.x's front end (cudafe++) crashes with
REM MSVC 14.52 (ACCESS_VIOLATION). See docs/setup_windows.md.
REM The Python module (_tinyserve) is built for .venv-ref (Python 3.13, has PyTorch for the
REM reference tests).

set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin"

call "%VCVARS%" -vcvars_ver=14.50 >nul || (echo MSVC 14.50 not found & exit /b 1)
set "PATH=%CUDA_BIN%;%CUDA_BIN%\x64;%~dp0..\.venv\Scripts;%PATH%"
cd /d "%~dp0.."

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 ^
      -DTINYSERVE_BUILD_PYTHON=ON -DPython_EXECUTABLE=.venv-ref\Scripts\python.exe || exit /b 1
cmake --build build || exit /b 1

build\device_info.exe
build\tinyserve_tests.exe || exit /b 1
.venv-ref\Scripts\python -m pytest -q
