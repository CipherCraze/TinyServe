cmake_minimum_required(VERSION 3.24)
project(tinyserve LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# T4 = sm_75, local RTX 3050 Laptop = sm_86, L4 = sm_89.
# Override with -DCMAKE_CUDA_ARCHITECTURES=86 for a faster single-GPU build.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "75;86;89")
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(TINYSERVE_BUILD_TESTS "Build tests" ON)
option(TINYSERVE_BUILD_PYTHON "Build pybind11 module" ON)
option(TINYSERVE_NVTX "NVTX ranges for Nsight Systems (near-zero cost without a profiler)" ON)

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()
if(WIN32)
  # <windows.h> (pulled in by NVTX) otherwise defines min/max macros that break std::min/max.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

find_package(CUDAToolkit REQUIRED)
include(FetchContent)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(json)

file(GLOB KERNEL_SRC CONFIGURE_DEPENDS csrc/kernels/*.cu)
file(GLOB RUNTIME_SRC CONFIGURE_DEPENDS csrc/runtime/*.cpp)

add_library(tinyserve_core STATIC ${KERNEL_SRC} ${RUNTIME_SRC})
target_include_directories(tinyserve_core PUBLIC csrc/include)
target_link_libraries(tinyserve_core PUBLIC CUDA::cudart CUDA::cublas nlohmann_json::nlohmann_json)
set_target_properties(tinyserve_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)
target_compile_options(tinyserve_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo --expt-relaxed-constexpr>)
# -lineinfo lets Nsight Compute map hot spots back to source lines.
if(TINYSERVE_NVTX)
  # NVTX 3 is header-only (CUDA include dir); on Linux it needs libdl to find the profiler.
  target_compile_definitions(tinyserve_core PUBLIC TINYSERVE_NVTX)
  if(TARGET CUDA::nvtx3)
    target_link_libraries(tinyserve_core PUBLIC CUDA::nvtx3)
  else()
    target_link_libraries(tinyserve_core PUBLIC ${CMAKE_DL_LIBS})
  endif()
endif()

# ---- Tools ---------------------------------------------------------------
# Each tool is added only once its source file exists, so the build works at
# every stage of the day-by-day plan.
add_executable(device_info csrc/tools/device_info.cpp)
target_link_libraries(device_info PRIVATE tinyserve_core)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/tools/generate_cli.cpp)
  add_executable(generate_cli csrc/tools/generate_cli.cpp)
  target_link_libraries(generate_cli PRIVATE tinyserve_core)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/tools/bench_kernels.cu)
  add_executable(bench_kernels csrc/tools/bench_kernels.cu)
  target_link_libraries(bench_kernels PRIVATE tinyserve_core)
endif()

# ---- Tests ---------------------------------------------------------------
if(TINYSERVE_BUILD_TESTS)
  if(MSVC)
    # Use the same C runtime as the rest of the project on Windows.
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  endif()
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  file(GLOB TEST_SRC CONFIGURE_DEPENDS tests/cpp/*.cpp)
  add_executable(tinyserve_tests ${TEST_SRC})
  target_link_libraries(tinyserve_tests PRIVATE tinyserve_core GTest::gtest_main)
  # Lets tests find weights/gpt2/model.safetensors without extra setup.
  target_compile_definitions(tinyserve_tests PRIVATE
      TINYSERVE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  include(GoogleTest)
  gtest_discover_tests(tinyserve_tests DISCOVERY_MODE PRE_TEST)
endif()

# ---- Python module (Day 6; server on Day 23) ----------------------------------------------
if(TINYSERVE_BUILD_PYTHON AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/bindings/pybind_module.cpp)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  # v2.13+ is needed for Python 3.13 (the plan used v2.12.0).
  FetchContent_Declare(pybind11 GIT_REPOSITORY https://github.com/pybind/pybind11 GIT_TAG v2.13.6)
  set(PYBIND11_FINDPYTHON ON)  # reuse the Python found above instead of its legacy search
  FetchContent_MakeAvailable(pybind11)
  pybind11_add_module(_tinyserve csrc/bindings/pybind_module.cpp)
  target_link_libraries(_tinyserve PRIVATE tinyserve_core)
endif()
