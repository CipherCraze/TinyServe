// Day 1 tool: prints what GPU we are running on.
// Usage: device_info

#include <cstdio>

#include "tinyserve/cuda_utils.h"

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        fprintf(stderr, "No CUDA device found (%s)\n", cudaGetErrorString(err));
        return 1;
    }

    int driver = 0, runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    printf("CUDA driver %d.%d, runtime %d.%d, %d device(s)\n", driver / 1000, (driver % 1000) / 10,
           runtime / 1000, (runtime % 1000) / 10, count);

    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        int mem_clock_khz = 0, bus_width_bits = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, d));
        CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, d));
        // Theoretical peak bandwidth: 2 transfers per clock (DDR) * clock * bus width.
        double peak_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width_bits / 8.0) / 1e9;

        printf("\nDevice %d: %s\n", d, p.name);
        printf("  Compute capability : sm_%d%d\n", p.major, p.minor);
        printf("  SM count           : %d\n", p.multiProcessorCount);
        printf("  Global memory      : %.2f GiB\n", p.totalGlobalMem / (1024.0 * 1024 * 1024));
        printf("  Memory bus         : %d-bit, peak ~%.0f GB/s\n", bus_width_bits, peak_gbs);
        printf("  L2 cache           : %.1f MiB\n", p.l2CacheSize / (1024.0 * 1024));
        printf("  Shared mem / block : %zu KiB (opt-in max %zu KiB)\n", p.sharedMemPerBlock / 1024,
               p.sharedMemPerBlockOptin / 1024);
        printf("  Registers / block  : %d\n", p.regsPerBlock);
        printf("  Warp size          : %d\n", p.warpSize);
        printf("  Max threads / block: %d\n", p.maxThreadsPerBlock);
    }
    return 0;
}
