// copyright by letonga 2015

#ifdef WIN32
    #define NOMINMAX
    #include <Windows.h>
#endif

#include "gpumandel.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cuda.h>
#include <thrust/complex.h>
#include <curand_kernel.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static void ensureParentDir(const char* filePath) {
    if (!filePath) return;
    std::string path(filePath);
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return;
    const std::string dir = path.substr(0, slash);
    std::string current;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            current = dir.substr(0, i);
            if (!current.empty()) ::mkdir(current.c_str(), 0777);
        }
    }
}

void mandelLog(const char* fmt, ...) {
    const char* path = std::getenv("MANDEL_DEBUG_LOG");
    if (!path || !*path) return;
    ensureParentDir(path);
    FILE* f = std::fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fputc('\n', f);
    std::fclose(f);
}

// Global context structure to replace scattered global variables
struct GpuMandelContext {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    cudaSurfaceObject_t surfObj = 0;
    cudaPitchedPtr fractal = make_cudaPitchedPtr(nullptr, 0, 0, 0);
    unsigned int* maxHit = nullptr;
    curandState* randStates = nullptr;
    unsigned int randStateCount = 0;
    dim3 dimBlock{24, 16};
    dim3 dimGrid{0, 0};
    dim3 dimTex{0, 0};

    // Vulkan interop
    VkImage vkImage = VK_NULL_HANDLE;
    VkDeviceMemory vkMem = VK_NULL_HANDLE;
    VkImageView vkImageView = VK_NULL_HANDLE;
    VkSampler vkSampler = VK_NULL_HANDLE;
    VkDevice vkDevice = VK_NULL_HANDLE;
    VkQueue vkQueue = VK_NULL_HANDLE;
    uint32_t vkQueueFamily = 0;
    cudaExternalMemory_t extMem = 0;
    cudaMipmappedArray_t mipmappedArray = 0;

    // Async render completion signalling.
    cudaEvent_t frameDone = nullptr;
    bool havePrevTiming = false;
};

static GpuMandelContext g_ctx;

// Global surface object for kernel access
__device__ cudaSurfaceObject_t g_surfObj;

template<class T>
struct MandelPoint {
    thrust::complex<T> z;
    unsigned int iterations;
    unsigned int pathIterations;
    unsigned int hits;
};

// Explicit template instantiations
template bool runMandelbrot<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runMandelbrot<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runJulia<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runJulia<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runBuddha<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runBuddha<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runAntiBuddha<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runAntiBuddha<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runLogisticMap<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runLogisticMap<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);

// Helper to get pointer to MandelPoint at (x, y)
template<class T>
__device__ inline MandelPoint<T>* getPoint(cudaPitchedPtr& mandel, unsigned int x, unsigned int y) {
    return reinterpret_cast<MandelPoint<T>*>(
        reinterpret_cast<char*>(mandel.ptr) + x * sizeof(MandelPoint<T>) + y * mandel.pitch
    );
}

template<class T>
__global__ void paintKernel(cudaPitchedPtr mandel, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);
    float i = p->iterations / float(N);
    float4 c = make_float4(.3f * i, i, .7f * i, 1.0f);
    surf2Dwrite(c, g_surfObj, x * sizeof(c), y);
}

template<class T>
__global__ void mandelbrotKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);
    const thrust::complex<T> c(c0.real() + x * d, c0.imag() + y * d);
    thrust::complex<T> z(i == 0 ? z0 : p->z);

    if (i == 0 || i == p->iterations) {
        for (;;) {
            if (i >= N || abs(z) > T(2.0)) {
                p->iterations = i;
                p->z = z;
                break;
            }
            z = z * z + c;
            ++i;
        }
    }
}

template<class T>
__global__ void juliaKernel(cudaPitchedPtr julia, const thrust::complex<T> z0, const thrust::complex<T> c, const T d, unsigned i, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= julia.xsize || y >= julia.ysize) return;
    MandelPoint<T> *p = getPoint<T>(julia, x, y);
    thrust::complex<T> z = (i == 0 ? thrust::complex<T>(z0.real() + x * d, z0.imag() + y * d) : p->z);

    if (i == 0 || i == p->iterations) {
        for (;;) {
            if (i >= N || abs(z) > T(2.0)) {
                p->iterations = i;
                p->z = z;
                break;
            }
            z = z * z + c;
            ++i;
        }
    }
}


// Random sampling kernels for Buddhabrot - provides consistent density regardless of zoom
// Each thread generates random c values and traces their orbits

template<class T>
__global__ void initRandomKernel(curandState* states, unsigned int seed, unsigned int count) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    curand_init(seed, idx, 0, &states[idx]);
}

template<class T>
__global__ void buddhaRandomKernel(cudaPitchedPtr mandel, curandState* states, unsigned int stateCount,
                                   const thrust::complex<T> c0, const T d, const unsigned N,
                                   T minX, T maxX, T minY, T maxY, unsigned int samplesPerThread) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stateCount) return;

    curandState localState = states[idx];

    for (unsigned int s = 0; s < samplesPerThread; ++s) {
        // Generate random c in the view region
        T cr = minX + (maxX - minX) * curand_uniform(&localState);
        T ci = minY + (maxY - minY) * curand_uniform(&localState);
        thrust::complex<T> c(cr, ci);

        // Trace orbit starting from z0 = 0
        thrust::complex<T> z(0, 0);
        unsigned int iter = 0;

        // First pass: determine if point escapes and when
        for (; iter < N; ++iter) {
            if (abs(z) > T(2.0)) break;
            z = z * z + c;
        }

        // Only accumulate if point escapes (Buddhabrot)
        if (iter < N && iter > 0) {
            // Second pass: accumulate orbit
            z = thrust::complex<T>(0, 0);
            for (unsigned int i = 0; i < iter; ++i) {
                // Map z to pixel coordinates
                int px = static_cast<int>((z.real() - c0.real()) / d);
                int py = static_cast<int>((z.imag() - c0.imag()) / d);

                // Check bounds and accumulate hit
                if (px >= 0 && px < (int)mandel.xsize && py >= 0 && py < (int)mandel.ysize) {
                    MandelPoint<T>* pt = getPoint<T>(mandel, px, py);
                    atomicAdd(&(pt->hits), 1);
                }

                z = z * z + c;
            }
        }
    }

    states[idx] = localState;
}

template<class T>
__global__ void antiBuddhaRandomKernel(cudaPitchedPtr mandel, curandState* states, unsigned int stateCount,
                                       const thrust::complex<T> c0, const T d, const unsigned N,
                                       T minX, T maxX, T minY, T maxY, unsigned int samplesPerThread) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stateCount) return;

    curandState localState = states[idx];

    for (unsigned int s = 0; s < samplesPerThread; ++s) {
        // Generate random c in the view region
        T cr = minX + (maxX - minX) * curand_uniform(&localState);
        T ci = minY + (maxY - minY) * curand_uniform(&localState);
        thrust::complex<T> c(cr, ci);

        // Trace orbit starting from z0 = 0
        thrust::complex<T> z(0, 0);
        unsigned int iter = 0;

        // First pass: determine if point escapes
        for (; iter < N; ++iter) {
            if (abs(z) > T(2.0)) break;
            z = z * z + c;
        }

        // Only accumulate if point DOESN'T escape (Anti-Buddhabrot)
        if (iter >= N) {
            // Second pass: accumulate full orbit
            z = thrust::complex<T>(0, 0);
            for (unsigned int i = 0; i < N; ++i) {
                // Map z to pixel coordinates
                int px = static_cast<int>((z.real() - c0.real()) / d);
                int py = static_cast<int>((z.imag() - c0.imag()) / d);

                // Check bounds and accumulate hit
                if (px >= 0 && px < (int)mandel.xsize && py >= 0 && py < (int)mandel.ysize) {
                    MandelPoint<T>* pt = getPoint<T>(mandel, px, py);
                    atomicAdd(&(pt->hits), 1);
                }

                z = z * z + c;
            }
        }
    }

    states[idx] = localState;
}

template<class T>
__global__ void logisticMapCalcKernel(cudaPitchedPtr mandel, thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;
    const thrust::complex<T> c(c0.real() + x * d, T(0.0));
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);
    thrust::complex<T> z(i == 0 ? z0 : p->z);

    if (i == 0) p->pathIterations = 0;
    if (p->iterations < N && i == p->pathIterations) {
        for (;;) {
            if (i >= N) {
                p->pathIterations = i;
                p->z = z;
                break;
            }
            x = static_cast<unsigned int>((c.real() - c0.real()) / d);
            y = static_cast<unsigned int>((z.real() - c0.imag()) / d);
            if (x < mandel.xsize && y < mandel.ysize) {
                MandelPoint<T> *pt = getPoint<T>(mandel, x, y);
                atomicAdd(&(pt->hits), 1);
            }
            z = z * z + c;
            ++i;
        }
    }
}

template<class T>
__global__ void clearHitsKernel(cudaPitchedPtr mandel) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;
    MandelPoint<T> *pt = getPoint<T>(mandel, x, y);
    pt->hits = 0;
    pt->iterations = 0;
    pt->z = thrust::complex<T>(0, 0);
    // Note: pathIterations is not used for tracking in buddha kernels anymore
    pt->pathIterations = 0;
}

template<class T>
__global__ void calculateMaxHitKernel(cudaPitchedPtr mandel, unsigned int *maxHit) {
    extern __shared__ unsigned int sm[];
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int tid = threadIdx.x + blockDim.x * threadIdx.y;

    // Initialize maxHit to 0 (only once)
    if (tid == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        *maxHit = 0;
    }
    __syncthreads();

    // Load hits into shared memory (with bounds check)
    if (x < mandel.xsize && y < mandel.ysize) {
        MandelPoint<T> *pt = getPoint<T>(mandel, x, y);
        sm[tid] = pt->hits;
    } else {
        sm[tid] = 0;
    }
    __syncthreads();

    // Reduce within block (x dimension)
    for (unsigned dx = blockDim.x / 2; dx > 0; dx /= 2) {
        if (threadIdx.x < dx) {
            sm[tid] = umax(sm[tid], sm[tid + dx]);
        }
        __syncthreads();
    }

    // Reduce within block (y dimension)
    for (unsigned dy = blockDim.y / 2; dy > 0; dy /= 2) {
        if (threadIdx.y < dy) {
            sm[tid] = umax(sm[tid], sm[tid + blockDim.x * dy]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMax(maxHit, sm[tid]);
    }
}

template<class T>
__global__ void buddhaPaintKernel(cudaPitchedPtr mandel, unsigned int N, const unsigned int *maxHit) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;

    MandelPoint<T> *pt = getPoint<T>(mandel, x, y);

    // Normalize hits by maxHit for visualization
    float maxHitVal = float(*maxHit);
    float intensity = (maxHitVal > 0.0f) ? (pt->hits / maxHitVal) : 0.0f;

    // Apply gamma correction for better visualization
    intensity = sqrtf(intensity);

    float4 c = make_float4(0.3f * intensity, intensity, 0.7f * intensity, 1.0f);
    surf2Dwrite(c, g_surfObj, x * sizeof(c), y);
}

// Helper to check for kernel launch errors
#define CHECK_KERNEL_LAUNCH() \
    do { \
        cudaError_t err = cudaGetLastError(); \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Kernel Error: " << cudaGetErrorString(err) << std::endl; \
        } \
    } while(0)

// Helper for common interop setup and timing
template<class KernelFunc, class... Args>
bool runWithInterop(unsigned w, unsigned h, float *utime, KernelFunc kernel, Args&&... args) {
    if (!w || !h) return false;

    // Never write outside the registered image: the caller may pass the
    // widget size, which can differ from the (block-rounded) image size.
    if (g_ctx.dimTex.x && w > g_ctx.dimTex.x) w = g_ctx.dimTex.x;
    if (g_ctx.dimTex.y && h > g_ctx.dimTex.y) h = g_ctx.dimTex.y;

    static unsigned loggedW = 0, loggedH = 0;
    if (w != loggedW || h != loggedH) {
        mandelLog("render: %ux%u image=%ux%u", w, h, g_ctx.dimTex.x, g_ctx.dimTex.y);
        loggedW = w;
        loggedH = h;
    }

    // The surface object wraps the CUDA array that backs the VkImage created
    // in registerVulkanImage(); there is no separate graphics API context to
    // map/unmap.
    if (!g_ctx.surfObj) {
        std::cerr << "CUDA ERROR: surface object not registered" << std::endl;
        return false;
    }

    // If the previous frame is still being rendered on the GPU, do not queue
    // another one (and do not block the caller).
    if (g_ctx.frameDone) {
        cudaError_t st = cudaEventQuery(g_ctx.frameDone);
        if (st == cudaErrorNotReady) {
            cudaGetLastError(); // not an error condition
            return false;
        }
        if (g_ctx.havePrevTiming && utime && g_ctx.begin && g_ctx.end) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_ctx.begin, g_ctx.end) == cudaSuccess)
                *utime = ms;
        }
        g_ctx.havePrevTiming = false;
    }

    if (utime && g_ctx.begin) {
        cudaEventRecord(g_ctx.begin);
    }

    // Set global surface object for kernels using cudaMemcpyToSymbol
    cudaMemcpyToSymbol(g_surfObj, &g_ctx.surfObj, sizeof(cudaSurfaceObject_t));

    // Execute the specific kernel logic
    kernel(w, h, std::forward<Args>(args)...);

    if (utime && g_ctx.begin && g_ctx.end) {
        cudaEventRecord(g_ctx.end);
        g_ctx.havePrevTiming = true;
    }
    if (g_ctx.frameDone) {
        cudaEventRecord(g_ctx.frameDone);
    }

    return true;
}

template<class T>
bool runMandelbrot(unsigned w, unsigned h, const std::complex<T>& Z0, const std::complex<T>& C0, T zoom, unsigned n, unsigned N, float *utime) {
    auto kernel = [&](unsigned w, unsigned h, auto...) {
        const unsigned D = std::max(w, h);
        const dim3 dimGrid((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x, (h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y);
        const thrust::complex<T> z0(Z0.real(), Z0.imag());
        const thrust::complex<T> c0(C0.real() - T(.5) * w * zoom / D, C0.imag() - T(.5) * h * zoom / D);
        const T d = zoom / D;

        mandelbrotKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, z0, c0, d, n, N);
        CHECK_KERNEL_LAUNCH();
        paintKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, N);
        CHECK_KERNEL_LAUNCH();
    };

    return runWithInterop(w, h, utime, kernel);
}

template<class T>
bool runJulia(unsigned w, unsigned h, const std::complex<T>& Z0, const std::complex<T>& C0, T zoom, unsigned n, unsigned N, float *utime) {
    auto kernel = [&](unsigned w, unsigned h, auto...) {
        const unsigned D = std::max(w, h);
        const dim3 dimGrid((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x, (h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y);
        const thrust::complex<T> c0(C0.real(), C0.imag());
        const thrust::complex<T> z0(Z0.real() - T(.5) * w * zoom / D, Z0.imag() - T(.5) * h * zoom / D);
        const T d = zoom / D;

        juliaKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, z0, c0, d, n, N);
        CHECK_KERNEL_LAUNCH();
        paintKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, N);
        CHECK_KERNEL_LAUNCH();
    };

    return runWithInterop(w, h, utime, kernel);
}

template<class T>
bool runBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
    auto kernel = [&](unsigned w, unsigned h, auto...) {
        const unsigned D = std::max(w, h);
        if (D == 0) return;

        const dim3 dimGrid((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x, (h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y);
        g_ctx.dimGrid = dimGrid;
        const thrust::complex<T> _z0(z0.real(), z0.imag());
        const thrust::complex<T> _c0(c0.real() - T(.5) * w * zoom / D, c0.imag() - T(.5) * h * zoom / D);
        const T d = zoom / D;
        size_t sharedMemSize = g_ctx.dimBlock.x * g_ctx.dimBlock.y * sizeof(unsigned int);

        // On first iteration, clear hits and initialize random states
        if (n == 0) {
            clearHitsKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal);
            CHECK_KERNEL_LAUNCH();

            // Initialize random states if needed
            unsigned int numThreads = dimGrid.x * dimGrid.y * g_ctx.dimBlock.x * g_ctx.dimBlock.y;
            if (g_ctx.randStateCount < numThreads) {
                if (g_ctx.randStates) cudaFree(g_ctx.randStates);
                cudaMalloc(&g_ctx.randStates, numThreads * sizeof(curandState));
                g_ctx.randStateCount = numThreads;
                initRandomKernel<T><<<dim3((numThreads + 255) / 256), 256>>>(g_ctx.randStates, 12345, numThreads);
                CHECK_KERNEL_LAUNCH();
            }
        }

        // Hybrid sampling: view region expanded by 2x to catch orbits passing through
        // This ensures we sample c values whose orbits go through the visible area
        T viewMinX = _c0.real();
        T viewMaxX = _c0.real() + w * d;
        T viewMinY = _c0.imag();
        T viewMaxY = _c0.imag() + h * d;
        T cx = (viewMinX + viewMaxX) / T(2);
        T cy = (viewMinY + viewMaxY) / T(2);
        T rx = (viewMaxX - viewMinX);
        T ry = (viewMaxY - viewMinY);
        // Expand by 3x to catch orbits that pass through view
        T minX = cx - rx * T(1.5);
        T maxX = cx + rx * T(1.5);
        T minY = cy - ry * T(1.5);
        T maxY = cy + ry * T(1.5);

        // High sample count for density
        unsigned int samplesPerThread = 2048;

        unsigned int numThreads = g_ctx.dimGrid.x * g_ctx.dimGrid.y * g_ctx.dimBlock.x * g_ctx.dimBlock.y;

        buddhaRandomKernel<T><<<dim3((numThreads + 255) / 256), 256>>>(
            g_ctx.fractal, g_ctx.randStates, g_ctx.randStateCount,
            _c0, d, N, minX, maxX, minY, maxY, samplesPerThread);
        CHECK_KERNEL_LAUNCH();

        // Find max hit count for normalization
        calculateMaxHitKernel<T><<<dimGrid, g_ctx.dimBlock, sharedMemSize>>>(g_ctx.fractal, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();

        // Paint the result
        buddhaPaintKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, N, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();
    };

    return runWithInterop(w, h, utime, kernel);
}

template<class T>
bool runAntiBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
    auto kernel = [&](unsigned w, unsigned h, auto...) {
        const unsigned D = std::max(w, h);
        if (D == 0) return;

        const dim3 dimGrid((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x, (h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y);
        const thrust::complex<T> _z0(z0.real(), z0.imag());
        const thrust::complex<T> _c0(c0.real() - T(.5) * w * zoom / D, c0.imag() - T(.5) * h * zoom / D);
        const T d = zoom / D;
        size_t sharedMemSize = g_ctx.dimBlock.x * g_ctx.dimBlock.y * sizeof(unsigned int);

        // On first iteration, clear hits and initialize random states
        if (n == 0) {
            clearHitsKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal);
            CHECK_KERNEL_LAUNCH();

            // Initialize random states if needed
            unsigned int numThreads = dimGrid.x * dimGrid.y * g_ctx.dimBlock.x * g_ctx.dimBlock.y;
            if (g_ctx.randStateCount < numThreads) {
                if (g_ctx.randStates) cudaFree(g_ctx.randStates);
                cudaMalloc(&g_ctx.randStates, numThreads * sizeof(curandState));
                g_ctx.randStateCount = numThreads;
                initRandomKernel<T><<<dim3((numThreads + 255) / 256), 256>>>(g_ctx.randStates, 12345, numThreads);
                CHECK_KERNEL_LAUNCH();
            }
        }

        // For Anti-Buddha: sample from view region expanded by 2x
        // Need dense sampling since Mandelbrot set has measure zero
        T viewMinX = _c0.real();
        T viewMaxX = _c0.real() + w * d;
        T viewMinY = _c0.imag();
        T viewMaxY = _c0.imag() + h * d;
        T cx = (viewMinX + viewMaxX) / T(2);
        T cy = (viewMinY + viewMaxY) / T(2);
        T rx = (viewMaxX - viewMinX);
        T ry = (viewMaxY - viewMinY);
        T minX = cx - rx * T(1.5);
        T maxX = cx + rx * T(1.5);
        T minY = cy - ry * T(1.5);
        T maxY = cy + ry * T(1.5);

        // Much higher sample count for Anti-Buddha (rare to hit non-escaping points)
        unsigned int samplesPerThread = 4096;

        unsigned int numThreads = dimGrid.x * dimGrid.y * g_ctx.dimBlock.x * g_ctx.dimBlock.y;

        antiBuddhaRandomKernel<T><<<dim3((numThreads + 255) / 256), 256>>>(
            g_ctx.fractal, g_ctx.randStates, g_ctx.randStateCount,
            _c0, d, N, minX, maxX, minY, maxY, samplesPerThread);
        CHECK_KERNEL_LAUNCH();

        // Find max hit count for normalization
        calculateMaxHitKernel<T><<<dimGrid, g_ctx.dimBlock, sharedMemSize>>>(g_ctx.fractal, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();

        // Paint the result
        buddhaPaintKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, N, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();
    };

    return runWithInterop(w, h, utime, kernel);
}

template<class T>
bool runLogisticMap(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
    auto kernel = [&](unsigned w, unsigned h, auto...) {
        const unsigned D = std::max(w, h);
        const dim3 dimGrid((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x, (h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y);
        const thrust::complex<T> _z0(z0.real(), z0.imag());
        const thrust::complex<T> _c0(c0.real() - T(.5) * w * zoom / D, c0.imag() - T(.5) * h * zoom / D);
        const T d = zoom / D;
        size_t sharedMemSize = g_ctx.dimBlock.x * g_ctx.dimBlock.y * sizeof(unsigned int);

        if (n == 0) {
            clearHitsKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal);
            CHECK_KERNEL_LAUNCH();
        }
        mandelbrotKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, _z0, _c0, d, n, N);
        CHECK_KERNEL_LAUNCH();
        logisticMapCalcKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, _z0, _c0, d, 0, N);
        CHECK_KERNEL_LAUNCH();
        calculateMaxHitKernel<T><<<dimGrid, g_ctx.dimBlock, sharedMemSize>>>(g_ctx.fractal, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();
        buddhaPaintKernel<T><<<dimGrid, g_ctx.dimBlock>>>(g_ctx.fractal, N, g_ctx.maxHit);
        CHECK_KERNEL_LAUNCH();
    };

    return runWithInterop(w, h, utime, kernel);
}

#ifdef WIN32
    typedef void (__cdecl *KernelFunc)();
#else
    typedef const void *KernelFunc;
#endif

void listDevices() {
    int device = 0;
    cudaDeviceProp prop;
    cudaGetDevice(&device);
    cudaGetDeviceProperties(&prop, device);

    std::vector<std::pair<KernelFunc, const char*>> kernels = {
        {(KernelFunc)mandelbrotKernel<double>, "mandelbrotKernel<double>"},
        {(KernelFunc)mandelbrotKernel<float>, "mandelbrotKernel<float>"},
        {(KernelFunc)juliaKernel<double>, "juliaKernel<double>"},
        {(KernelFunc)juliaKernel<float>, "juliaKernel<float>"},
        {(KernelFunc)buddhaRandomKernel<double>, "buddhaRandomKernel<double>"},
        {(KernelFunc)buddhaRandomKernel<float>, "buddhaRandomKernel<float>"},
        {(KernelFunc)antiBuddhaRandomKernel<double>, "antiBuddhaRandomKernel<double>"},
        {(KernelFunc)antiBuddhaRandomKernel<float>, "antiBuddhaRandomKernel<float>"},
        {(KernelFunc)logisticMapCalcKernel<double>, "logisticMapCalcKernel<double>"},
        {(KernelFunc)logisticMapCalcKernel<float>, "logisticMapCalcKernel<float>"},
        {(KernelFunc)clearHitsKernel<double>, "clearHitsKernel<double>"},
        {(KernelFunc)clearHitsKernel<float>, "clearHitsKernel<float>"},
        {(KernelFunc)calculateMaxHitKernel<double>, "calculateMaxHitKernel<double>"},
        {(KernelFunc)calculateMaxHitKernel<float>, "calculateMaxHitKernel<float>"},
        {(KernelFunc)buddhaPaintKernel<double>, "buddhaPaintKernel<double>"},
        {(KernelFunc)buddhaPaintKernel<float>, "buddhaPaintKernel<float>"},
        {(KernelFunc)initRandomKernel<double>, "initRandomKernel<double>"},
        {(KernelFunc)initRandomKernel<float>, "initRandomKernel<float>"},
        {(KernelFunc)paintKernel<double>, "paintKernel<double>"},
        {(KernelFunc)paintKernel<float>, "paintKernel<float>"}
    };

    int blockSize = g_ctx.dimBlock.x * g_ctx.dimBlock.y;
    int maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;

    for (const auto& k : kernels) {
        int numBlocks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, k.first, blockSize, 0);
        int activeWarps = numBlocks * blockSize / prop.warpSize;
        float occupancy = static_cast<float>(activeWarps) / maxWarps;
        std::cout << "Occupancy of " << k.second << " : " << occupancy * 100 << "%" << std::endl;
    }
}

bool registerVulkanImage(void* device, void* physicalDevice, void* queue, uint32_t queueFamily, unsigned& w, unsigned& h) {
    VkDevice vkDevice = static_cast<VkDevice>(device);
    VkPhysicalDevice vkPhysDev = static_cast<VkPhysicalDevice>(physicalDevice);
    VkQueue vkQueue = static_cast<VkQueue>(queue);

    g_ctx.vkDevice = vkDevice;
    g_ctx.vkQueue = vkQueue;
    g_ctx.vkQueueFamily = queueFamily;

    g_ctx.dimTex.x = w;
    g_ctx.dimTex.y = h;
    mandelLog("interop: register start device=%p physDev=%p queue=%p qf=%u size=%ux%u",
              device, physicalDevice, queue, queueFamily, w, h);

    // Create VkImage with external memory support
    VkImageCreateInfo imgInfo = {};
    imgInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgInfo.imageType = VK_IMAGE_TYPE_2D;
    imgInfo.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    imgInfo.extent = {w, h, 1};
    imgInfo.mipLevels = 1;
    imgInfo.arrayLayers = 1;
    imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    imgInfo.flags = 0;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkExternalMemoryImageCreateInfo extImgInfo = {};
    extImgInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    extImgInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    imgInfo.pNext = &extImgInfo;

    VkResult res = vkCreateImage(vkDevice, &imgInfo, nullptr, &g_ctx.vkImage);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkCreateImage): " << res << std::endl;
        mandelLog("interop: vkCreateImage FAILED res=%d", (int)res);
        return false;
    }
    mandelLog("interop: vkCreateImage OK image=%p", (void*)g_ctx.vkImage);

    // Get memory requirements
    VkMemoryRequirements memReq;
    vkGetImageMemoryRequirements(vkDevice, g_ctx.vkImage, &memReq);

    // Find memory type with DEVICE_LOCAL and exportable
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(vkPhysDev, &memProps);

    uint32_t memTypeIdx = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((memReq.memoryTypeBits & (1 << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            memTypeIdx = i;
            break;
        }
    }
    if (memTypeIdx == UINT32_MAX) {
        std::cerr << "Vulkan ERROR: No suitable memory type found" << std::endl;
        return false;
    }

    // Allocate memory with export handle. A dedicated allocation is the
    // safest route for exported image memory.
    VkMemoryDedicatedAllocateInfo dedicatedInfo = {};
    dedicatedInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicatedInfo.image = g_ctx.vkImage;

    VkExportMemoryAllocateInfo exportInfo = {};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    dedicatedInfo.pNext = &exportInfo;

    VkMemoryAllocateInfo allocInfo = {};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = memTypeIdx;
    allocInfo.pNext = &dedicatedInfo;

    mandelLog("interop: memReq.size=%llu memTypeIdx=%u", (unsigned long long)memReq.size, memTypeIdx);
    res = vkAllocateMemory(vkDevice, &allocInfo, nullptr, &g_ctx.vkMem);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkAllocateMemory): " << res << std::endl;
        mandelLog("interop: vkAllocateMemory FAILED res=%d", (int)res);
        return false;
    }
    mandelLog("interop: vkAllocateMemory OK");

    res = vkBindImageMemory(vkDevice, g_ctx.vkImage, g_ctx.vkMem, 0);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkBindImageMemory): " << res << std::endl;
        return false;
    }

    // Export FD
    VkMemoryGetFdInfoKHR fdInfo = {};
    fdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    fdInfo.memory = g_ctx.vkMem;
    fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vkDevice, "vkGetMemoryFdKHR");
    if (!vkGetMemoryFdKHR) {
        std::cerr << "Vulkan ERROR: vkGetMemoryFdKHR not available" << std::endl;
        return false;
    }

    int fd = -1;
    res = vkGetMemoryFdKHR(vkDevice, &fdInfo, &fd);
    if (res != VK_SUCCESS || fd < 0) {
        std::cerr << "Vulkan ERROR (vkGetMemoryFdKHR): " << res << " fd=" << fd << std::endl;
        mandelLog("interop: vkGetMemoryFdKHR FAILED res=%d fd=%d", (int)res, fd);
        return false;
    }
    mandelLog("interop: vkGetMemoryFdKHR OK fd=%d", fd);

    // Import into CUDA
    cudaExternalMemoryHandleDesc extMemDesc = {};
    extMemDesc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    extMemDesc.handle.fd = fd;
    extMemDesc.size = memReq.size;

    cudaError_t err = cudaImportExternalMemory(&g_ctx.extMem, &extMemDesc);
    if (err != cudaSuccess) {
        std::cerr << "CUDA ERROR (cudaImportExternalMemory): " << cudaGetErrorString(err) << std::endl;
        mandelLog("interop: cudaImportExternalMemory FAILED: %s", cudaGetErrorString(err));
        close(fd);
        return false;
    }
    mandelLog("interop: imported external memory size=%llu fd=%d", (unsigned long long)extMemDesc.size, fd);
    close(fd);

    // Get mapped mipmapped array - use the correct API for CUDA 12+
    cudaExternalMemoryMipmappedArrayDesc mipDesc = {};
    mipDesc.offset = 0;
    mipDesc.formatDesc = cudaCreateChannelDesc<float4>();
    mipDesc.extent = make_cudaExtent(w, h, 0);
    mipDesc.flags = cudaArraySurfaceLoadStore;
    mipDesc.numLevels = 1;

    mandelLog("interop: mapping mipmapped array extent=%ux%u levels=%u size=%llu",
              w, h, mipDesc.numLevels, (unsigned long long)extMemDesc.size);
    err = cudaExternalMemoryGetMappedMipmappedArray(&g_ctx.mipmappedArray, g_ctx.extMem, &mipDesc);
    if (err != cudaSuccess) {
        std::cerr << "CUDA ERROR (cudaExternalMemoryGetMappedMipmappedArray): " << cudaGetErrorString(err) << std::endl;
        mandelLog("interop: mapped mipmapped array FAILED: %s", cudaGetErrorString(err));
        return false;
    }
    mandelLog("interop: mapped mipmapped array OK");

    // Get level 0 array using driver API
    CUarray levelArray = nullptr;
    CUresult cuRes = cuMipmappedArrayGetLevel(&levelArray, (CUmipmappedArray)g_ctx.mipmappedArray, 0);
    if (cuRes != CUDA_SUCCESS) {
        const char* errStr;
        cuGetErrorString(cuRes, &errStr);
        std::cerr << "CUDA DRIVER ERROR (cuMipmappedArrayGetLevel): " << errStr << std::endl;
        return false;
    }

    // Create surface object
    if (g_ctx.surfObj) {
        cudaDestroySurfaceObject(g_ctx.surfObj);
        g_ctx.surfObj = 0;
    }
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = (cudaArray_t)levelArray;
    err = cudaCreateSurfaceObject(&g_ctx.surfObj, &resDesc);
    if (err != cudaSuccess) {
        std::cerr << "CUDA ERROR (cudaCreateSurfaceObject): " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    cudaMemcpyToSymbol(g_surfObj, &g_ctx.surfObj, sizeof(cudaSurfaceObject_t));

    // Create events
    err = cudaEventCreate(&g_ctx.begin);
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaEventCreate begin): " << cudaGetErrorString(err) << std::endl; return false; }
    err = cudaEventCreate(&g_ctx.end);
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaEventCreate end): " << cudaGetErrorString(err) << std::endl; return false; }
    err = cudaEventCreateWithFlags(&g_ctx.frameDone, cudaEventDisableTiming);
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaEventCreate frameDone): " << cudaGetErrorString(err) << std::endl; return false; }
    g_ctx.havePrevTiming = false;

    // Allocate maxHit buffer
    err = cudaMalloc(&g_ctx.maxHit, sizeof(unsigned));
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaMalloc maxHit): " << cudaGetErrorString(err) << std::endl; return false; }

    // Allocate fractal buffer
    g_ctx.fractal.xsize = w;
    g_ctx.fractal.ysize = h;
    err = cudaMallocPitch(&g_ctx.fractal.ptr, &g_ctx.fractal.pitch, g_ctx.fractal.xsize * sizeof(MandelPoint<double>), g_ctx.fractal.ysize);
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaMallocPitch fractal): " << cudaGetErrorString(err) << std::endl; return false; }
    // Fresh image => fresh accumulation state.
    err = cudaMemset(g_ctx.fractal.ptr, 0, g_ctx.fractal.pitch * g_ctx.fractal.ysize);
    if (err != cudaSuccess) { std::cerr << "CUDA ERROR (cudaMemset fractal): " << cudaGetErrorString(err) << std::endl; return false; }

    // Create VkImageView
    VkImageViewCreateInfo viewInfo = {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = g_ctx.vkImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    res = vkCreateImageView(vkDevice, &viewInfo, nullptr, &g_ctx.vkImageView);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkCreateImageView): " << res << std::endl;
        mandelLog("interop: vkCreateImageView FAILED res=%d", (int)res);
        return false;
    }
    mandelLog("interop: vkCreateImageView OK view=%p", (void*)g_ctx.vkImageView);

    // Create VkSampler
    VkSamplerCreateInfo samplerInfo = {};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 1.0f;
    samplerInfo.mipLodBias = 0.0f;

    res = vkCreateSampler(vkDevice, &samplerInfo, nullptr, &g_ctx.vkSampler);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkCreateSampler): " << res << std::endl;
        mandelLog("interop: vkCreateSampler FAILED res=%d", (int)res);
        return false;
    }
    mandelLog("interop: vkCreateSampler OK sampler=%p", (void*)g_ctx.vkSampler);

    return true;
}

void unregisterVulkanImage() {
    VkDevice vkDevice = g_ctx.vkDevice;
    mandelLog("interop: unregister device=%p image=%p mem=%p", (void*)vkDevice, (void*)g_ctx.vkImage, (void*)g_ctx.vkMem);

    if (g_ctx.surfObj) {
        cudaDestroySurfaceObject(g_ctx.surfObj);
        g_ctx.surfObj = 0;
    }
    if (g_ctx.mipmappedArray) {
        cudaFreeMipmappedArray(g_ctx.mipmappedArray);
        g_ctx.mipmappedArray = 0;
    }
    if (g_ctx.extMem) {
        cudaDestroyExternalMemory(g_ctx.extMem);
        g_ctx.extMem = 0;
    }
    if (g_ctx.begin) {
        cudaEventDestroy(g_ctx.begin);
        g_ctx.begin = nullptr;
    }
    if (g_ctx.end) {
        cudaEventDestroy(g_ctx.end);
        g_ctx.end = nullptr;
    }
    if (g_ctx.frameDone) {
        cudaEventDestroy(g_ctx.frameDone);
        g_ctx.frameDone = nullptr;
    }
    g_ctx.havePrevTiming = false;
    if (g_ctx.maxHit) {
        cudaFree(g_ctx.maxHit);
        g_ctx.maxHit = nullptr;
    }
    if (g_ctx.fractal.ptr) {
        cudaFree(g_ctx.fractal.ptr);
        g_ctx.fractal = make_cudaPitchedPtr(nullptr, 0, 0, 0);
    }
    if (g_ctx.vkSampler) {
        vkDestroySampler(vkDevice, g_ctx.vkSampler, nullptr);
        g_ctx.vkSampler = VK_NULL_HANDLE;
    }
    if (g_ctx.vkImageView) {
        vkDestroyImageView(vkDevice, g_ctx.vkImageView, nullptr);
        g_ctx.vkImageView = VK_NULL_HANDLE;
    }
    if (g_ctx.vkImage) {
        vkDestroyImage(vkDevice, g_ctx.vkImage, nullptr);
        g_ctx.vkImage = VK_NULL_HANDLE;
    }
    if (g_ctx.vkMem) {
        vkFreeMemory(vkDevice, g_ctx.vkMem, nullptr);
        g_ctx.vkMem = VK_NULL_HANDLE;
    }
}

void* getVulkanImage() {
    return static_cast<void*>(g_ctx.vkImage);
}

bool getVulkanImageSize(unsigned& w, unsigned& h) {
    if (!g_ctx.vkImage || !g_ctx.dimTex.x || !g_ctx.dimTex.y) return false;
    w = g_ctx.dimTex.x;
    h = g_ctx.dimTex.y;
    return true;
}

bool vulkanRenderBusy() {
    if (!g_ctx.frameDone) return false;
    cudaError_t st = cudaEventQuery(g_ctx.frameDone);
    if (st == cudaErrorNotReady) {
        cudaGetLastError();
        return true;
    }
    return false;
}

void* getVulkanImageView() {
    return static_cast<void*>(g_ctx.vkImageView);
}

void* getVulkanSampler() {
    return static_cast<void*>(g_ctx.vkSampler);
}

bool dumpVulkanImageToPpm(const char* path) {
    if (!path || !*path || !g_ctx.mipmappedArray || !g_ctx.dimTex.x || !g_ctx.dimTex.y) return false;
    ensureParentDir(path);

    CUarray level = nullptr;
    CUresult cuRes = cuMipmappedArrayGetLevel(&level, (CUmipmappedArray)g_ctx.mipmappedArray, 0);
    if (cuRes != CUDA_SUCCESS) {
        mandelLog("dump: cuMipmappedArrayGetLevel failed %d", (int)cuRes);
        return false;
    }

    const unsigned w = g_ctx.dimTex.x;
    const unsigned h = g_ctx.dimTex.y;
    std::vector<float4> pixels(static_cast<size_t>(w) * h);
    cudaError_t err = cudaMemcpy2DFromArray(
        pixels.data(), w * sizeof(float4), reinterpret_cast<cudaArray_t>(level),
        0, 0, w * sizeof(float4), h, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        mandelLog("dump: cudaMemcpy2DFromArray failed: %s", cudaGetErrorString(err));
        return false;
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        mandelLog("dump: cannot open %s", path);
        return false;
    }
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::vector<unsigned char> row(static_cast<size_t>(w) * 3);
    auto to8 = [](float v) {
        if (v != v) return 0;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        return static_cast<int>(v * 255.0f + 0.5f);
    };
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            const float4 c = pixels[static_cast<size_t>(y) * w + x];
            row[x * 3 + 0] = static_cast<unsigned char>(to8(c.x));
            row[x * 3 + 1] = static_cast<unsigned char>(to8(c.y));
            row[x * 3 + 2] = static_cast<unsigned char>(to8(c.z));
        }
        std::fwrite(row.data(), 1, row.size(), f);
    }
    std::fclose(f);
    mandelLog("dump: wrote %s (%ux%u)", path, w, h);
    return true;
}