// copyright by letonga 2015

#ifdef WIN32
    #define NOMINMAX
    #include <Windows.h>
    #ifndef GL_RGBA32F
        #define GL_RGBA32F 0x8814
    #endif
#endif

#include "gpumandel.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <thrust/complex.h>
#include <curand_kernel.h>

// Global context structure to replace scattered global variables
struct GpuMandelContext {
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    cudaGraphicsResource_t tex = nullptr;
    cudaSurfaceObject_t surfObj = 0;
    cudaPitchedPtr fractal = make_cudaPitchedPtr(nullptr, 0, 0, 0);
    unsigned int* maxHit = nullptr;
    curandState* randStates = nullptr;
    unsigned int randStateCount = 0;
    dim3 dimBlock{24, 16};
    dim3 dimGrid{0, 0};
    dim3 dimTex{0, 0};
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
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);
    float i = p->iterations / float(N);
    float4 c = make_float4(.3f * i, i, .7f * i, 1.0f);
    surf2Dwrite(c, g_surfObj, x * sizeof(c), y);
}

template<class T>
__global__ void mandelbrotKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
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

template<class T>
__global__ void buddhaCalcKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned begIter, unsigned endIter, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;

    const thrust::complex<T> c(c0.real() + x * d, c0.imag() + y * d);
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);

    // Only process points that escape within [begIter, endIter)
    if (p->iterations < begIter || p->iterations >= endIter) return;

    // Trace the FULL orbit path from z0
    // Each point gets accumulated exactly once when its escape iteration is processed
    thrust::complex<T> z = z0;
    for (unsigned i = 0; i < p->iterations; ++i) {
        // Map z to pixel coordinates
        int px = static_cast<int>((z.real() - c0.real()) / d);
        int py = static_cast<int>((z.imag() - c0.imag()) / d);

        // Check bounds and accumulate hit
        if (px >= 0 && px < (int)mandel.xsize && py >= 0 && py < (int)mandel.ysize) {
            MandelPoint<T> *pt = getPoint<T>(mandel, px, py);
            atomicAdd(&(pt->hits), 1);
        }

        // Next iteration
        z = z * z + c;
    }
}

template<class T>
__global__ void antiBuddhaCalcKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned begIter, unsigned endIter, const unsigned N) {
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mandel.xsize || y >= mandel.ysize) return;

    const thrust::complex<T> c(c0.real() + x * d, c0.imag() + y * d);
    MandelPoint<T> *p = getPoint<T>(mandel, x, y);

    // Only process points that DON'T escape (iterations == N)
    // Process them when we've reached the end of mandelbrot computation
    if (p->iterations != N) return;
    if (endIter < N) return; // Only process after all mandelbrot iterations done

    // Trace the FULL orbit path from z0 up to N iterations
    thrust::complex<T> z = z0;
    for (unsigned i = 0; i < N; ++i) {
        // Map z to pixel coordinates
        int px = static_cast<int>((z.real() - c0.real()) / d);
        int py = static_cast<int>((z.imag() - c0.imag()) / d);

        // Check bounds and accumulate hit
        if (px >= 0 && px < (int)mandel.xsize && py >= 0 && py < (int)mandel.ysize) {
            MandelPoint<T> *pt = getPoint<T>(mandel, px, py);
            atomicAdd(&(pt->hits), 1);
        }

        // Next iteration
        z = z * z + c;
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

    if (utime && g_ctx.begin) {
        cudaEventRecord(g_ctx.begin);
    }

    cudaError_t e = cudaGraphicsMapResources(1, &g_ctx.tex, 0);
    if (e != cudaSuccess) {
        std::cerr << "CUDA ERROR (MapResources): " << cudaGetErrorString(e) << std::endl;
        return false;
    }

    cudaArray_t arr = nullptr;
    e = cudaGraphicsSubResourceGetMappedArray(&arr, g_ctx.tex, 0, 0);
    if (e != cudaSuccess) {
        std::cerr << "CUDA ERROR (GetMappedArray): " << cudaGetErrorString(e) << std::endl;
        cudaGraphicsUnmapResources(1, &g_ctx.tex, 0);
        return false;
    }

    // Create surface object from CUDA array
    if (g_ctx.surfObj) {
        cudaDestroySurfaceObject(g_ctx.surfObj);
        g_ctx.surfObj = 0;
    }
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;
    e = cudaCreateSurfaceObject(&g_ctx.surfObj, &resDesc);
    if (e != cudaSuccess) {
        std::cerr << "CUDA ERROR (CreateSurfaceObject): " << cudaGetErrorString(e) << std::endl;
        cudaGraphicsUnmapResources(1, &g_ctx.tex, 0);
        return false;
    }
    // Set global surface object for kernels using cudaMemcpyToSymbol
    cudaMemcpyToSymbol(g_surfObj, &g_ctx.surfObj, sizeof(cudaSurfaceObject_t));

    // Execute the specific kernel logic
    kernel(w, h, std::forward<Args>(args)...);

    e = cudaGraphicsUnmapResources(1, &g_ctx.tex, 0);
    if (e != cudaSuccess) {
        std::cerr << "CUDA ERROR (UnmapResources): " << cudaGetErrorString(e) << std::endl;
    }

    if (utime && g_ctx.begin && g_ctx.end) {
        cudaEventRecord(g_ctx.end);
        cudaEventSynchronize(g_ctx.end);
        cudaEventElapsedTime(utime, g_ctx.begin, g_ctx.end);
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

        // Use random sampling instead of pixel-based sampling
        // Calculate view bounds for random sampling
        T minX = _c0.real();
        T maxX = _c0.real() + w * d;
        T minY = _c0.imag();
        T maxY = _c0.imag() + h * d;

        // Number of random samples per frame - constant regardless of zoom
        // This ensures consistent sampling density at all zoom levels
        unsigned int samplesPerThread = 64; // Fixed number of samples per thread per frame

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

        // Use random sampling instead of pixel-based sampling
        // Calculate view bounds for random sampling
        T minX = _c0.real();
        T maxX = _c0.real() + w * d;
        T minY = _c0.imag();
        T maxY = _c0.imag() + h * d;

        // Number of random samples per frame - constant regardless of zoom
        unsigned int samplesPerThread = 64;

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
        {(KernelFunc)buddhaCalcKernel<double>, "buddhaCalcKernel<double>"},
        {(KernelFunc)buddhaCalcKernel<float>, "buddhaCalcKernel<float>"},
        {(KernelFunc)antiBuddhaCalcKernel<double>, "antiBuddhaCalcKernel<double>"},
        {(KernelFunc)antiBuddhaCalcKernel<float>, "antiBuddhaCalcKernel<float>"},
        {(KernelFunc)logisticMapCalcKernel<double>, "logisticMapCalcKernel<double>"},
        {(KernelFunc)logisticMapCalcKernel<float>, "logisticMapCalcKernel<float>"},
        {(KernelFunc)clearHitsKernel<double>, "clearHitsKernel<double>"},
        {(KernelFunc)clearHitsKernel<float>, "clearHitsKernel<float>"},
        {(KernelFunc)calculateMaxHitKernel<double>, "calculateMaxHitKernel<double>"},
        {(KernelFunc)calculateMaxHitKernel<float>, "calculateMaxHitKernel<float>"},
        {(KernelFunc)buddhaPaintKernel<double>, "buddhaPaintKernel<double>"},
        {(KernelFunc)buddhaPaintKernel<float>, "buddhaPaintKernel<float>"}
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

unsigned registerTexture(unsigned& w, unsigned& h) {
    GLuint t = 0;
    w = ((w + g_ctx.dimBlock.x - 1) / g_ctx.dimBlock.x) * g_ctx.dimBlock.x;
    h = ((h + g_ctx.dimBlock.y - 1) / g_ctx.dimBlock.y) * g_ctx.dimBlock.y;
    g_ctx.dimTex.x = w;
    g_ctx.dimTex.y = h;

    glEnable(GL_TEXTURE_2D);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    cudaError_t e = cudaGraphicsGLRegisterImage(&g_ctx.tex, t, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore);
    if (e == cudaSuccess) e = cudaEventCreate(&g_ctx.begin);
    if (e == cudaSuccess) e = cudaEventCreate(&g_ctx.end);
    if (e == cudaSuccess) e = cudaMalloc(&g_ctx.maxHit, sizeof(unsigned));
    if (e == cudaSuccess) {
        g_ctx.fractal.xsize = w;
        g_ctx.fractal.ysize = h;
        e = cudaMallocPitch(&g_ctx.fractal.ptr, &g_ctx.fractal.pitch, g_ctx.fractal.xsize * sizeof(MandelPoint<double>), g_ctx.fractal.ysize);
    }

    if (e != cudaSuccess) {
        std::cerr << "CUDA ERROR (registerTexture): " << cudaGetErrorString(e) << std::endl;
        unregisterTexture(t);
        return 0;
    }

    return static_cast<unsigned>(t);
}

void unregisterTexture(unsigned t) {
    if (g_ctx.surfObj) {
        cudaDestroySurfaceObject(g_ctx.surfObj);
        g_ctx.surfObj = 0;
    }
    if (g_ctx.tex) {
        cudaGraphicsUnregisterResource(g_ctx.tex);
        g_ctx.tex = nullptr;
    }
    if (g_ctx.begin) {
        cudaEventDestroy(g_ctx.begin);
        g_ctx.begin = nullptr;
    }
    if (g_ctx.end) {
        cudaEventDestroy(g_ctx.end);
        g_ctx.end = nullptr;
    }
    if (g_ctx.maxHit) {
        cudaFree(g_ctx.maxHit);
        g_ctx.maxHit = nullptr;
    }
    if (g_ctx.fractal.ptr) {
        cudaFree(g_ctx.fractal.ptr);
        g_ctx.fractal = make_cudaPitchedPtr(nullptr, 0, 0, 0);
    }
    if (t) {
        GLuint _t = t;
        glDeleteTextures(1, &_t);
    }
}
