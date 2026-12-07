#pragma once
#ifndef COMPUTE_BACKEND_H
#define COMPUTE_BACKEND_H

// copyright by letonga 2015

#include <complex>
#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>

enum class ComputeApi { Cuda, Vulkan, Cpu };

enum class ComputeSet {
    Mandelbrot,
    Julia,
    Buddhabrot,
    AntiBuddhabrot,
    LogisticMap
};

// A presented image borrowed from the renderer. Backends write into it but
// never create, resize or destroy it.
struct ComputeSurface {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    unsigned width = 0;
    unsigned height = 0;
    // Non-null only when the renderer created an exportable allocation for
    // the CUDA backend; the backend imports it and must not free it.
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize allocationSize = 0;
};

// Common interface for the fractal computation backends. The presented image
// is owned by the renderer (see presented_image.h); a backend only declares
// how that image must be created, attaches to it, and writes into it.
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual ComputeApi api() const = 0;
    virtual const char* name() const = 0;

    // True when the backend can run at all on this machine.
    virtual bool supported() const = 0;
    // False when the device cannot run the double precision kernels. The GUI
    // then keeps the float kernel selected.
    virtual bool supportsDouble() const = 0;

    // Bound once the Vulkan device exists. `deviceFunctions` and
    // `instanceFunctions` are QVulkanDeviceFunctions / QVulkanFunctions.
    virtual bool bind(VkDevice device, VkPhysicalDevice physicalDevice,
                      VkQueue queue, uint32_t queueFamily,
                      void* deviceFunctions, void* instanceFunctions,
                      bool doubleSupported) = 0;
    virtual void unbind() = 0;

    // Usage flags the renderer must give the presented image.
    virtual VkImageUsageFlags surfaceUsage() const = 0;
    // True when the backend imports the image through external memory, so the
    // renderer has to create an exportable allocation.
    virtual bool surfaceNeedsExternalMemory() const = 0;

    // Bind to the renderer-owned presented image and prepare per-surface GPU
    // state. The image is in SHADER_READ_ONLY_OPTIMAL on entry. attachSurface
    // must not destroy any of the Vulkan objects in `surface`.
    virtual bool attachSurface(const ComputeSurface& surface) = 0;
    // Drop per-surface GPU state. The image itself stays alive; the renderer
    // destroys it once every backend has detached.
    virtual void detachSurface() = 0;

    // Start one chunk. Returns false if the GPU is still busy with the
    // previous chunk (the caller retries later) or the request is invalid.
    // samplesPerPixel is the random-orbit budget for the Buddhabrot sets and is
    // ignored by the escape-time sets. frameTimeMs receives the duration of the
    // previous completed chunk.
    virtual bool run(ComputeSet set, bool precise,
                     const std::complex<double>& z0,
                     const std::complex<double>& c0,
                     double zoom, unsigned begIter, unsigned endIter,
                     unsigned samplesPerPixel, float* frameTimeMs) = 0;

    virtual bool busy() const = 0;
    virtual void waitIdle() = 0;

    // Diagnostics: write the current (last completed) image as a PPM.
    virtual bool dumpFrame(const char* path) = 0;
};

// Factories return nullptr when the backend was not compiled in.
std::unique_ptr<ComputeBackend> createCudaComputeBackend();
std::unique_ptr<ComputeBackend> createVulkanComputeBackend();
std::unique_ptr<ComputeBackend> createCpuComputeBackend();

// Number of backends compiled into this binary (0, 1 or 2).
int computeBackendCount();

#endif // COMPUTE_BACKEND_H
