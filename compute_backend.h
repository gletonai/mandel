#pragma once
#ifndef COMPUTE_BACKEND_H
#define COMPUTE_BACKEND_H

// copyright by letonga 2015

#include <complex>
#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>

enum class ComputeApi { Cuda, Vulkan };

enum class ComputeSet {
    Mandelbrot,
    Julia,
    Buddhabrot,
    AntiBuddhabrot,
    LogisticMap
};

// Common interface for the fractal computation backends. Both backends own
// the VkImage that is presented by the Vulkan renderer: the CUDA backend
// creates an exportable image and imports it into CUDA, the Vulkan backend
// writes its own storage image from compute shaders.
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

    // Create (or replace) the presented image. On return w/h hold the actual
    // size; the renderer samples image()/imageView()/sampler().
    virtual bool createSurface(unsigned& w, unsigned& h) = 0;
    virtual void destroySurface() = 0;
    virtual VkImage image() const = 0;
    virtual VkImageView imageView() const = 0;
    virtual VkSampler sampler() const = 0;

    // Start one chunk. Returns false if the GPU is still busy with the
    // previous chunk (the caller retries later) or the request is invalid.
    // frameTimeMs receives the duration of the previous completed chunk.
    virtual bool run(ComputeSet set, bool precise,
                     const std::complex<double>& z0,
                     const std::complex<double>& c0,
                     double zoom, unsigned begIter, unsigned endIter,
                     float* frameTimeMs) = 0;

    virtual bool busy() const = 0;
    virtual void waitIdle() = 0;

    // Diagnostics: write the current (last completed) image as a PPM.
    virtual bool dumpFrame(const char* path) = 0;
};

// Factories return nullptr when the backend was not compiled in.
std::unique_ptr<ComputeBackend> createCudaComputeBackend();
std::unique_ptr<ComputeBackend> createVulkanComputeBackend();

// Number of backends compiled into this binary (0, 1 or 2).
int computeBackendCount();

#endif // COMPUTE_BACKEND_H
