// copyright by letonga 2015

#include "compute_backend.h"
#include "gpumandel.h"

#include <cuda_runtime.h>

namespace {

class CudaComputeBackend : public ComputeBackend {
public:
    ~CudaComputeBackend() override { unbind(); }

    ComputeApi api() const override { return ComputeApi::Cuda; }
    const char* name() const override { return "CUDA"; }

    bool supported() const override {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    bool supportsDouble() const override { return true; }

    bool bind(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue,
              uint32_t queueFamily, void*, void*, bool) override {
        m_device = device;
        m_physicalDevice = physicalDevice;
        m_queue = queue;
        m_queueFamily = queueFamily;
        m_bound = true;
        return true;
    }

    void unbind() override {
        if (!m_bound)
            return;
        // Drop the CUDA-side import before the device disappears or another
        // backend takes over. The Vulkan image itself belongs to the renderer.
        detachSurface();
        m_bound = false;
        m_device = VK_NULL_HANDLE;
        m_physicalDevice = VK_NULL_HANDLE;
        m_queue = VK_NULL_HANDLE;
    }

    VkImageUsageFlags surfaceUsage() const override {
        // CUDA writes through a surface object; Vulkan only samples.
        return VK_IMAGE_USAGE_SAMPLED_BIT;
    }

    bool surfaceNeedsExternalMemory() const override { return true; }

    bool attachSurface(const ComputeSurface& surface) override {
        if (m_device == VK_NULL_HANDLE || m_queue == VK_NULL_HANDLE)
            return false;
        if (!surface.image || !surface.memory || surface.width == 0 || surface.height == 0)
            return false;
        if (!registerVulkanImage(m_device, m_queue, m_queueFamily,
                                 surface.image, surface.memory, surface.allocationSize,
                                 surface.width, surface.height))
            return false;
        m_width = surface.width;
        m_height = surface.height;
        return true;
    }

    void detachSurface() override {
        // The renderer waits for Vulkan, but a CUDA chunk may still be
        // writing through the surface object; drain it before dropping the
        // import.
        if (m_width != 0)
            waitIdle();
        unregisterVulkanImage();
        m_width = 0;
        m_height = 0;
    }

    bool run(ComputeSet set, bool precise,
             const std::complex<double>& z0, const std::complex<double>& c0,
             double zoom, unsigned begIter, unsigned endIter,
             unsigned samplesPerPixel, float* frameTimeMs) override {
        if (vulkanRenderBusy())
            return false;

        bool ok = false;
        if (precise) {
            switch (set) {
                case ComputeSet::Mandelbrot:
                    ok = runMandelbrot<double>(m_width, m_height, z0, c0, zoom, begIter, endIter, frameTimeMs);
                    break;
                case ComputeSet::Julia:
                    ok = runJulia<double>(m_width, m_height, z0, c0, zoom, begIter, endIter, frameTimeMs);
                    break;
                case ComputeSet::Buddhabrot:
                    ok = runBuddha<double>(m_width, m_height, z0, c0, zoom, begIter, endIter, samplesPerPixel, frameTimeMs);
                    break;
                case ComputeSet::AntiBuddhabrot:
                    ok = runAntiBuddha<double>(m_width, m_height, z0, c0, zoom, begIter, endIter, samplesPerPixel, frameTimeMs);
                    break;
                case ComputeSet::LogisticMap:
                    ok = runLogisticMap<double>(m_width, m_height, z0, c0, zoom, begIter, endIter, frameTimeMs);
                    break;
            }
        } else {
            const std::complex<float> z0f(z0.real(), z0.imag());
            const std::complex<float> c0f(c0.real(), c0.imag());
            const float zoomf = static_cast<float>(zoom);
            switch (set) {
                case ComputeSet::Mandelbrot:
                    ok = runMandelbrot<float>(m_width, m_height, z0f, c0f, zoomf, begIter, endIter, frameTimeMs);
                    break;
                case ComputeSet::Julia:
                    ok = runJulia<float>(m_width, m_height, z0f, c0f, zoomf, begIter, endIter, frameTimeMs);
                    break;
                case ComputeSet::Buddhabrot:
                    ok = runBuddha<float>(m_width, m_height, z0f, c0f, zoomf, begIter, endIter, samplesPerPixel, frameTimeMs);
                    break;
                case ComputeSet::AntiBuddhabrot:
                    ok = runAntiBuddha<float>(m_width, m_height, z0f, c0f, zoomf, begIter, endIter, samplesPerPixel, frameTimeMs);
                    break;
                case ComputeSet::LogisticMap:
                    ok = runLogisticMap<float>(m_width, m_height, z0f, c0f, zoomf, begIter, endIter, frameTimeMs);
                    break;
            }
        }
        return ok;
    }

    bool busy() const override { return vulkanRenderBusy(); }
    void waitIdle() override { cudaDeviceSynchronize(); }

    bool dumpFrame(const char* path) override { return dumpVulkanImageToPpm(path); }

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    unsigned m_width = 0;
    unsigned m_height = 0;
    bool m_bound = false;
};

} // namespace

std::unique_ptr<ComputeBackend> makeCudaComputeBackend() {
    return std::make_unique<CudaComputeBackend>();
}
