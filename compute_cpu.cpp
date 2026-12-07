// copyright by letonga 2015

// OpenMP CPU compute backend.
//
// The renderer owns the presented VkImage. This backend computes float RGBA
// pixels into a host-visible staging buffer and uploads them with a buffer-to-
// image copy, transitioning the image out of and back into the layout the
// presentation pass expects.
//
// The CUDA and Vulkan backends run 2048/4096 random orbits per pixel for the
// Buddhabrot sets. That is far too much work for a CPU, so the sampler uses a
// total-orbit budget (roughly 8 orbits per pixel, 16 for Anti-Buddhabrot) and
// skips the z=0 transient, which would otherwise dominate the max-hit
// normalisation. Escape-time sets and the logistic map use the same math as the
// GPU backends.

#include "compute_backend.h"
#include "mandel_log.h"

#include <QVulkanDeviceFunctions>
#include <QVulkanFunctions>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

template <class T>
struct Point {
    T zx = T(0);
    T zy = T(0);
    unsigned int iterations = 0;
    unsigned int pathIterations = 0;
    unsigned int hits = 0;
};

struct Geometry {
    double d = 0.0;
    // Bottom-left corner of the pixel c grid.
    double c0x = 0.0;
    double c0y = 0.0;
    // Constant z0 used by Mandelbrot/logistic, and the shifted z grid origin
    // used by Julia.
    double z0x = 0.0;
    double z0y = 0.0;
    double z0gx = 0.0;
    double z0gy = 0.0;
    // Sampling region for the Buddhabrot sets: the visible rectangle.
    double minX = 0.0;
    double maxX = 0.0;
    double minY = 0.0;
    double maxY = 0.0;
};

Geometry makeGeometry(unsigned w, unsigned h, const std::complex<double>& z0,
                      const std::complex<double>& c0, double zoom) {
    const double D = std::max(w, h);
    const double d = zoom / D;
    const double shiftX = 0.5 * double(w) * zoom / D;
    const double shiftY = 0.5 * double(h) * zoom / D;

    Geometry g;
    g.d = d;
    g.c0x = c0.real() - shiftX;
    g.c0y = c0.imag() - shiftY;
    g.z0x = z0.real();
    g.z0y = z0.imag();
    g.z0gx = z0.real() - shiftX;
    g.z0gy = z0.imag() - shiftY;
    g.minX = g.c0x;
    g.maxX = g.c0x + double(w) * d;
    g.minY = g.c0y;
    g.maxY = g.c0y + double(h) * d;
    return g;
}

inline void storePixel(float* out, size_t index, float intensity) {
    out[index * 4 + 0] = 0.3f * intensity;
    out[index * 4 + 1] = intensity;
    out[index * 4 + 2] = 0.7f * intensity;
    out[index * 4 + 3] = 1.0f;
}

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline double nextUniform(uint64_t& state) {
    return (double(splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

template <class T>
inline bool escaped(T zx, T zy) {
    return zx * zx + zy * zy > T(4);
}

class CpuComputeBackend final : public ComputeBackend {
public:
    ~CpuComputeBackend() override { unbind(); }

    ComputeApi api() const override { return ComputeApi::Cpu; }
    const char* name() const override { return m_name.c_str(); }
    bool supported() const override { return true; }
    bool supportsDouble() const override { return true; }

    bool bind(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue,
              uint32_t queueFamily, void* deviceFunctions, void* instanceFunctions,
              bool doubleSupported) override {
        if (!deviceFunctions || !instanceFunctions || device == VK_NULL_HANDLE)
            return false;

        m_device = device;
        m_physicalDevice = physicalDevice;
        m_queue = queue;
        m_queueFamily = queueFamily;
        m_df = static_cast<QVulkanDeviceFunctions*>(deviceFunctions);
        m_if = static_cast<QVulkanFunctions*>(instanceFunctions);

#if defined(_OPENMP)
        m_name = "CPU (OpenMP, " + std::to_string(omp_get_max_threads()) + " threads)";
#endif

        VkCommandPoolCreateInfo poolInfo = {};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = m_queueFamily;
        if (m_df->vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_cmdPool) != VK_SUCCESS)
            return false;

        VkCommandBufferAllocateInfo cmdInfo = {};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdInfo.commandPool = m_cmdPool;
        cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdInfo.commandBufferCount = 1;
        if (m_df->vkAllocateCommandBuffers(m_device, &cmdInfo, &m_cmd) != VK_SUCCESS)
            return false;

        VkFenceCreateInfo fenceInfo = {};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (m_df->vkCreateFence(m_device, &fenceInfo, nullptr, &m_fence) != VK_SUCCESS)
            return false;

        mandelLog("cpu: bound (omp threads=%d, double=%d)",
#if defined(_OPENMP)
                  omp_get_max_threads(),
#else
                  1,
#endif
                  doubleSupported ? 1 : 0);
        return true;
    }

    void unbind() override {
        if (m_df && m_device != VK_NULL_HANDLE) {
            waitIdle();
            detachSurface();
            if (m_fence) {
                m_df->vkDestroyFence(m_device, m_fence, nullptr);
                m_fence = VK_NULL_HANDLE;
            }
            if (m_cmdPool) {
                m_df->vkDestroyCommandPool(m_device, m_cmdPool, nullptr);
                m_cmdPool = VK_NULL_HANDLE;
                m_cmd = VK_NULL_HANDLE;
            }
        }
        m_device = VK_NULL_HANDLE;
        m_physicalDevice = VK_NULL_HANDLE;
        m_queue = VK_NULL_HANDLE;
        m_df = nullptr;
        m_if = nullptr;
    }

    VkImageUsageFlags surfaceUsage() const override {
        return VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    }

    bool surfaceNeedsExternalMemory() const override { return false; }

    bool attachSurface(const ComputeSurface& surface) override {
        if (!m_df || m_device == VK_NULL_HANDLE)
            return false;
        if (!surface.image || surface.width == 0 || surface.height == 0)
            return false;

        waitIdle();
        detachSurface();

        m_image = surface.image;
        m_width = surface.width;
        m_height = surface.height;
        const VkDeviceSize stagingSize = VkDeviceSize(m_width) * m_height * 16;

        if (!createBuffer(stagingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &m_staging, &m_stagingMemory)) {
            detachSurface();
            return false;
        }
        if (m_df->vkMapMemory(m_device, m_stagingMemory, 0, VK_WHOLE_SIZE, 0,
                              &m_stagingMapped) != VK_SUCCESS) {
            detachSurface();
            return false;
        }
        return true;
    }

    void detachSurface() override {
        if (m_df && m_device != VK_NULL_HANDLE) {
            waitIdle();
            if (m_stagingMapped) {
                m_df->vkUnmapMemory(m_device, m_stagingMemory);
                m_stagingMapped = nullptr;
            }
            if (m_staging) {
                m_df->vkDestroyBuffer(m_device, m_staging, nullptr);
                m_staging = VK_NULL_HANDLE;
            }
            if (m_stagingMemory) {
                m_df->vkFreeMemory(m_device, m_stagingMemory, nullptr);
                m_stagingMemory = VK_NULL_HANDLE;
            }
        }
        m_stagingMapped = nullptr;
        m_staging = VK_NULL_HANDLE;
        m_stagingMemory = VK_NULL_HANDLE;
        m_image = VK_NULL_HANDLE;
        m_width = 0;
        m_height = 0;
        m_stateValid = false;
        std::vector<Point<float>>().swap(m_pointsF);
        std::vector<Point<double>>().swap(m_pointsD);
        std::vector<uint32_t>().swap(m_hits);
    }

    bool run(ComputeSet set, bool precise, const std::complex<double>& z0,
             const std::complex<double>& c0, double zoom, unsigned begIter,
             unsigned endIter, unsigned samplesPerPixel,
             float* frameTimeMs) override {
        if (!m_image || !m_stagingMapped || endIter <= begIter)
            return false;

        waitIdle();
        const auto started = std::chrono::steady_clock::now();

        ensureState(set, precise);
        if (begIter == 0)
            clearState();

        const Geometry g = makeGeometry(m_width, m_height, z0, c0, zoom);
        float* out = static_cast<float*>(m_stagingMapped);

        if (precise) {
            if (set == ComputeSet::Mandelbrot || set == ComputeSet::Julia)
                runEscape<double>(g, set == ComputeSet::Julia, c0, begIter,
                                  endIter, m_pointsD, out);
            else if (set == ComputeSet::Buddhabrot ||
                     set == ComputeSet::AntiBuddhabrot)
                runBuddha<double>(g, set == ComputeSet::AntiBuddhabrot,
                                  endIter, samplesPerPixel, m_hits, out);
            else
                runLogistic<double>(g, begIter, endIter, m_pointsD, m_hits, out);
        } else {
            if (set == ComputeSet::Mandelbrot || set == ComputeSet::Julia)
                runEscape<float>(g, set == ComputeSet::Julia, c0, begIter,
                                 endIter, m_pointsF, out);
            else if (set == ComputeSet::Buddhabrot ||
                     set == ComputeSet::AntiBuddhabrot)
                runBuddha<float>(g, set == ComputeSet::AntiBuddhabrot, endIter,
                                 samplesPerPixel, m_hits, out);
            else
                runLogistic<float>(g, begIter, endIter, m_pointsF, m_hits, out);
        }

        const bool ok = upload();
        const auto ended = std::chrono::steady_clock::now();
        if (frameTimeMs)
            *frameTimeMs =
                std::chrono::duration<float, std::milli>(ended - started).count();
        return ok;
    }

    bool busy() const override { return false; }

    void waitIdle() override {
        if (!m_df || m_device == VK_NULL_HANDLE)
            return;
        if (m_fence) {
            VkFence fence = m_fence;
            m_df->vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX);
        }
        m_df->vkQueueWaitIdle(m_queue);
    }

    bool dumpFrame(const char* path) override {
        if (!m_stagingMapped || !path || !*path || m_width == 0 || m_height == 0)
            return false;
        FILE* file = std::fopen(path, "wb");
        if (!file)
            return false;

        std::fprintf(file, "P6\n%u %u\n255\n", m_width, m_height);
        const float* in = static_cast<const float*>(m_stagingMapped);
        std::vector<unsigned char> row(size_t(m_width) * 3);
        auto toByte = [](float value) {
            value = std::clamp(value, 0.0f, 1.0f);
            return static_cast<unsigned char>(value * 255.0f + 0.5f);
        };
        for (unsigned y = 0; y < m_height; ++y) {
            for (unsigned x = 0; x < m_width; ++x) {
                const size_t index = (size_t(y) * m_width + x) * 4;
                row[x * 3 + 0] = toByte(in[index + 0]);
                row[x * 3 + 1] = toByte(in[index + 1]);
                row[x * 3 + 2] = toByte(in[index + 2]);
            }
            std::fwrite(row.data(), 1, row.size(), file);
        }
        std::fclose(file);
        return true;
    }

private:
    void ensureState(ComputeSet set, bool precise) {
        if (m_stateValid && m_stateSet == set && m_stateDouble == precise &&
            m_stateWidth == m_width && m_stateHeight == m_height)
            return;

        m_stateValid = true;
        m_stateSet = set;
        m_stateDouble = precise;
        m_stateWidth = m_width;
        m_stateHeight = m_height;

        const size_t count = size_t(m_width) * m_height;
        if (precise) {
            m_pointsD.assign(count, Point<double>{});
            std::vector<Point<float>>().swap(m_pointsF);
        } else {
            m_pointsF.assign(count, Point<float>{});
            std::vector<Point<double>>().swap(m_pointsD);
        }
        m_hits.assign(count, 0u);
    }

    void clearState() {
        if (m_stateDouble)
            std::fill(m_pointsD.begin(), m_pointsD.end(), Point<double>{});
        else
            std::fill(m_pointsF.begin(), m_pointsF.end(), Point<float>{});
        std::fill(m_hits.begin(), m_hits.end(), 0u);
    }

    template <class T>
    void runEscape(const Geometry& g, bool julia,
                   const std::complex<double>& c0, unsigned begin, unsigned end,
                   std::vector<Point<T>>& points, float* out) {
        const unsigned w = m_width;
        const unsigned h = m_height;
        const T d = T(g.d);
        const T cgridX = T(g.c0x);
        const T cgridY = T(g.c0y);
        const T zconstX = T(g.z0x);
        const T zconstY = T(g.z0y);
        const T zgridX = T(g.z0gx);
        const T zgridY = T(g.z0gy);
        const T cjX = T(c0.real());
        const T cjY = T(c0.imag());
        const float invN = 1.0f / float(end);
        Point<T>* pts = points.data();

#pragma omp parallel for schedule(static)
        for (int yy = 0; yy < int(h); ++yy) {
            const T ty = T(yy);
            for (unsigned x = 0; x < w; ++x) {
                const size_t index = size_t(yy) * w + x;
                Point<T>& p = pts[index];
                const T tx = T(x);
                const T cx = julia ? cjX : cgridX + tx * d;
                const T cy = julia ? cjY : cgridY + ty * d;
                T zx = (begin == 0)
                           ? (julia ? zgridX + tx * d : zconstX)
                           : p.zx;
                T zy = (begin == 0)
                           ? (julia ? zgridY + ty * d : zconstY)
                           : p.zy;

                unsigned i = begin;
                if (begin == 0 || begin == p.iterations) {
                    for (;;) {
                        if (i >= end || escaped(zx, zy)) {
                            p.iterations = i;
                            p.zx = zx;
                            p.zy = zy;
                            break;
                        }
                        const T t = zx * zx - zy * zy + cx;
                        zy = T(2) * zx * zy + cy;
                        zx = t;
                        ++i;
                    }
                }
                storePixel(out, index, float(p.iterations) * invN);
            }
        }
    }

    template <class T>
    void runBuddha(const Geometry& g, bool anti, unsigned end,
                   unsigned samplesPerPixel, std::vector<uint32_t>& hits,
                   float* out) {
        const unsigned w = m_width;
        const unsigned h = m_height;

        // The caller scales the orbit count with the iteration budget and the
        // resolution, and doubles it for Anti-Buddhabrot.
        size_t budget = size_t(std::max(1u, samplesPerPixel)) * w * h;
        budget = std::clamp<size_t>(budget, 1, size_t(1000) * 1000 * 1000);

        const uint64_t seed =
            0x9e3779b97f4a7c15ull ^ (uint64_t(end) * 2654435761u);
        uint32_t* hp = hits.data();

#pragma omp parallel for schedule(static)
        for (long long k = 0; k < static_cast<long long>(budget); ++k) {
            uint64_t rng = seed ^ (uint64_t(k) * 0x9E3779B97F4A7C15ull);
            const double cr =
                g.minX + (g.maxX - g.minX) * nextUniform(rng);
            const double ci =
                g.minY + (g.maxY - g.minY) * nextUniform(rng);

            double zx = g.z0x;
            double zy = g.z0y;
            unsigned it = 0;
            for (; it < end; ++it) {
                if (zx * zx + zy * zy > 4.0)
                    break;
                const double t = zx * zx - zy * zy + cr;
                zy = 2.0 * zx * zy + ci;
                zx = t;
            }

            bool accumulate;
            unsigned limit;
            if (anti) {
                accumulate = (it >= end);
                limit = end;
            } else {
                accumulate = (it < end && it >= 5);
                limit = it;
            }
            if (!accumulate)
                continue;

            zx = g.z0x;
            zy = g.z0y;
            for (unsigned i = 0; i < limit; ++i) {
                if (i > 0) {
                    const int px = static_cast<int>((zx - g.c0x) / g.d);
                    const int py = static_cast<int>((zy - g.c0y) / g.d);
                    if (px >= 0 && px < int(w) && py >= 0 && py < int(h)) {
#pragma omp atomic
                        hp[size_t(py) * w + px] += 1u;
                    }
                }
                const double t = zx * zx - zy * zy + cr;
                zy = 2.0 * zx * zy + ci;
                zx = t;
            }
        }

        uint32_t maxHit = 0;
#pragma omp parallel for reduction(max : maxHit)
        for (long long i = 0; i < static_cast<long long>(hits.size()); ++i)
            maxHit = std::max(maxHit, hp[i]);

        const float inv = maxHit ? 1.0f / float(maxHit) : 0.0f;
#pragma omp parallel for schedule(static)
        for (int yy = 0; yy < int(h); ++yy) {
            for (unsigned x = 0; x < w; ++x) {
                const size_t index = size_t(yy) * w + x;
                storePixel(out, index, std::sqrt(float(hp[index]) * inv));
            }
        }
    }

    template <class T>
    void runLogistic(const Geometry& g, unsigned begin, unsigned end,
                     std::vector<Point<T>>& points, std::vector<uint32_t>& hits,
                     float* out) {
        const unsigned w = m_width;
        const unsigned h = m_height;
        const T d = T(g.d);
        const T c0x = T(g.c0x);
        const T c0y = T(g.c0y);
        const T z0x = T(g.z0x);
        const T z0y = T(g.z0y);
        Point<T>* pts = points.data();
        uint32_t* hp = hits.data();

#pragma omp parallel for schedule(static)
        for (int yy = 0; yy < int(h); ++yy) {
            const T ty = T(yy);
            for (unsigned x = 0; x < w; ++x) {
                const size_t index = size_t(yy) * w + x;
                Point<T>& p = pts[index];
                const T tx = T(x);

                // Standard Mandelbrot pass: complex c, constant z0.
                const T cx = c0x + tx * d;
                const T cy = c0y + ty * d;
                T zx = (begin == 0) ? z0x : p.zx;
                T zy = (begin == 0) ? z0y : p.zy;
                unsigned i = begin;
                if (begin == 0 || begin == p.iterations) {
                    for (;;) {
                        if (i >= end || escaped(zx, zy)) {
                            p.iterations = i;
                            p.zx = zx;
                            p.zy = zy;
                            break;
                        }
                        const T t = zx * zx - zy * zy + cx;
                        zy = T(2) * zx * zy + cy;
                        zx = t;
                        ++i;
                    }
                }

                // Logistic scatter: real c, constant z0. The C++ shader runs
                // it once, on the chunk where the pixel first passes the
                // escape gate, so pathIterations == 0 is the gate here too.
                if (p.iterations < end && p.pathIterations == 0) {
                    T lzx = z0x;
                    T lzy = z0y;
                    for (unsigned pi = 0; pi < end; ++pi) {
                        if (pi > 0) {
                            const int hx = static_cast<int>((cx - c0x) / d);
                            const int hy = static_cast<int>((lzx - c0y) / d);
                            if (hx >= 0 && hx < int(w) && hy >= 0 &&
                                hy < int(h)) {
#pragma omp atomic
                                hp[size_t(hy) * w + hx] += 1u;
                            }
                        }
                        const T t = lzx * lzx - lzy * lzy + cx;
                        lzy = T(2) * lzx * lzy;
                        lzx = t;
                    }
                    p.pathIterations = end;
                }
            }
        }

        uint32_t maxHit = 0;
#pragma omp parallel for reduction(max : maxHit)
        for (long long i = 0; i < static_cast<long long>(hits.size()); ++i)
            maxHit = std::max(maxHit, hp[i]);

        const float inv = maxHit ? 1.0f / float(maxHit) : 0.0f;
#pragma omp parallel for schedule(static)
        for (int yy = 0; yy < int(h); ++yy) {
            for (unsigned x = 0; x < w; ++x) {
                const size_t index = size_t(yy) * w + x;
                storePixel(out, index, std::sqrt(float(hp[index]) * inv));
            }
        }
    }

    bool upload() {
        if (!m_df || !m_device || !m_image || !m_staging)
            return false;
        if (m_df->vkResetCommandBuffer(m_cmd, 0) != VK_SUCCESS)
            return false;

        VkCommandBufferBeginInfo beginInfo = {};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (m_df->vkBeginCommandBuffer(m_cmd, &beginInfo) != VK_SUCCESS)
            return false;

        VkImageMemoryBarrier toTransfer = {};
        toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image = m_image;
        toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        toTransfer.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        m_df->vkCmdPipelineBarrier(
            m_cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &toTransfer);

        VkBufferImageCopy region = {};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {m_width, m_height, 1};
        m_df->vkCmdCopyBufferToImage(m_cmd, m_staging, m_image,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                     &region);

        VkImageMemoryBarrier toSample = toTransfer;
        toSample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toSample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        m_df->vkCmdPipelineBarrier(
            m_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &toSample);

        if (m_df->vkEndCommandBuffer(m_cmd) != VK_SUCCESS)
            return false;

        VkFence fence = m_fence;
        m_df->vkResetFences(m_device, 1, &fence);
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &m_cmd;
        if (m_df->vkQueueSubmit(m_queue, 1, &submit, m_fence) != VK_SUCCESS)
            return false;
        if (m_df->vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX) !=
            VK_SUCCESS)
            return false;
        return true;
    }

    bool allocate(const VkMemoryRequirements& req,
                  VkMemoryPropertyFlags flags, VkDeviceMemory* memory) {
        VkPhysicalDeviceMemoryProperties props = {};
        m_if->vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &props);
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (props.memoryTypes[i].propertyFlags & flags) == flags) {
                VkMemoryAllocateInfo info = {};
                info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                info.allocationSize = req.size;
                info.memoryTypeIndex = i;
                return m_df->vkAllocateMemory(m_device, &info, nullptr, memory) ==
                       VK_SUCCESS;
            }
        }
        return false;
    }

    bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags properties, VkBuffer* buffer,
                      VkDeviceMemory* memory) {
        VkBufferCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (m_df->vkCreateBuffer(m_device, &info, nullptr, buffer) != VK_SUCCESS)
            return false;

        VkMemoryRequirements req = {};
        m_df->vkGetBufferMemoryRequirements(m_device, *buffer, &req);
        if (!allocate(req, properties, memory)) {
            m_df->vkDestroyBuffer(m_device, *buffer, nullptr);
            *buffer = VK_NULL_HANDLE;
            return false;
        }
        if (m_df->vkBindBufferMemory(m_device, *buffer, *memory, 0) !=
            VK_SUCCESS) {
            m_df->vkFreeMemory(m_device, *memory, nullptr);
            m_df->vkDestroyBuffer(m_device, *buffer, nullptr);
            *buffer = VK_NULL_HANDLE;
            *memory = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    QVulkanDeviceFunctions* m_df = nullptr;
    QVulkanFunctions* m_if = nullptr;
    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;

    VkCommandPool m_cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;

    VkImage m_image = VK_NULL_HANDLE;
    unsigned m_width = 0;
    unsigned m_height = 0;

    VkBuffer m_staging = VK_NULL_HANDLE;
    VkDeviceMemory m_stagingMemory = VK_NULL_HANDLE;
    void* m_stagingMapped = nullptr;

    ComputeSet m_stateSet = ComputeSet::Mandelbrot;
    bool m_stateDouble = true;
    bool m_stateValid = false;
    unsigned m_stateWidth = 0;
    unsigned m_stateHeight = 0;
    std::vector<Point<float>> m_pointsF;
    std::vector<Point<double>> m_pointsD;
    std::vector<uint32_t> m_hits;

    std::string m_name = "CPU (OpenMP)";
};

} // namespace

std::unique_ptr<ComputeBackend> makeCpuComputeBackend() {
    return std::make_unique<CpuComputeBackend>();
}
