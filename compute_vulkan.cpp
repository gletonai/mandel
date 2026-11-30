// copyright by letonga 2015

#include "compute_vulkan.h"

#include <QVulkanDeviceFunctions>
#include <QVulkanFunctions>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

// SPIR-V compiled and embedded by CMake (see CMakeLists.txt).
#include "iter_mandelbrot_32.spv.h"
#include "iter_mandelbrot_64.spv.h"
#include "iter_julia_32.spv.h"
#include "iter_julia_64.spv.h"
#include "iter_buddha_32.spv.h"
#include "iter_buddha_64.spv.h"
#include "iter_antibuddha_32.spv.h"
#include "iter_antibuddha_64.spv.h"
#include "iter_logistic_32.spv.h"
#include "iter_logistic_64.spv.h"
#include "paint_iter_32.spv.h"
#include "paint_iter_64.spv.h"
#include "paint_hits_32.spv.h"
#include "paint_hits_64.spv.h"
#include "clear_32.spv.h"
#include "clear_64.spv.h"
#include "max_32.spv.h"
#include "max_64.spv.h"

namespace {

// Push constant block. Must match compute_*.comp exactly.
template <class R>
struct PushParams {
    R z0x, z0y;
    R c0x, c0y;
    R d;
    R minX, maxX, minY, maxY;
    uint32_t n, N, w, h, seed, samples;
};

// Per-pixel state; must match the std430 layout of `Point` in
// compute_common.glsl.
struct StateF {
    float zx, zy;
    uint32_t iterations, pathIterations, hits;
};
struct StateD {
    double zx, zy;
    uint32_t iterations, pathIterations, hits;
};

static_assert(sizeof(StateF) == 20, "StateF must match std430 Point");
static_assert(sizeof(StateD) == 32, "StateD must match std430 Point");
static_assert(sizeof(PushParams<float>) == 60, "push constant layout");
static_assert(sizeof(PushParams<double>) == 96, "push constant layout");

struct ShaderBlob {
    const unsigned char* data;
    unsigned int size;
};

const ShaderBlob kIterShaders[5][2] = {
    { { iter_mandelbrot_32_spv, iter_mandelbrot_32_spv_len },
      { iter_mandelbrot_64_spv, iter_mandelbrot_64_spv_len } },
    { { iter_julia_32_spv, iter_julia_32_spv_len },
      { iter_julia_64_spv, iter_julia_64_spv_len } },
    { { iter_buddha_32_spv, iter_buddha_32_spv_len },
      { iter_buddha_64_spv, iter_buddha_64_spv_len } },
    { { iter_antibuddha_32_spv, iter_antibuddha_32_spv_len },
      { iter_antibuddha_64_spv, iter_antibuddha_64_spv_len } },
    { { iter_logistic_32_spv, iter_logistic_32_spv_len },
      { iter_logistic_64_spv, iter_logistic_64_spv_len } },
};

const ShaderBlob kPaintIterShaders[2] = {
    { paint_iter_32_spv, paint_iter_32_spv_len },
    { paint_iter_64_spv, paint_iter_64_spv_len },
};
const ShaderBlob kPaintHitsShaders[2] = {
    { paint_hits_32_spv, paint_hits_32_spv_len },
    { paint_hits_64_spv, paint_hits_64_spv_len },
};
const ShaderBlob kClearShaders[2] = {
    { clear_32_spv, clear_32_spv_len },
    { clear_64_spv, clear_64_spv_len },
};
const ShaderBlob kMaxShaders[2] = {
    { max_32_spv, max_32_spv_len },
    { max_64_spv, max_64_spv_len },
};

class VulkanComputeBackend : public ComputeBackend {
public:
    ~VulkanComputeBackend() override { unbind(); }

    ComputeApi api() const override { return ComputeApi::Vulkan; }
    const char* name() const override { return "Vulkan"; }
    bool supported() const override { return true; }
    bool supportsDouble() const override { return m_double; }

    bool bind(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue,
              uint32_t queueFamily, void* deviceFunctions, void* instanceFunctions,
              bool doubleSupported) override {
        if (!deviceFunctions || !instanceFunctions)
            return false;
        m_device = device;
        m_physicalDevice = physicalDevice;
        m_queue = queue;
        m_queueFamily = queueFamily;
        m_df = static_cast<QVulkanDeviceFunctions*>(deviceFunctions);
        m_if = static_cast<QVulkanFunctions*>(instanceFunctions);
        m_double = doubleSupported;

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
        // Start signaled: no submission is pending yet, so busy() must be
        // false and waitIdle() must not block.
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (m_df->vkCreateFence(m_device, &fenceInfo, nullptr, &m_fence) != VK_SUCCESS)
            return false;

        VkPhysicalDeviceProperties props = {};
        m_if->vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
        m_timestampPeriod = props.limits.timestampPeriod;
        if (props.limits.timestampComputeAndGraphics && m_timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo queryInfo = {};
            queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queryInfo.queryCount = 2;
            if (m_df->vkCreateQueryPool(m_device, &queryInfo, nullptr, &m_queryPool) != VK_SUCCESS)
                m_queryPool = VK_NULL_HANDLE;
        }

        VkDescriptorSetLayoutBinding bindings[3] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo setInfo = {};
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setInfo.bindingCount = 3;
        setInfo.pBindings = bindings;
        if (m_df->vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_setLayout) != VK_SUCCESS)
            return false;

        VkPushConstantRange range = {};
        range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        range.offset = 0;
        range.size = sizeof(PushParams<double>);

        VkPipelineLayoutCreateInfo layoutInfo = {};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &m_setLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
        if (m_df->vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_pipeLayout) != VK_SUCCESS)
            return false;

        VkDescriptorPoolSize sizes[2] = {};
        sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        sizes[0].descriptorCount = 2;
        sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sizes[1].descriptorCount = 1;

        VkDescriptorPoolCreateInfo dpInfo = {};
        dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpInfo.maxSets = 1;
        dpInfo.poolSizeCount = 2;
        dpInfo.pPoolSizes = sizes;
        if (m_df->vkCreateDescriptorPool(m_device, &dpInfo, nullptr, &m_descPool) != VK_SUCCESS)
            return false;

        VkDescriptorSetAllocateInfo dsInfo = {};
        dsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsInfo.descriptorPool = m_descPool;
        dsInfo.descriptorSetCount = 1;
        dsInfo.pSetLayouts = &m_setLayout;
        if (m_df->vkAllocateDescriptorSets(m_device, &dsInfo, &m_descSet) != VK_SUCCESS)
            return false;

        VkSamplerCreateInfo samplerInfo = {};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        // The full-screen triangle samples the image 1:1, so nearest is
        // sufficient and avoids requiring linear filtering for RGBA32F
        // (optional in Vulkan).
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (m_df->vkCreateSampler(m_device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS)
            return false;

        for (int set = 0; set < 5; ++set) {
            for (int prec = 0; prec < 2; ++prec) {
                if (prec == 1 && !m_double)
                    continue;
                m_iterPipe[set][prec] = createPipeline(kIterShaders[set][prec]);
                if (!m_iterPipe[set][prec])
                    return false;
            }
        }
        for (int prec = 0; prec < 2; ++prec) {
            if (prec == 1 && !m_double)
                continue;
            m_paintIter[prec] = createPipeline(kPaintIterShaders[prec]);
            m_paintHits[prec] = createPipeline(kPaintHitsShaders[prec]);
            m_clearPipe[prec] = createPipeline(kClearShaders[prec]);
            m_maxPipe[prec] = createPipeline(kMaxShaders[prec]);
            if (!m_paintIter[prec] || !m_paintHits[prec] ||
                !m_clearPipe[prec] || !m_maxPipe[prec])
                return false;
        }

        return true;
    }

    void unbind() override {
        if (!m_df || m_device == VK_NULL_HANDLE)
            return;
        waitIdle();
        destroySurface();

        for (auto& row : m_iterPipe)
            for (auto& pipe : row)
                destroyPipeline(pipe);
        for (int i = 0; i < 2; ++i) {
            destroyPipeline(m_paintIter[i]);
            destroyPipeline(m_paintHits[i]);
            destroyPipeline(m_clearPipe[i]);
            destroyPipeline(m_maxPipe[i]);
        }
        if (m_sampler) {
            m_df->vkDestroySampler(m_device, m_sampler, nullptr);
            m_sampler = VK_NULL_HANDLE;
        }
        if (m_descPool) {
            m_df->vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
            m_descPool = VK_NULL_HANDLE;
            m_descSet = VK_NULL_HANDLE;
        }
        if (m_pipeLayout) {
            m_df->vkDestroyPipelineLayout(m_device, m_pipeLayout, nullptr);
            m_pipeLayout = VK_NULL_HANDLE;
        }
        if (m_setLayout) {
            m_df->vkDestroyDescriptorSetLayout(m_device, m_setLayout, nullptr);
            m_setLayout = VK_NULL_HANDLE;
        }
        if (m_queryPool) {
            m_df->vkDestroyQueryPool(m_device, m_queryPool, nullptr);
            m_queryPool = VK_NULL_HANDLE;
        }
        if (m_fence) {
            m_df->vkDestroyFence(m_device, m_fence, nullptr);
            m_fence = VK_NULL_HANDLE;
        }
        if (m_cmdPool) {
            m_df->vkDestroyCommandPool(m_device, m_cmdPool, nullptr);
            m_cmdPool = VK_NULL_HANDLE;
            m_cmd = VK_NULL_HANDLE;
        }
        m_device = VK_NULL_HANDLE;
        m_df = nullptr;
        m_if = nullptr;
    }

    bool createSurface(unsigned& w, unsigned& h) override {
        if (!m_device || !m_df)
            return false;

        waitIdle();
        destroySurface();

        if (w == 0 || h == 0) {
            w = 640;
            h = 512;
        }
        m_width = w;
        m_height = h;

        VkImageCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        info.extent = { w, h, 1 };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (m_df->vkCreateImage(m_device, &info, nullptr, &m_image) != VK_SUCCESS) {
            m_image = VK_NULL_HANDLE;
            return false;
        }

        VkMemoryRequirements req = {};
        m_df->vkGetImageMemoryRequirements(m_device, m_image, &req);
        if (!allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &m_imageMemory) ||
            m_df->vkBindImageMemory(m_device, m_image, m_imageMemory, 0) != VK_SUCCESS)
            return false;

        VkImageViewCreateInfo viewInfo = {};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = m_image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.layerCount = 1;
        if (m_df->vkCreateImageView(m_device, &viewInfo, nullptr, &m_view) != VK_SUCCESS)
            return false;

        // One state buffer sized for the widest (double) layout; both shader
        // variants index it consistently for their own stride.
        const VkDeviceSize stateSize = VkDeviceSize(w) * h * sizeof(StateD);
        if (!createBuffer(stateSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          &m_stateBuffer, &m_stateMemory))
            return false;
        if (!createBuffer(sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          &m_maxBuffer, &m_maxMemory))
            return false;

        VkDescriptorBufferInfo stateInfo = { m_stateBuffer, 0, VK_WHOLE_SIZE };
        VkDescriptorImageInfo imageInfo = {};
        imageInfo.sampler = m_sampler;
        imageInfo.imageView = m_view;
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorBufferInfo maxInfo = { m_maxBuffer, 0, VK_WHOLE_SIZE };

        VkWriteDescriptorSet writes[3] = {};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = m_descSet;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
        }
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &stateInfo;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &imageInfo;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo = &maxInfo;
        m_df->vkUpdateDescriptorSets(m_device, 3, writes, 0, nullptr);

        // Leave the image in the sampled layout so the renderer can already
        // present it (a first frame may arrive before the first compute run).
        if (!transitionInitialLayout()) {
            destroySurface();
            return false;
        }
        return true;
    }

    void destroySurface() override {
        if (!m_df || m_device == VK_NULL_HANDLE)
            return;
        if (busy())
            waitIdle();
        if (m_view) {
            m_df->vkDestroyImageView(m_device, m_view, nullptr);
            m_view = VK_NULL_HANDLE;
        }
        if (m_image) {
            m_df->vkDestroyImage(m_device, m_image, nullptr);
            m_image = VK_NULL_HANDLE;
        }
        if (m_imageMemory) {
            m_df->vkFreeMemory(m_device, m_imageMemory, nullptr);
            m_imageMemory = VK_NULL_HANDLE;
        }
        if (m_stateBuffer) {
            m_df->vkDestroyBuffer(m_device, m_stateBuffer, nullptr);
            m_stateBuffer = VK_NULL_HANDLE;
        }
        if (m_stateMemory) {
            m_df->vkFreeMemory(m_device, m_stateMemory, nullptr);
            m_stateMemory = VK_NULL_HANDLE;
        }
        if (m_maxBuffer) {
            m_df->vkDestroyBuffer(m_device, m_maxBuffer, nullptr);
            m_maxBuffer = VK_NULL_HANDLE;
        }
        if (m_maxMemory) {
            m_df->vkFreeMemory(m_device, m_maxMemory, nullptr);
            m_maxMemory = VK_NULL_HANDLE;
        }
        m_layoutReady = false;
        m_havePrevTiming = false;
        m_width = 0;
        m_height = 0;
    }

    VkImage image() const override { return m_image; }
    VkImageView imageView() const override { return m_view; }
    VkSampler sampler() const override { return m_sampler; }

    bool run(ComputeSet set, bool precise,
             const std::complex<double>& z0, const std::complex<double>& c0,
             double zoom, unsigned begIter, unsigned endIter,
             float* frameTimeMs) override {
        if (!m_device || !m_image || !m_descSet || !m_cmd)
            return false;
        if (busy())
            return false;
        if (precise && !m_double)
            return false;

        if (m_havePrevTiming) {
            if (frameTimeMs && m_queryPool && m_timestampPeriod > 0.0f) {
                uint64_t q[2] = { 0, 0 };
                if (m_df->vkGetQueryPoolResults(m_device, m_queryPool, 0, 2,
                                                sizeof(q), q, sizeof(uint64_t),
                                                VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                    *frameTimeMs = static_cast<float>(
                        double(q[1] - q[0]) * m_timestampPeriod / 1000000.0);
                }
            }
            m_havePrevTiming = false;
        }

        const bool ok = precise
            ? recordFrame<double>(set, z0, c0, zoom, begIter, endIter)
            : recordFrame<float>(set, z0, c0, zoom, begIter, endIter);
        if (!ok)
            return false;

        VkFence fence = m_fence;
        m_df->vkResetFences(m_device, 1, &fence);
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &m_cmd;
        if (m_df->vkQueueSubmit(m_queue, 1, &submit, m_fence) != VK_SUCCESS)
            return false;

        m_havePrevTiming = m_queryPool != VK_NULL_HANDLE;
        return true;
    }

    bool busy() const override {
        if (!m_df || m_device == VK_NULL_HANDLE || m_fence == VK_NULL_HANDLE)
            return false;
        return m_df->vkGetFenceStatus(m_device, m_fence) == VK_NOT_READY;
    }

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
        if (!m_df || !m_image || !path || !*path || m_width == 0 || m_height == 0)
            return false;
        if (busy())
            return false;

        const VkDeviceSize rowBytes = VkDeviceSize(m_width) * 16;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (!createBuffer(rowBytes * m_height,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &buffer, &memory))
            return false;

        if (m_df->vkResetCommandBuffer(m_cmd, 0) != VK_SUCCESS) {
            m_df->vkDestroyBuffer(m_device, buffer, nullptr);
            m_df->vkFreeMemory(m_device, memory, nullptr);
            return false;
        }
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (m_df->vkBeginCommandBuffer(m_cmd, &begin) != VK_SUCCESS) {
            m_df->vkDestroyBuffer(m_device, buffer, nullptr);
            m_df->vkFreeMemory(m_device, memory, nullptr);
            return false;
        }

        imageBarrier(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        VkBufferImageCopy region = {};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = { m_width, m_height, 1 };
        m_df->vkCmdCopyImageToBuffer(m_cmd, m_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     buffer, 1, &region);

        imageBarrier(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        const bool recorded = m_df->vkEndCommandBuffer(m_cmd) == VK_SUCCESS;
        const bool done = recorded && submitAndWait();

        void* mapped = nullptr;
        bool wrote = false;
        if (done && m_df->vkMapMemory(m_device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS) {
            FILE* f = std::fopen(path, "wb");
            if (f) {
                std::fprintf(f, "P6\n%u %u\n255\n", m_width, m_height);
                const float* pixels = static_cast<const float*>(mapped);
                std::vector<unsigned char> row(static_cast<size_t>(m_width) * 3);
                for (unsigned y = 0; y < m_height; ++y) {
                    for (unsigned x = 0; x < m_width; ++x) {
                        const float* c = pixels + (size_t(y) * m_width + x) * 4;
                        for (int k = 0; k < 3; ++k) {
                            float v = c[k];
                            if (v != v) v = 0.0f;
                            if (v < 0.0f) v = 0.0f;
                            if (v > 1.0f) v = 1.0f;
                            row[size_t(x) * 3 + k] = static_cast<unsigned char>(v * 255.0f + 0.5f);
                        }
                    }
                    std::fwrite(row.data(), 1, row.size(), f);
                }
                std::fclose(f);
                wrote = true;
            }
            m_df->vkUnmapMemory(m_device, memory);
        }

        m_df->vkDestroyBuffer(m_device, buffer, nullptr);
        m_df->vkFreeMemory(m_device, memory, nullptr);
        return wrote;
    }

private:
    bool allocate(const VkMemoryRequirements& req, VkMemoryPropertyFlags flags,
                  VkDeviceMemory* memory) {
        VkPhysicalDeviceMemoryProperties props = {};
        m_if->vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &props);
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (props.memoryTypes[i].propertyFlags & flags) == flags) {
                VkMemoryAllocateInfo info = {};
                info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                info.allocationSize = req.size;
                info.memoryTypeIndex = i;
                return m_df->vkAllocateMemory(m_device, &info, nullptr, memory) == VK_SUCCESS;
            }
        }
        return false;
    }

    bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags properties,
                      VkBuffer* buffer, VkDeviceMemory* memory) {
        VkBufferCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage = usage;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (m_df->vkCreateBuffer(m_device, &info, nullptr, buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req = {};
        m_df->vkGetBufferMemoryRequirements(m_device, *buffer, &req);
        if (!allocate(req, properties, memory) ||
            m_df->vkBindBufferMemory(m_device, *buffer, *memory, 0) != VK_SUCCESS)
            return false;
        return true;
    }

    VkPipeline createPipeline(const ShaderBlob& blob) {
        VkShaderModuleCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = blob.size;
        info.pCode = reinterpret_cast<const uint32_t*>(blob.data);

        VkShaderModule module = VK_NULL_HANDLE;
        if (m_df->vkCreateShaderModule(m_device, &info, nullptr, &module) != VK_SUCCESS)
            return VK_NULL_HANDLE;

        VkComputePipelineCreateInfo pipeInfo = {};
        pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeInfo.stage.module = module;
        pipeInfo.stage.pName = "main";
        pipeInfo.layout = m_pipeLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult res = m_df->vkCreateComputePipelines(
            m_device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipeline);
        m_df->vkDestroyShaderModule(m_device, module, nullptr);
        if (res != VK_SUCCESS) {
            std::cerr << "Vulkan compute: pipeline creation failed (" << res << ")" << std::endl;
            return VK_NULL_HANDLE;
        }
        return pipeline;
    }

    void destroyPipeline(VkPipeline& pipeline) {
        if (pipeline && m_df)
            m_df->vkDestroyPipeline(m_device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }

    bool submitAndWait() {
        VkFence fence = m_fence;
        m_df->vkResetFences(m_device, 1, &fence);
        VkSubmitInfo submit = {};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &m_cmd;
        if (m_df->vkQueueSubmit(m_queue, 1, &submit, m_fence) != VK_SUCCESS)
            return false;
        return m_df->vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool transitionInitialLayout() {
        if (m_df->vkResetCommandBuffer(m_cmd, 0) != VK_SUCCESS)
            return false;
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (m_df->vkBeginCommandBuffer(m_cmd, &begin) != VK_SUCCESS)
            return false;

        VkImageMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_image;
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        m_df->vkCmdPipelineBarrier(m_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                   0, nullptr, 0, nullptr, 1, &barrier);
        if (m_df->vkEndCommandBuffer(m_cmd) != VK_SUCCESS)
            return false;
        if (!submitAndWait())
            return false;
        m_layoutReady = true;
        return true;
    }

    void imageBarrier(VkImageLayout oldLayout, VkImageLayout newLayout,
                      VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                      VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
        VkImageMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = oldLayout;
        barrier.newLayout = newLayout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_image;
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        barrier.srcAccessMask = srcAccess;
        barrier.dstAccessMask = dstAccess;
        m_df->vkCmdPipelineBarrier(m_cmd, srcStage, dstStage, 0,
                                   0, nullptr, 0, nullptr, 1, &barrier);
    }

    void memoryBarrier(VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                       VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = srcAccess;
        barrier.dstAccessMask = dstAccess;
        m_df->vkCmdPipelineBarrier(m_cmd, srcStage, dstStage, 0,
                                   1, &barrier, 0, nullptr, 0, nullptr);
    }

    template <class R>
    bool recordFrame(ComputeSet set, const std::complex<double>& z0,
                     const std::complex<double>& c0, double zoom,
                     unsigned begIter, unsigned endIter) {
        constexpr int prec = sizeof(R) == 8 ? 1 : 0;

        if (m_df->vkResetCommandBuffer(m_cmd, 0) != VK_SUCCESS)
            return false;
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (m_df->vkBeginCommandBuffer(m_cmd, &begin) != VK_SUCCESS)
            return false;

        // Wait for the previous chunk's buffer writes and the renderer's
        // sampling of the image.
        memoryBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_TRANSFER_WRITE_BIT);
        imageBarrier(m_layoutReady ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                   : VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_GENERAL,
                     m_layoutReady ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                   : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     m_layoutReady ? VK_ACCESS_SHADER_READ_BIT : 0,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT);
        m_layoutReady = true;

        if (m_queryPool) {
            m_df->vkCmdResetQueryPool(m_cmd, m_queryPool, 0, 2);
            m_df->vkCmdWriteTimestamp(m_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_queryPool, 0);
        }

        m_df->vkCmdBindDescriptorSets(m_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      m_pipeLayout, 0, 1, &m_descSet, 0, nullptr);

        const R rw = R(m_width);
        const R rh = R(m_height);
        const unsigned D = std::max(m_width, m_height);
        const R rd = R(D > 0 ? D : 1);
        const R zoomr = R(zoom);
        const R d = zoomr / rd;
        // Same evaluation order as the CUDA run* functions, so both backends
        // place the view on exactly the same coordinates.
        const R shiftX = R(0.5) * rw * zoomr / rd;
        const R shiftY = R(0.5) * rh * zoomr / rd;

        PushParams<R> p = {};
        p.d = d;
        p.w = m_width;
        p.h = m_height;
        p.n = begIter;
        p.N = endIter;
        p.seed = begIter * 2654435761u + 0x9e3779b9u;

        const uint32_t gx = (m_width + 7) / 8;
        const uint32_t gy = (m_height + 7) / 8;

        auto dispatch = [&](VkPipeline pipeline, uint32_t groupsX, uint32_t groupsY) {
            m_df->vkCmdBindPipeline(m_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            m_df->vkCmdPushConstants(m_cmd, m_pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0, sizeof(p), &p);
            m_df->vkCmdDispatch(m_cmd, groupsX, groupsY, 1);
        };
        auto computeBarrier = [&]() {
            memoryBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };
        auto clearAndReduce = [&]() {
            m_df->vkCmdFillBuffer(m_cmd, m_maxBuffer, 0, sizeof(uint32_t), 0);
            memoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            dispatch(m_maxPipe[prec], gx, gy);
            computeBarrier();
        };

        switch (set) {
            case ComputeSet::Mandelbrot:
                p.c0x = R(c0.real()) - shiftX;
                p.c0y = R(c0.imag()) - shiftY;
                p.z0x = R(z0.real());
                p.z0y = R(z0.imag());
                dispatch(m_iterPipe[0][prec], gx, gy);
                computeBarrier();
                dispatch(m_paintIter[prec], gx, gy);
                break;

            case ComputeSet::Julia:
                p.c0x = R(c0.real());
                p.c0y = R(c0.imag());
                p.z0x = R(z0.real()) - shiftX;
                p.z0y = R(z0.imag()) - shiftY;
                dispatch(m_iterPipe[1][prec], gx, gy);
                computeBarrier();
                dispatch(m_paintIter[prec], gx, gy);
                break;

            case ComputeSet::Buddhabrot:
            case ComputeSet::AntiBuddhabrot: {
                p.c0x = R(c0.real()) - shiftX;
                p.c0y = R(c0.imag()) - shiftY;

                const R viewMaxX = p.c0x + rw * d;
                const R viewMaxY = p.c0y + rh * d;
                const R cx = (p.c0x + viewMaxX) / R(2.0);
                const R cy = (p.c0y + viewMaxY) / R(2.0);
                const R rx = viewMaxX - p.c0x;
                const R ry = viewMaxY - p.c0y;
                p.minX = cx - rx * R(1.5);
                p.maxX = cx + rx * R(1.5);
                p.minY = cy - ry * R(1.5);
                p.maxY = cy + ry * R(1.5);
                p.samples = (set == ComputeSet::Buddhabrot) ? 2048u : 4096u;

                if (begIter == 0) {
                    dispatch(m_clearPipe[prec], gx, gy);
                    computeBarrier();
                }
                const uint32_t groups1d = (m_width * m_height + 63u) / 64u;
                const int setIndex = (set == ComputeSet::Buddhabrot) ? 2 : 3;
                dispatch(m_iterPipe[setIndex][prec], groups1d, 1);
                computeBarrier();
                clearAndReduce();
                dispatch(m_paintHits[prec], gx, gy);
                break;
            }

            case ComputeSet::LogisticMap:
                p.c0x = R(c0.real()) - shiftX;
                p.c0y = R(c0.imag()) - shiftY;
                p.z0x = R(z0.real());
                p.z0y = R(z0.imag());

                if (begIter == 0) {
                    dispatch(m_clearPipe[prec], gx, gy);
                    computeBarrier();
                }
                dispatch(m_iterPipe[0][prec], gx, gy);
                computeBarrier();
                // The logistic pass always covers the full iteration budget.
                p.n = 0;
                p.N = endIter;
                dispatch(m_iterPipe[4][prec], gx, gy);
                computeBarrier();
                clearAndReduce();
                dispatch(m_paintHits[prec], gx, gy);
                break;
        }

        if (m_queryPool)
            m_df->vkCmdWriteTimestamp(m_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_queryPool, 1);

        imageBarrier(VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_SHADER_READ_BIT);

        return m_df->vkEndCommandBuffer(m_cmd) == VK_SUCCESS;
    }

    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    QVulkanDeviceFunctions* m_df = nullptr;
    QVulkanFunctions* m_if = nullptr;
    bool m_double = false;

    VkCommandPool m_cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriod = 0.0f;
    bool m_havePrevTiming = false;

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSet m_descSet = VK_NULL_HANDLE;

    VkImage m_image = VK_NULL_HANDLE;
    VkDeviceMemory m_imageMemory = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkBuffer m_stateBuffer = VK_NULL_HANDLE;
    VkDeviceMemory m_stateMemory = VK_NULL_HANDLE;
    VkBuffer m_maxBuffer = VK_NULL_HANDLE;
    VkDeviceMemory m_maxMemory = VK_NULL_HANDLE;

    unsigned m_width = 0;
    unsigned m_height = 0;
    bool m_layoutReady = false;

    VkPipeline m_iterPipe[5][2] = {};
    VkPipeline m_paintIter[2] = {};
    VkPipeline m_paintHits[2] = {};
    VkPipeline m_clearPipe[2] = {};
    VkPipeline m_maxPipe[2] = {};
};

} // namespace

std::unique_ptr<ComputeBackend> makeVulkanComputeBackend() {
    return std::make_unique<VulkanComputeBackend>();
}
