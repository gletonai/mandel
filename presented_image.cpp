// copyright by letonga 2015

#include "presented_image.h"

#include <QVulkanDeviceFunctions>
#include <QVulkanFunctions>
#include <iostream>

PresentedImage::~PresentedImage() {
    destroy();
}

bool PresentedImage::create(VkDevice device, VkPhysicalDevice physicalDevice,
                            QVulkanDeviceFunctions* deviceFunctions,
                            QVulkanFunctions* instanceFunctions,
                            VkQueue queue, uint32_t queueFamily,
                            const PresentedImageSpec& spec) {
    destroy();
    if (!device || !deviceFunctions || !instanceFunctions || spec.width == 0 || spec.height == 0)
        return false;

    m_device = device;
    m_df = deviceFunctions;
    m_if = instanceFunctions;
    m_format = spec.format;
    m_extent = { spec.width, spec.height };

    VkImageCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = spec.format;
    info.extent = { spec.width, spec.height, 1 };
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = spec.usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // Only the CUDA path needs an exportable allocation. The device extension
    // is enabled in VulkanRenderer::initialize() for that case.
    VkExternalMemoryImageCreateInfo externalInfo = {};
    if (spec.exportable) {
        externalInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        externalInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        info.pNext = &externalInfo;
    }

    if (m_df->vkCreateImage(m_device, &info, nullptr, &m_image) != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (presented image vkCreateImage)" << std::endl;
        destroy();
        return false;
    }

    VkMemoryRequirements req = {};
    m_df->vkGetImageMemoryRequirements(m_device, m_image, &req);
    m_allocationSize = req.size;

    VkPhysicalDeviceMemoryProperties memProps = {};
    m_if->vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            memType = i;
            break;
        }
    }
    if (memType == UINT32_MAX) {
        std::cerr << "Vulkan ERROR: no device-local memory for presented image" << std::endl;
        destroy();
        return false;
    }

    VkMemoryDedicatedAllocateInfo dedicatedInfo = {};
    VkExportMemoryAllocateInfo exportInfo = {};
    VkMemoryAllocateInfo allocInfo = {};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = req.size;
    allocInfo.memoryTypeIndex = memType;

    if (spec.exportable) {
        // A dedicated allocation is the safest route for exported image memory.
        dedicatedInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicatedInfo.image = m_image;
        exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        dedicatedInfo.pNext = &exportInfo;
        allocInfo.pNext = &dedicatedInfo;
    }

    if (m_df->vkAllocateMemory(m_device, &allocInfo, nullptr, &m_memory) != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (presented image vkAllocateMemory)" << std::endl;
        destroy();
        return false;
    }
    if (m_df->vkBindImageMemory(m_device, m_image, m_memory, 0) != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (presented image vkBindImageMemory)" << std::endl;
        destroy();
        return false;
    }

    VkImageViewCreateInfo viewInfo = {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = m_image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = spec.format;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.layerCount = 1;
    if (m_df->vkCreateImageView(m_device, &viewInfo, nullptr, &m_view) != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (presented image vkCreateImageView)" << std::endl;
        destroy();
        return false;
    }

    // The full-screen triangle samples 1:1, so nearest filtering is sufficient
    // and avoids requiring linear filtering for RGBA32F (optional in Vulkan).
    VkSamplerCreateInfo samplerInfo = {};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = 0.0f;
    if (m_df->vkCreateSampler(m_device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (presented image vkCreateSampler)" << std::endl;
        destroy();
        return false;
    }

    if (!transitionToSampledLayout(queue, queueFamily)) {
        std::cerr << "Vulkan ERROR: presented image layout transition failed" << std::endl;
        destroy();
        return false;
    }
    return true;
}

void PresentedImage::destroy() {
    if (m_df && m_device != VK_NULL_HANDLE) {
        if (m_sampler) {
            m_df->vkDestroySampler(m_device, m_sampler, nullptr);
            m_sampler = VK_NULL_HANDLE;
        }
        if (m_view) {
            m_df->vkDestroyImageView(m_device, m_view, nullptr);
            m_view = VK_NULL_HANDLE;
        }
        if (m_image) {
            m_df->vkDestroyImage(m_device, m_image, nullptr);
            m_image = VK_NULL_HANDLE;
        }
        if (m_memory) {
            m_df->vkFreeMemory(m_device, m_memory, nullptr);
            m_memory = VK_NULL_HANDLE;
        }
    }
    m_format = VK_FORMAT_UNDEFINED;
    m_extent = { 0, 0 };
    m_allocationSize = 0;
    m_device = VK_NULL_HANDLE;
    m_df = nullptr;
    m_if = nullptr;
}

ComputeSurface PresentedImage::surface() const {
    ComputeSurface surface;
    surface.image = m_image;
    surface.view = m_view;
    surface.format = m_format;
    surface.width = m_extent.width;
    surface.height = m_extent.height;
    surface.memory = m_memory;
    surface.allocationSize = m_allocationSize;
    return surface;
}

bool PresentedImage::transitionToSampledLayout(VkQueue queue, uint32_t queueFamily) {
    if (!m_df || m_device == VK_NULL_HANDLE || m_image == VK_NULL_HANDLE)
        return false;

    VkCommandPoolCreateInfo poolInfo = {};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = queueFamily;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (m_df->vkCreateCommandPool(m_device, &poolInfo, nullptr, &pool) != VK_SUCCESS)
        return false;

    VkCommandBufferAllocateInfo cmdInfo = {};
    cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdInfo.commandPool = pool;
    cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    bool ok = m_df->vkAllocateCommandBuffers(m_device, &cmdInfo, &cmd) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferBeginInfo begin = {};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ok = m_df->vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS;
        if (ok) {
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
            m_df->vkCmdPipelineBarrier(cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &barrier);
            ok = m_df->vkEndCommandBuffer(cmd) == VK_SUCCESS;
        }
        if (ok) {
            VkSubmitInfo submit = {};
            submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            ok = m_df->vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS;
        }
        if (ok)
            ok = m_df->vkQueueWaitIdle(queue) == VK_SUCCESS;
        m_df->vkFreeCommandBuffers(m_device, pool, 1, &cmd);
    }
    m_df->vkDestroyCommandPool(m_device, pool, nullptr);
    return ok;
}
