#pragma once
#ifndef PRESENTED_IMAGE_H
#define PRESENTED_IMAGE_H

#include "compute_backend.h"

#include <vulkan/vulkan.h>

class QVulkanDeviceFunctions;
class QVulkanFunctions;

// What the renderer needs to know before it creates the presented image.
struct PresentedImageSpec {
    VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
    unsigned width = 0;
    unsigned height = 0;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    // The CUDA backend imports this allocation through an OPAQUE_FD handle.
    bool exportable = false;
};

// The image that is sampled by the presentation pass. It is a presentation
// resource, so the renderer owns it: it creates the image, memory, view and
// sampler, keeps the image in SHADER_READ_ONLY_OPTIMAL while at rest, and
// destroys everything. Compute backends receive a borrowed ComputeSurface and
// must never destroy any of it.
class PresentedImage {
public:
    PresentedImage() = default;
    ~PresentedImage();
    PresentedImage(const PresentedImage&) = delete;
    PresentedImage& operator=(const PresentedImage&) = delete;

    bool create(VkDevice device, VkPhysicalDevice physicalDevice,
                QVulkanDeviceFunctions* deviceFunctions,
                QVulkanFunctions* instanceFunctions,
                VkQueue queue, uint32_t queueFamily,
                const PresentedImageSpec& spec);
    void destroy();

    bool valid() const { return m_image != VK_NULL_HANDLE; }
    VkImage image() const { return m_image; }
    VkImageView view() const { return m_view; }
    VkSampler sampler() const { return m_sampler; }
    VkExtent2D extent() const { return m_extent; }
    ComputeSurface surface() const;

private:
    // Move a freshly created image to SHADER_READ_ONLY_OPTIMAL so both the
    // presentation pass and the backends agree on the resting layout.
    bool transitionToSampledLayout(VkQueue queue, uint32_t queueFamily);

    VkDevice m_device = VK_NULL_HANDLE;
    QVulkanDeviceFunctions* m_df = nullptr;
    QVulkanFunctions* m_if = nullptr;
    VkImage m_image = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkExtent2D m_extent = {0, 0};
    VkDeviceSize m_allocationSize = 0;
};

#endif // PRESENTED_IMAGE_H
