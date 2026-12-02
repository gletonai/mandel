// copyright by letonga 2015

#include "backend_probe.h"

#include <QVulkanInstance>
#include <QVulkanFunctions>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(MANDEL_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

bool deviceSupportsCompute(VkPhysicalDevice dev, QVulkanFunctions* f) {
    uint32_t count = 0;
    f->vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
    if (count == 0)
        return false;
    std::vector<VkQueueFamilyProperties> families(count);
    f->vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, families.data());
    for (const auto& q : families) {
        if ((q.queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
            return true;
    }
    return false;
}

bool deviceSupportsStorage(VkPhysicalDevice dev, QVulkanFunctions* f) {
    VkFormatProperties props = {};
    f->vkGetPhysicalDeviceFormatProperties(dev, VK_FORMAT_R32G32B32A32_SFLOAT, &props);
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

} // namespace

bool samePhysicalDevice(const VkPhysicalDeviceProperties& a,
                        const VkPhysicalDeviceProperties& b) {
    return a.vendorID == b.vendorID && a.deviceID == b.deviceID &&
           std::strcmp(a.deviceName, b.deviceName) == 0;
}

ComputeApi preferredComputeApi() {
    const BackendProbe& probe = probeComputeBackends();
    const char* env = std::getenv("MANDEL_COMPUTE");
    if (env) {
        if (std::strcmp(env, "cuda") == 0 && probe.cudaSupported)
            return ComputeApi::Cuda;
        if (std::strcmp(env, "vulkan") == 0 && probe.vulkanSupported)
            return ComputeApi::Vulkan;
        if (std::strcmp(env, "cpu") == 0 && probe.cpuSupported)
            return ComputeApi::Cpu;
    }
    if (probe.cudaSupported)
        return ComputeApi::Cuda;
    if (probe.vulkanSupported)
        return ComputeApi::Vulkan;
    if (probe.cpuSupported)
        return ComputeApi::Cpu;
    return probe.cudaCompiled ? ComputeApi::Cuda : ComputeApi::Vulkan;
}

const BackendProbe& probeComputeBackends() {
    static BackendProbe probe;
    static bool probed = false;
    if (probed)
        return probe;
    probed = true;

    probe.cudaCompiled =
#if defined(MANDEL_HAVE_CUDA)
        true;
#else
        false;
#endif
    probe.vulkanCompiled =
#if defined(MANDEL_HAVE_VULKAN_COMPUTE)
        true;
#else
        false;
#endif
    probe.cpuCompiled =
#if defined(MANDEL_HAVE_OPENMP)
        true;
#else
        false;
#endif
    probe.cpuSupported = probe.cpuCompiled;
    probe.cpuDoubleSupported = probe.cpuCompiled;

    bool cudaRuntime = false;
#if defined(MANDEL_HAVE_CUDA)
    int cudaDevices = 0;
    if (cudaGetDeviceCount(&cudaDevices) == cudaSuccess && cudaDevices > 0)
        cudaRuntime = true;
#endif

    QVulkanInstance instance;
    instance.setApiVersion(QVersionNumber(1, 1));
    if (!instance.create())
        return probe;

    QVulkanFunctions* f = instance.functions();
    VkInstance vkInstance = instance.vkInstance();

    uint32_t deviceCount = 0;
    if (f->vkEnumeratePhysicalDevices(vkInstance, &deviceCount, nullptr) != VK_SUCCESS ||
        deviceCount == 0)
        return probe;

    std::vector<VkPhysicalDevice> devices(deviceCount);
    if (f->vkEnumeratePhysicalDevices(vkInstance, &deviceCount, devices.data()) != VK_SUCCESS)
        return probe;

    struct Candidate {
        int index = -1;
        VkPhysicalDeviceProperties props = {};
        bool doubleOk = false;
    };
    Candidate nvidia;
    Candidate discrete;
    Candidate first;

    for (uint32_t i = 0; i < deviceCount; ++i) {
        VkPhysicalDeviceProperties props = {};
        f->vkGetPhysicalDeviceProperties(devices[i], &props);

        if (!deviceSupportsCompute(devices[i], f) ||
            !deviceSupportsStorage(devices[i], f))
            continue;

        VkPhysicalDeviceFeatures features = {};
        f->vkGetPhysicalDeviceFeatures(devices[i], &features);

        Candidate candidate;
        candidate.index = static_cast<int>(i);
        candidate.props = props;
        candidate.doubleOk = features.shaderFloat64 == VK_TRUE;

        if (first.index < 0)
            first = candidate;
        if (candidate.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            discrete.index < 0)
            discrete = candidate;
        if (props.vendorID == 0x10DE && nvidia.index < 0)
            nvidia = candidate;
    }

    // CUDA interop requires an NVIDIA Vulkan device as well as a CUDA device.
    probe.cudaSupported = probe.cudaCompiled && cudaRuntime && nvidia.index >= 0;
    probe.cudaDoubleSupported = probe.cudaSupported;

    // Share the GPU with CUDA when it is usable; otherwise prefer a discrete
    // GPU over an integrated one, then any compute-capable device.
    const Candidate* chosen = nullptr;
    if (probe.cudaSupported && nvidia.index >= 0)
        chosen = &nvidia;
    else if (discrete.index >= 0)
        chosen = &discrete;
    else if (first.index >= 0)
        chosen = &first;

    if (chosen) {
        probe.vulkanSupported = probe.vulkanCompiled;
        probe.vulkanDeviceIndex = chosen->index;
        probe.vulkanDeviceProps = chosen->props;
        probe.vulkanDoubleSupported = chosen->doubleOk;
    }

    return probe;
}
