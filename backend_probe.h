#pragma once
#ifndef BACKEND_PROBE_H
#define BACKEND_PROBE_H

// copyright by letonga 2015

#include "compute_backend.h"

#include <vulkan/vulkan.h>

// Runtime capability report used to build the Backend menu. The probe runs
// once, before the main window creates its own Vulkan device.
struct BackendProbe {
    bool cudaCompiled = false;
    bool cudaSupported = false;
    bool cudaDoubleSupported = false;

    bool vulkanCompiled = false;
    bool vulkanSupported = false;
    bool vulkanDoubleSupported = false;

    // OpenMP CPU compute. Always supported when compiled.
    bool cpuCompiled = false;
    bool cpuSupported = false;
    bool cpuDoubleSupported = true;

    // Physical device the renderer should select for Vulkan compute.
    int vulkanDeviceIndex = -1;
    VkPhysicalDeviceProperties vulkanDeviceProps = {};
};

const BackendProbe& probeComputeBackends();

// Backend selected at startup: MANDEL_COMPUTE=cuda|vulkan overrides, then
// CUDA when usable, otherwise Vulkan compute.
ComputeApi preferredComputeApi();

// Compares two physical device descriptions (vendor, device, name).
bool samePhysicalDevice(const VkPhysicalDeviceProperties& a,
                        const VkPhysicalDeviceProperties& b);

#endif // BACKEND_PROBE_H
