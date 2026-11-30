#pragma once
#ifndef COMPUTE_VULKAN_H
#define COMPUTE_VULKAN_H

#include "compute_backend.h"

// Defined in compute_vulkan.cpp; returns nullptr when not compiled.
std::unique_ptr<ComputeBackend> makeVulkanComputeBackend();

#endif // COMPUTE_VULKAN_H
