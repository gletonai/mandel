// copyright by letonga 2015

#include "compute_backend.h"

#if defined(MANDEL_HAVE_VULKAN_COMPUTE)
std::unique_ptr<ComputeBackend> makeVulkanComputeBackend();
#endif

#if defined(MANDEL_HAVE_CUDA)
std::unique_ptr<ComputeBackend> makeCudaComputeBackend();
#endif

#if defined(MANDEL_HAVE_OPENMP)
std::unique_ptr<ComputeBackend> makeCpuComputeBackend();
#endif

std::unique_ptr<ComputeBackend> createCudaComputeBackend() {
#if defined(MANDEL_HAVE_CUDA)
    return makeCudaComputeBackend();
#else
    return nullptr;
#endif
}

std::unique_ptr<ComputeBackend> createVulkanComputeBackend() {
#if defined(MANDEL_HAVE_VULKAN_COMPUTE)
    return makeVulkanComputeBackend();
#else
    return nullptr;
#endif
}

std::unique_ptr<ComputeBackend> createCpuComputeBackend() {
#if defined(MANDEL_HAVE_OPENMP)
    return makeCpuComputeBackend();
#else
    return nullptr;
#endif
}

int computeBackendCount() {
    int count = 0;
#if defined(MANDEL_HAVE_CUDA)
    ++count;
#endif
#if defined(MANDEL_HAVE_VULKAN_COMPUTE)
    ++count;
#endif
#if defined(MANDEL_HAVE_OPENMP)
    ++count;
#endif
    return count;
}
