#pragma once
#ifndef GPU_MANDEL_H
#define GPU_MANDEL_H

// copyright by letonga 2015

#include <complex>
#include <cstdint>

// Vulkan interop. The image and its exportable allocation are created and
// owned by the renderer; CUDA only imports them (OPAQUE_FD) and keeps its own
// import, surface object and work buffers.
bool registerVulkanImage(void* device, void* queue, uint32_t queueFamily,
                         void* image, void* memory, unsigned long long allocationSize,
                         unsigned w, unsigned h);
void unregisterVulkanImage();
// True while a previously launched (asynchronous) render is still running.
bool vulkanRenderBusy();

#include "mandel_log.h"

// Copy the CUDA-written image to a binary PPM file.
bool dumpVulkanImageToPpm(const char* path);

template<class T> bool runMandelbrot(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runJulia(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, unsigned samplesPerPixel, float *utime);
template<class T> bool runAntiBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, unsigned samplesPerPixel, float *utime);
template<class T> bool runLogisticMap(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
void listDevices();

#endif //GPU_MANDEL_H
