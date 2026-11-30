#pragma once
#ifndef GPU_MANDEL_H
#define GPU_MANDEL_H

// copyright by letonga 2015

#include <complex>
#include <cstdint>

// Vulkan interop
bool registerVulkanImage(void* device, void* physicalDevice, void* queue, uint32_t queueFamily, unsigned& w, unsigned& h);
void unregisterVulkanImage();
void* getVulkanImage();
void* getVulkanImageView();
void* getVulkanSampler();
// Dimensions of the image shared with Vulkan (0,0 when not registered).
bool getVulkanImageSize(unsigned& w, unsigned& h);
// True while a previously launched (asynchronous) render is still running.
bool vulkanRenderBusy();

// Diagnostics: append a line to $MANDEL_DEBUG_LOG when set.
void mandelLog(const char* fmt, ...);
// Copy the CUDA-written image to a binary PPM file.
bool dumpVulkanImageToPpm(const char* path);

template<class T> bool runMandelbrot(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runJulia(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runAntiBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runLogisticMap(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
void listDevices();

#endif //GPU_MANDEL_H
