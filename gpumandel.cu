// copyright by letonga 2015

#include "gpumandel.h"
#include <iostream>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <surface_functions.hpp>
#include <thrust/complex.h>

cudaEvent_t g_begin = NULL;
cudaEvent_t g_end = NULL;
cudaGraphicsResource_t g_tex = NULL;
surface<void, cudaSurfaceType2D> g_surf;
dim3 g_dimBlock(24,16);
dim3 g_dimTex;

template bool runMandelbrot<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runMandelbrot<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);
template bool runJulia<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runJulia<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);

template<class T> __global__ void mandelbrotKernel(const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, const unsigned N) {
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	thrust::complex<T> z(z0);
	int i = 0;
	while (i < N && abs(z) < 2.0f) {
		z = z*z + c;
		++i;
	}
	float4 p = make_float4(.5f*(float)i/float(N),.65f*(float)i/float(N),.25f*(float)i/float(N),1.0f);
	surf2Dwrite(p, g_surf, x*sizeof(p), y);
}

template<class T> bool runMandelbrot(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime) {
	bool res = false;
	if (w && h) {
		if (utime && g_begin) {
			cudaEventRecord(g_begin);
		}
		cudaError_t e = cudaGraphicsMapResources(1, &g_tex, 0);
		if (e == cudaSuccess) {
			cudaArray_t arr = NULL;
			e = cudaGraphicsSubResourceGetMappedArray(&arr, g_tex, 0, 0);
			if (e == cudaSuccess) {
				e = cudaBindSurfaceToArray(g_surf, arr);
				if (e == cudaSuccess) {
					const GLuint D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> _z0(z0.real(), z0.imag());
					const thrust::complex<T> _c0(c0.real()-T(.5)*w*zoom/D, c0.imag()-T(.5)*h*zoom/D);
					const float d = zoom/D;
					mandelbrotKernel<T><<<dimGrid, g_dimBlock>>>(_z0, _c0, d, iter);
				}
			}
			e = cudaGraphicsUnmapResources(1, &g_tex, 0);
		}
		if (utime && g_begin && g_end) {
			cudaEventRecord(g_end);
			cudaEventSynchronize(g_end);
			cudaEventElapsedTime(utime, g_begin, g_end);
		}
	}
	return res;
}

template<class T> __global__ void juliaKernel(const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, const unsigned N) {
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0);
	thrust::complex<T> z(z0.real() + x*d, z0.imag() + y*d);
	int i = 0;
	while (i < N && abs(z) < 2.0f) {
		z = z*z + c;
		++i;
	}
	float4 p = make_float4(.5f*(float)i/float(N),.65f*(float)i/float(N),.25f*(float)i/float(N),1.0f);
	surf2Dwrite(p, g_surf, x*sizeof(p), y);
}

template<class T> bool runJulia(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime) {
	bool res = false;
	if (w && h) {
		if (utime && g_begin) {
			cudaEventRecord(g_begin);
		}
		cudaError_t e = cudaGraphicsMapResources(1, &g_tex, 0);
		if (e == cudaSuccess) {
			cudaArray_t arr = NULL;
			e = cudaGraphicsSubResourceGetMappedArray(&arr, g_tex, 0, 0);
			if (e == cudaSuccess) {
				e = cudaBindSurfaceToArray(g_surf, arr);
				if (e == cudaSuccess) {
					const GLuint D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> _c0(c0.real(), c0.imag());
					const thrust::complex<T> _z0(z0.real()-T(.5)*w*zoom/D, z0.imag()-T(.5)*h*zoom/D);
					const float d = zoom/D;
					juliaKernel<T><<<dimGrid, g_dimBlock>>>(_z0, _c0, d, iter);
				}
			}
			e = cudaGraphicsUnmapResources(1, &g_tex, 0);
		}
		if (utime && g_begin && g_end) {
			cudaEventRecord(g_end);
			cudaEventSynchronize(g_end);
			cudaEventElapsedTime(utime, g_begin, g_end);
		}
	}
	return res;
}

void listDevices() {
	int device = 0;
	cudaDeviceProp prop;
	cudaGetDevice(&device);
	cudaGetDeviceProperties(&prop, device);
	int numBlocks = 0;
	int blockSize = g_dimBlock.x*g_dimBlock.y;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks,mandelbrotKernel<double>,blockSize,0);
	int activeWarps = numBlocks * blockSize / prop.warpSize;
	int maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
	float occupancy = (float)activeWarps/(float)maxWarps;
	std::cout << "Occupancy<double>: " << occupancy*100 << "%" << std::endl;
	numBlocks = 0;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks,mandelbrotKernel<float>,blockSize,0);
	activeWarps = numBlocks * blockSize / prop.warpSize;
	maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
	occupancy = (float)activeWarps/(float)maxWarps;
	std::cout << "Occupancy<float>: " << occupancy*100 << "%" << std::endl;
}

GLuint registerTexture(GLuint& w, GLuint& h) {
	GLuint t = 0;
 	w = ((w+g_dimBlock.x-1)/g_dimBlock.x)*g_dimBlock.x;
 	h = ((h+g_dimBlock.y-1)/g_dimBlock.y)*g_dimBlock.y;
	glEnable(GL_TEXTURE_2D);
	glGenTextures(1, &t);
	glBindTexture(GL_TEXTURE_2D, t);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, NULL);
	glBindTexture(GL_TEXTURE_2D, 0);
	cudaError_t e = cudaGraphicsGLRegisterImage(&g_tex, t, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore);
	if (e == cudaSuccess) {
		g_dimTex.x = w;
		g_dimTex.y = h;
		cudaEventCreate(&g_begin);
		cudaEventCreate(&g_end);
	} else {
		glDeleteTextures(1, &t);
		t = 0;
		g_dimTex.x = 0;
		g_dimTex.y = 0;
	}
	return t;
}

void unregisterTexture(GLuint t) {
	cudaGraphicsUnregisterResource(g_tex);
	cudaEventDestroy(g_begin);
	cudaEventDestroy(g_end);
	g_tex = NULL;
	g_begin = NULL;
	g_end = NULL;
	glDeleteTextures(1, &t);
}
