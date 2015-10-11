// copyright by letonga 2015

#ifdef WIN32
    #include <Windows.h>
	#ifndef GL_RGBA32F
		#define GL_RGBA32F 0x8814
	#endif
#endif
#include "gpumandel.h"
#include <algorithm>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <surface_functions.hpp>
#include <thrust/complex.h>

cudaEvent_t g_begin = NULL;
cudaEvent_t g_end = NULL;
cudaGraphicsResource_t g_tex = NULL;
surface<void, cudaSurfaceType2D> g_surf;
cudaPitchedPtr g_hits = make_cudaPitchedPtr(NULL, 0, 0, 0);
unsigned int *g_maxHit = NULL;
dim3 g_dimBlock(24,16);
dim3 g_dimTex(0,0);

template bool runMandelbrot<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runMandelbrot<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);
template bool runJulia<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runJulia<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);
template bool runBuddha<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runBuddha<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);
template bool runAntiBuddha<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runAntiBuddha<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);
template bool runLogisticMap<float>(GLuint w, GLuint h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned iter, float *utime);
template bool runLogisticMap<double>(GLuint w, GLuint h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned iter, float *utime);

__device__ void paintPoint(const int x, const int y, float i) {
	float4 p = make_float4(2.0f*i, i, 5.0f*i, 1.0f);
	surf2Dwrite(p, g_surf, x*sizeof(p), y);
}

template<class T> __global__ void mandelbrotKernel(thrust::complex<T> z, const thrust::complex<T> c0, const T d, const unsigned N) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	unsigned i = 0;
	while (i < N && abs(z) < T(2.0)) {
		z = z*z + c;
		++i;
	}
	paintPoint(x, y, (float)i/float(N));
}

template<class T> __global__ void juliaKernel(const thrust::complex<T> z0, thrust::complex<T> c, const T d, const unsigned N) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	thrust::complex<T> z(z0.real() + x*d, z0.imag() + y*d);
	unsigned i = 0;
	while (i < N && abs(z) < T(2.0)) {
		z = z*z + c;
		++i;
	}
	paintPoint(x, y, (float)i/float(N));
}

template<class T> __global__ void buddhaCalcKernel(cudaPitchedPtr hits, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	thrust::complex<T> z(z0);
	unsigned i = 0;
	while (i < N && abs(z) < T(2.0)) {
		z = z*z + c;
		++i;
	}
	if (i < N) {
		i = 0;
		z = z0;
		while (i < N && abs(z) < T(2.0)) {
			z = z*z + c;
			x = static_cast<unsigned int>((z.real()-c0.real())/d);
			y = static_cast<unsigned int>((z.imag()-c0.imag())/d);
			if (x < hits.xsize && y < hits.ysize) {
				unsigned *p = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
				atomicAdd(p, 1);
			}
			++i;
		}
	}
}

template<class T> __global__ void antiBuddhaCalcKernel(cudaPitchedPtr hits, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	thrust::complex<T> z(z0);
	unsigned i = 0;
	while (i < N && abs(z) < T(2.0)) {
		z = z*z + c;
		++i;
	}
	if (i == N) {
		i = 0;
		z = z0;
		while (i < N && abs(z) < T(2.0)) {
			z = z*z + c;
			x = static_cast<unsigned int>((z.real()-c0.real())/d);
			y = static_cast<unsigned int>((z.imag()-c0.imag())/d);
			if (x < hits.xsize && y < hits.ysize) {
				unsigned *p = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
				atomicAdd(p, 1);
			}
			++i;
		}
	}
}

template<class T> __global__ void logisticMapCalcKernel(cudaPitchedPtr hits, thrust::complex<T> z, const thrust::complex<T> c0, const T d, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, T(0.0));
	unsigned i = 0;
	while (i < N && abs(z) < T(2.0)) {
		z = z*z + c;
		x = static_cast<unsigned int>((c.real()-c0.real())/d);
		y = static_cast<unsigned int>((z.real()-c0.imag())/d);
		if (x < hits.xsize && y < hits.ysize) {
			unsigned *p = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
			atomicAdd(p, 1);
		}
		++i;
	}
}

__global__ void buddhaClearKernel(cudaPitchedPtr hits) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned *p = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
	*p = 0;
}

__global__ void buddhaPathFreqKernel(cudaPitchedPtr hits, unsigned int *maxHit) {
	extern __shared__ unsigned int sm[];
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int tid = threadIdx.x + blockDim.x * threadIdx.y;
	
	if (x == 0 && y == 0) *maxHit = 0;
	sm[tid] = *reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
	__syncthreads();
	
	unsigned dx = blockDim.x/2;
	while (threadIdx.x < dx) {
		sm[tid] = umax(sm[tid], sm[tid+dx]);
		__syncthreads();
		dx /= 2;
	}
	__syncthreads();
	
	unsigned dy = blockDim.y/2;
	while (threadIdx.y < dy) {
		sm[tid] = umax(sm[tid], sm[tid+blockDim.x*dy]);
		__syncthreads();
		dy /= 2;
	}
	if (tid == 0) atomicMax(maxHit, sm[tid]);
}

__global__ void buddhaPaintKernel(cudaPitchedPtr hits, unsigned int N, const unsigned int *maxIter) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned *i = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hits.ptr)+x*sizeof(unsigned)+y*hits.pitch);
	paintPoint(x, y, float(N)*(*i)/float(*maxIter));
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
					const T d = zoom/D;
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
					const T d = zoom/D;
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

template<class T> bool runBuddha(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime) {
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
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					buddhaClearKernel<<<dimGrid, g_dimBlock>>>(g_hits);
					buddhaCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_hits, _z0, _c0, d, iter);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					buddhaPathFreqKernel<<<dimGrid, g_dimBlock, sharedMemSize>>>(g_hits, g_maxHit);
					buddhaPaintKernel<<<dimGrid, g_dimBlock>>>(g_hits, iter, g_maxHit);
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

template<class T> bool runAntiBuddha(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime) {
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
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					buddhaClearKernel<<<dimGrid, g_dimBlock>>>(g_hits);
					antiBuddhaCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_hits, _z0, _c0, d, iter);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					buddhaPathFreqKernel<<<dimGrid, g_dimBlock, sharedMemSize>>>(g_hits, g_maxHit);
					buddhaPaintKernel<<<dimGrid, g_dimBlock>>>(g_hits, iter, g_maxHit);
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

template<class T> bool runLogisticMap(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime) {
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
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					buddhaClearKernel<<<dimGrid, g_dimBlock>>>(g_hits);
					logisticMapCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_hits, _z0, _c0, d, iter);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					buddhaPathFreqKernel<<<dimGrid, g_dimBlock, sharedMemSize>>>(g_hits, g_maxHit);
					buddhaPaintKernel<<<dimGrid, g_dimBlock>>>(g_hits, iter, g_maxHit);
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

#ifdef WIN32
	typedef void (__cdecl *KENREL_FUNC)();
#else
	typedef const void *KENREL_FUNC;
#endif

void listDevices() {
	int device = 0;
	cudaDeviceProp prop;
	cudaGetDevice(&device);
	cudaGetDeviceProperties(&prop, device);
	std::vector<std::pair<KENREL_FUNC,const char*> > kernels;
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)mandelbrotKernel<double>,"mandelbrotKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)mandelbrotKernel<float>,"mandelbrotKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)juliaKernel<double>,"juliaKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)juliaKernel<float>,"juliaKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaCalcKernel<double>,"buddhaCalcKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaCalcKernel<float>,"buddhaCalcKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)antiBuddhaCalcKernel<double>,"antiBuddhaCalcKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)antiBuddhaCalcKernel<float>,"antiBuddhaCalcKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)logisticMapCalcKernel<double>,"logisticMapCalcKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)logisticMapCalcKernel<float>,"logisticMapCalcKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaClearKernel,"buddhaClearKernel"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaPathFreqKernel,"buddhaPathFreqKernel"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaPaintKernel,"buddhaPaintKernel"));
	for (std::vector<std::pair<KENREL_FUNC,const char*> >::const_iterator k = kernels.begin(); k != kernels.end(); ++k) {
		int numBlocks = 0;
		int blockSize = g_dimBlock.x*g_dimBlock.y;
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks,k->first,blockSize,0);
		int activeWarps = numBlocks * blockSize / prop.warpSize;
		int maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
		float occupancy = (float)activeWarps/(float)maxWarps;
		std::cout << "Occupancy of " << k->second << " : " << occupancy*100 << "%" << std::endl;
	}
}

GLuint registerTexture(GLuint& w, GLuint& h) {
	GLuint t = 0;
 	w = ((w+g_dimBlock.x-1)/g_dimBlock.x)*g_dimBlock.x;
 	h = ((h+g_dimBlock.y-1)/g_dimBlock.y)*g_dimBlock.y;
	g_dimTex.x = w;
	g_dimTex.y = h;
	glEnable(GL_TEXTURE_2D);
	glGenTextures(1, &t);
	glBindTexture(GL_TEXTURE_2D, t);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, NULL);
	glBindTexture(GL_TEXTURE_2D, 0);
	cudaError_t e = cudaSuccess;
	if (e == cudaSuccess) e = cudaGraphicsGLRegisterImage(&g_tex, t, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsSurfaceLoadStore);
	if (e == cudaSuccess) e = cudaEventCreate(&g_begin);
	if (e == cudaSuccess) e = cudaEventCreate(&g_end);
	if (e == cudaSuccess) e = cudaMalloc(&g_maxHit, sizeof(unsigned));
	if (e == cudaSuccess) {
		g_hits.xsize = w;
		g_hits.ysize = h;
		e = cudaMallocPitch(&g_hits.ptr, &g_hits.pitch, g_hits.xsize*sizeof(unsigned), g_hits.ysize);
	}
	if (e != cudaSuccess) {
		g_hits = make_cudaPitchedPtr(NULL, 0, 0, 0);
		if (g_maxHit) {
			cudaFree(g_maxHit);
			g_maxHit = NULL;
		}
		if (g_tex) {
			cudaGraphicsUnregisterResource(g_tex);
			g_tex = NULL;
		}
		if (g_begin) {
			cudaEventDestroy(g_begin);
			g_begin = NULL;
		}
		if (g_end) {
			cudaEventDestroy(g_end);
			g_end = NULL;
		}
		glDeleteTextures(1, &t);
		t = 0;
	}
	return t;
}

void unregisterTexture(GLuint t) {
	cudaGraphicsUnregisterResource(g_tex);
	g_tex = NULL;
	cudaEventDestroy(g_begin);
	g_begin = NULL;
	cudaEventDestroy(g_end);
	g_end = NULL;
	cudaFree(g_maxHit);
	g_maxHit = NULL;
	cudaFree(g_hits.ptr);
	g_hits = make_cudaPitchedPtr(NULL, 0, 0, 0);
	glDeleteTextures(1, &t);
}
