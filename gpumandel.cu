// copyright by letonga 2015

#ifdef WIN32
	#define NOMINMAX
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
//#include <surface_functions.hpp>
#include <thrust/complex.h>

cudaEvent_t g_begin = NULL;
cudaEvent_t g_end = NULL;
cudaGraphicsResource_t g_tex = NULL;
surface<void, cudaSurfaceType2D> g_surf;
cudaPitchedPtr g_fractal = make_cudaPitchedPtr(NULL, 0, 0, 0);
unsigned int *g_maxHit = NULL;
dim3 g_dimBlock(24,16);
dim3 g_dimTex(0,0);

template<class T> struct MandelPoint {
	thrust::complex<T> z;
	unsigned int iterations;
	unsigned int pathIterations;
	unsigned int hits;
};

template bool runMandelbrot<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runMandelbrot<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runJulia<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runJulia<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runBuddha<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runBuddha<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runAntiBuddha<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runAntiBuddha<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);
template bool runLogisticMap<float>(unsigned w, unsigned h, const std::complex<float>& z0, const std::complex<float>& c0, float zoom, unsigned n, unsigned N, float *utime);
template bool runLogisticMap<double>(unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>& c0, double zoom, unsigned n, unsigned N, float *utime);

template<class T> __global__ void paintKernel(cudaPitchedPtr mandel, const unsigned N) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	float i = p->iterations / float(N);
	float4 c = make_float4(.3f*i, i, .7f*i, 1.0f);
	surf2Dwrite(c, g_surf, x*sizeof(c), y);
}

template<class T> __global__ void mandelbrotKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	thrust::complex<T> z(i==0 ? z0 : p->z);
	if (i == 0 || i == p->iterations) {
		for(;;) {
			if (i >= N || abs(z) > T(2.0)) {
				p->iterations = i;
				p->z = z;
				break;
			}
			z = z*z + c;
			++i;
		}
	}
}

template<class T> __global__ void juliaKernel(cudaPitchedPtr julia, const thrust::complex<T> z0, const thrust::complex<T> c, const T d, unsigned i, const unsigned N) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(julia.ptr)+x*sizeof(MandelPoint<T>)+y*julia.pitch);
	thrust::complex<T> z = (i==0 ? thrust::complex<T>(z0.real() + x*d, z0.imag() + y*d) : p->z);
	if (i == 0 || i == p->iterations) {
		for(;;) {
			if (i >= N || abs(z) > T(2.0)) {
				p->iterations = i;
				p->z = z;
				break;
			}
			z = z*z + c;
			++i;
		}
	}
}

template<class T> __global__ void buddhaCalcKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	thrust::complex<T> z(i == 0 ? z0 : p->z);
	if (i == 0) p->pathIterations = 0;
	if (p->iterations < N && i == p->pathIterations) {
		for(;;) {
			if (i >= N) {
				p->pathIterations = i;
				p->z = z;
				break;
			}
			x = static_cast<unsigned int>((z.real()-c0.real())/d);
			y = static_cast<unsigned int>((z.imag()-c0.imag())/d);
			if (x < mandel.xsize && y < mandel.ysize) {
				MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
				atomicAdd(&(pt->hits),1);
			}
			z = z*z + c;
			++i;
		}
	}
}

template<class T> __global__ void antiBuddhaCalcKernel(cudaPitchedPtr mandel, const thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, c0.imag() + y*d);
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	thrust::complex<T> z(i == 0 ? z0 : p->z);
	if (i == 0) p->pathIterations = 0;
	if (p->iterations == N && i == p->pathIterations) {
		for(;;) {
			if (i >= N) {
				p->pathIterations = i;
				p->z = z;
				break;
			}
			x = static_cast<unsigned int>((z.real()-c0.real())/d);
			y = static_cast<unsigned int>((z.imag()-c0.imag())/d);
			if (x < mandel.xsize && y < mandel.ysize) {
				MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
				atomicAdd(&(pt->hits),1);
			}
			z = z*z + c;
			++i;
		}
	}
}

template<class T> __global__ void logisticMapCalcKernel(cudaPitchedPtr mandel, thrust::complex<T> z0, const thrust::complex<T> c0, const T d, unsigned i, const unsigned N) {
	unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const thrust::complex<T> c(c0.real() + x*d, T(0.0));
	MandelPoint<T> *p = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	thrust::complex<T> z(i == 0 ? z0 : p->z);
	if (i == 0) p->pathIterations = 0;
	if (p->iterations < N && i == p->pathIterations) {
		for(;;) {
			if (i >= N) {
				p->pathIterations = i;
				p->z = z;
				break;
			}
			x = static_cast<unsigned int>((c.real()-c0.real())/d);
			y = static_cast<unsigned int>((z.real()-c0.imag())/d);
			if (x < mandel.xsize && y < mandel.ysize) {
				MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
				atomicAdd(&(pt->hits),1);
			}
			z = z*z + c;
			++i;
		}
	}
}

template<class T> __global__ void clearHitsKernel(cudaPitchedPtr mandel) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	pt->hits = 0;
}

template<class T> __global__ void calculateMaxHitKernel(cudaPitchedPtr mandel, unsigned int *maxHit) {
	extern __shared__ unsigned int sm[];
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int tid = threadIdx.x + blockDim.x * threadIdx.y;
	
	if (x == 0 && y == 0) *maxHit = 0;
	MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	sm[tid] = pt->hits;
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

template<class T> __global__ void buddhaPaintKernel(cudaPitchedPtr mandel, unsigned int N, const unsigned int *maxIter) {
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	MandelPoint<T> *pt = reinterpret_cast<MandelPoint<T>*>(reinterpret_cast<char*>(mandel.ptr)+x*sizeof(MandelPoint<T>)+y*mandel.pitch);
	float i = N*pt->hits / float(*maxIter);
	float4 c = make_float4(.3f*i, i, .7f*i, 1.0f);
	surf2Dwrite(c, g_surf, x*sizeof(c), y);
}

template<class T> bool runMandelbrot(unsigned w, unsigned h, const std::complex<T>& Z0, const std::complex<T>& C0, T zoom, unsigned n, unsigned N, float *utime) {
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
					const unsigned D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> z0(Z0.real(), Z0.imag());
					const thrust::complex<T> c0(C0.real()-T(.5)*w*zoom/D, C0.imag()-T(.5)*h*zoom/D);
					const T d = zoom/D;
					mandelbrotKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, z0, c0, d, n, N);
					paintKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, N);
				}
			}
			e = cudaGraphicsUnmapResources(1, &g_tex, 0);
		} else {
			std::cerr << "CUDA ERROR: " << cudaGetErrorString(e) << std::endl;
		}
		if (utime && g_begin && g_end) {
			cudaEventRecord(g_end);
			cudaEventSynchronize(g_end);
			cudaEventElapsedTime(utime, g_begin, g_end);
		}
	}
	return res;
}

template<class T> bool runJulia(unsigned w, unsigned h, const std::complex<T>& Z0, const std::complex<T>& C0, T zoom, unsigned n, unsigned N, float *utime) {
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
					const unsigned D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> c0(C0.real(), C0.imag());
					const thrust::complex<T> z0(Z0.real()-T(.5)*w*zoom/D, Z0.imag()-T(.5)*h*zoom/D);
					const T d = zoom/D;
					juliaKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, z0, c0, d, n, N);
					paintKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, N);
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

template<class T> bool runBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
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
					const unsigned D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> _z0(z0.real(), z0.imag());
					const thrust::complex<T> _c0(c0.real()-T(.5)*w*zoom/D, c0.imag()-T(.5)*h*zoom/D);
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					if (n == 0) clearHitsKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal);
					mandelbrotKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, n, N);
					buddhaCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, 0, N);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					calculateMaxHitKernel<T><<<dimGrid, g_dimBlock, sharedMemSize>>>(g_fractal, g_maxHit);
					buddhaPaintKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, N, g_maxHit);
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

template<class T> bool runAntiBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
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
					const unsigned D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> _z0(z0.real(), z0.imag());
					const thrust::complex<T> _c0(c0.real()-T(.5)*w*zoom/D, c0.imag()-T(.5)*h*zoom/D);
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					if (n==0) clearHitsKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal);
					mandelbrotKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, n, N);
					antiBuddhaCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, 0, N);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					calculateMaxHitKernel<T><<<dimGrid, g_dimBlock, sharedMemSize>>>(g_fractal, g_maxHit);
					buddhaPaintKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, N, g_maxHit);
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

template<class T> bool runLogisticMap(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime) {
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
					const unsigned D = std::max(w,h);
					const dim3 dimGrid((w+g_dimBlock.x-1)/g_dimBlock.x, (h+g_dimBlock.y-1)/g_dimBlock.y);
					const thrust::complex<T> _z0(z0.real(), z0.imag());
					const thrust::complex<T> _c0(c0.real()-T(.5)*w*zoom/D, c0.imag()-T(.5)*h*zoom/D);
					const thrust::complex<T> _c1(c0.real()+T(.5)*w*zoom/D, c0.imag()+T(.5)*h*zoom/D);
					const T d = zoom/D;
					const dim3 size(w, h);
					if (n==0) clearHitsKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal);
					mandelbrotKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, n, N);
					logisticMapCalcKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, _z0, _c0, d, 0, N);
					size_t sharedMemSize = g_dimBlock.x*g_dimBlock.y*sizeof(unsigned int);
					calculateMaxHitKernel<T><<<dimGrid, g_dimBlock, sharedMemSize>>>(g_fractal, g_maxHit);
					buddhaPaintKernel<T><<<dimGrid, g_dimBlock>>>(g_fractal, N, g_maxHit);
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
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)clearHitsKernel<double>,"clearHitsKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)clearHitsKernel<float>,"clearHitsKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)calculateMaxHitKernel<double>,"calculateMaxHitKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)calculateMaxHitKernel<float>,"calculateMaxHitKernel<float>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaPaintKernel<double>,"buddhaPaintKernel<double>"));
	kernels.push_back(std::pair<KENREL_FUNC,const char*>((KENREL_FUNC)buddhaPaintKernel<float>,"buddhaPaintKernel<float>"));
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

unsigned registerTexture(unsigned& w, unsigned& h) {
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
		g_fractal.xsize = w;
		g_fractal.ysize = h;
		e = cudaMallocPitch(&g_fractal.ptr, &g_fractal.pitch, g_fractal.xsize*sizeof(MandelPoint<double>), g_fractal.ysize);
	}
	if (e != cudaSuccess) {
		unregisterTexture(t);
	}
	return static_cast<unsigned>(t);
}

void unregisterTexture(unsigned t) {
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
	if (g_maxHit) {
		cudaFree(g_maxHit);
		g_maxHit = NULL;
	}
	if (g_fractal.ptr) {
		cudaFree(g_fractal.ptr);
		g_fractal = make_cudaPitchedPtr(NULL, 0, 0, 0);
	}
	if (t) {
		GLuint _t = t;
		glDeleteTextures(1, &_t);
	}
}
