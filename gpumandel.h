#pragma once
#ifndef GPU_MANDEL_H
#define GPU_MANDEL_H

// copyright by letonga 2015

#include <complex>

unsigned registerTexture(unsigned& w, unsigned& h);
void unregisterTexture(unsigned t);
template<class T> bool runMandelbrot(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runJulia(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runAntiBuddha(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
template<class T> bool runLogisticMap(unsigned w, unsigned h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned n, unsigned N, float *utime);
void listDevices();

#endif //GPU_MANDEL_H
