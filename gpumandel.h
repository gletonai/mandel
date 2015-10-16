// copyright by letonga 2015

#pragma once
#ifndef GPU_MANDEL_H
#define GPU_MANDEL_H

#ifdef WIN32
        #define NOMINMAX
        #include <Windows.h>
#endif
#include <GL/gl.h>
#include <complex>

GLuint registerTexture(GLuint& w, GLuint& h);
void unregisterTexture(GLuint t);
template<class T> bool runMandelbrot(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime);
template<class T> bool runJulia(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime);
template<class T> bool runBuddha(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime);
template<class T> bool runAntiBuddha(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime);
template<class T> bool runLogisticMap(GLuint w, GLuint h, const std::complex<T>& z0, const std::complex<T>& c0, T zoom, unsigned iter, float *utime);
void listDevices();

#endif //GPU_MANDEL_H
