#pragma once
#ifndef RENDERER_H
#define RENDERER_H

#include <QWidget>
#include <complex>

class Renderer {
public:
    virtual ~Renderer() = default;
    virtual QWidget* widget() = 0;
    virtual bool initialize() = 0;
    virtual void resize(int width, int height) = 0;
    virtual void update() = 0;
    virtual void cleanup() = 0;
    virtual bool supportsCudaInterop() const = 0;
    virtual bool isReady() const { return true; }
    // Finish any deferred surface reallocation; true if the image changed.
    virtual bool refreshSurface() { return false; }
    virtual void setHudData(
        const std::complex<double>& z0,
        const std::complex<double>& c0,
        double zoom,
        double maxZoom,
        unsigned iter,
        unsigned maxIter,
        float frameTime,
        int widgetWidth,
        int widgetHeight,
        bool precise
    ) { (void)z0; (void)c0; (void)zoom; (void)maxZoom; (void)iter; (void)maxIter; (void)frameTime; (void)widgetWidth; (void)widgetHeight; (void)precise; }
    virtual void setShowHud(bool show) { (void)show; }
    // RGBA8 HUD pixels (top-down, tightly or strided rows) drawn as an overlay.
    virtual void setHudImage(const unsigned char* rgba, int width, int height, int pitch) {
        (void)rgba; (void)width; (void)height; (void)pitch;
    }
    virtual void* getVulkanImageView() const { return nullptr; }
    virtual void* getVulkanSampler() const { return nullptr; }
};

#endif
