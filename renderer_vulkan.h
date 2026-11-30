#pragma once
#ifndef RENDERER_VULKAN_H
#define RENDERER_VULKAN_H

#include "renderer.h"
#include <QVulkanWindow>
#include <QWidget>
#include <vulkan/vulkan.h>

class VulkanRendererImpl;

class QMouseEvent;
class QWheelEvent;
class QKeyEvent;

class VulkanWindow : public QVulkanWindow {
public:
    VulkanWindow();
    QVulkanWindowRenderer* createRenderer() override;
    void setRendererImpl(VulkanRendererImpl* impl) { m_rendererImpl = impl; }
    VulkanRendererImpl* rendererImpl() const { return m_rendererImpl; }

    // Input events land on this QWindow; forward them to the owning widget.
    void setEventTarget(QWidget* target) { m_eventTarget = target; }
    QWidget* eventTarget() const { return m_eventTarget; }

protected:
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;

private:
    VulkanRendererImpl* m_rendererImpl = nullptr;
    QWidget* m_eventTarget = nullptr;
};

class VulkanRenderer : public Renderer {
public:
    explicit VulkanRenderer(QWidget* parent);
    ~VulkanRenderer();

    QWidget* widget() override;
    bool initialize() override;
    void resize(int width, int height) override;
    void update() override;
    void cleanup() override;
    bool isReady() const override;
    bool refreshSurface() override;
    void setShowHud(bool show) override;
    void setHudImage(const unsigned char* rgba, int width, int height, int pitch) override;
    void* getVulkanImageView() const override;
    void* getVulkanSampler() const override;

    ComputeBackend* computeBackend() const override;
    ComputeApi computeApi() const override;
    bool selectComputeApi(ComputeApi api) override;
    bool computeBusy() const override;
    bool computeSupportsDouble() const override;
    bool computeSurfaceSize(unsigned& width, unsigned& height) const override;

private:
    QWidget* m_parent;
    VulkanWindow* m_window;
    QWidget* m_container;
    QVulkanInstance* m_instance;
    VulkanRendererImpl* m_rendererImpl;

    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physDevice = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
};

#endif