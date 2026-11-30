// copyright by letonga 2015

#include "renderer_vulkan.h"
#include "backend_probe.h"
#include "compute_backend.h"
#include "mandel_log.h"
#if defined(MANDEL_HAVE_CUDA)
#include "gpumandel.h"
#endif
#include "fullscreen.vert.spv.h"
#include "fullscreen.frag.spv.h"
#include "hud.frag.spv.h"
#include <QVulkanDeviceFunctions>
#include <QVulkanFunctions>
#include <vulkan/vulkan.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <QCoreApplication>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QWheelEvent>

static std::vector<uint32_t> loadShader(const unsigned char* data, unsigned int size) {
    std::vector<uint32_t> code(size / sizeof(uint32_t));
    std::memcpy(code.data(), data, code.size() * sizeof(uint32_t));
    return code;
}

class VulkanRendererImpl : public QVulkanWindowRenderer {
public:
    explicit VulkanRendererImpl(VulkanWindow* window)
        : m_window(window)
        , m_api(preferredComputeApi())
    {}

    void initResources() override;
    void initSwapChainResources() override;
    void releaseSwapChainResources() override;
    void releaseResources() override;

    void startNextFrame() override;

    VkPipeline pipeline() const { return m_pipeline; }
    VkPipelineLayout pipelineLayout() const { return m_pipelineLayout; }
    VkDescriptorSetLayout descriptorSetLayout() const { return m_descSetLayout; }
    VkDescriptorSet descriptorSet() const { return m_descSet; }
    VkSampler sampler() const { return m_sampler; }

    void setImageView(VkImageView view) { m_imageView = view; }
    void setSampler(VkSampler sampler) { m_sampler = sampler; }

    // Complete a deferred image reallocation once the GPU is idle.
    bool finishPendingInterop();

    // Compute backend selected for this device (CUDA or Vulkan compute).
    ComputeBackend* backend() const { return m_backend.get(); }
    ComputeApi computeApi() const { return m_api; }
    bool selectComputeApi(ComputeApi api);
    bool computeSupportsDouble() const;
    bool computeBusy() const;
    bool surfaceSize(unsigned& width, unsigned& height) const;
    bool surfaceReady() const { return m_imageView != VK_NULL_HANDLE; }

    // HUD overlay, independent of the CUDA render.
    void setHudImage(const unsigned char* rgba, int width, int height, int pitch);
    void setHudVisible(bool visible) { m_hudVisible = visible; }

private:
    VulkanWindow* m_window;
    VkPipeline m_pipeline = VK_NULL_HANDLE;
    VkPipeline m_hudPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSet m_descSet = VK_NULL_HANDLE;
    VkDescriptorSet m_hudDescSet = VK_NULL_HANDLE;
    VkImageView m_imageView = VK_NULL_HANDLE;
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkShaderModule m_vertShader = VK_NULL_HANDLE;
    VkShaderModule m_fragShader = VK_NULL_HANDLE;
    VkShaderModule m_hudFragShader = VK_NULL_HANDLE;
    VkImage m_image = VK_NULL_HANDLE;
    bool m_layoutInitialized = false;
    bool m_pendingInterop = false;
    unsigned m_imageWidth = 0;
    unsigned m_imageHeight = 0;

    // HUD overlay state.
    VkImage m_hudImage = VK_NULL_HANDLE;
    VkDeviceMemory m_hudMemory = VK_NULL_HANDLE;
    VkImageView m_hudImageView = VK_NULL_HANDLE;
    VkSampler m_hudSampler = VK_NULL_HANDLE;
    void* m_hudMapped = nullptr;
    size_t m_hudRowPitch = 0;
    int m_hudTexW = 0;
    int m_hudTexH = 0;
    bool m_hudLayoutReady = false;
    bool m_hudDirty = false;
    bool m_hudVisible = true;
    std::vector<unsigned char> m_hudPixels;
    int m_hudPixelW = 0;
    int m_hudPixelH = 0;

    VkShaderModule createShaderModule(const std::vector<uint32_t>& code);
    bool registerComputeSurface();
    bool ensureBackend();
    bool createBackend(ComputeApi api);

    std::unique_ptr<ComputeBackend> m_backend;
    ComputeApi m_api = ComputeApi::Vulkan;
    void createDescriptorSetLayout();
    void createDescriptorPool();
    void createDescriptorSet();
    void createPipelineLayout();
    void createPipeline();
    void ensureHudTexture(int w, int h);
    void updateHudDescriptor();
    void destroyHudTexture();
    void destroyPipeline();
    void destroyDescriptorPool();
    void destroyDescriptorResources();

    // Qt compiles with VK_NO_PROTOTYPES, so all entry points must be
    // resolved through the instance's dispatch table.
    QVulkanDeviceFunctions* funcs() {
        return m_window->vulkanInstance()->deviceFunctions(m_window->device());
    }
};

VulkanWindow::VulkanWindow() {}

void VulkanWindow::mousePressEvent(QMouseEvent* event) {
    mandelLog("input: press button=%d pos=%d,%d target=%p", (int)event->button(),
              (int)event->position().x(), (int)event->position().y(), (void*)m_eventTarget);
    if (m_eventTarget) QCoreApplication::sendEvent(m_eventTarget, event);
    else QVulkanWindow::mousePressEvent(event);
}

void VulkanWindow::mouseMoveEvent(QMouseEvent* event) {
    if (m_eventTarget) QCoreApplication::sendEvent(m_eventTarget, event);
    else QVulkanWindow::mouseMoveEvent(event);
}

void VulkanWindow::mouseReleaseEvent(QMouseEvent* event) {
    if (m_eventTarget) QCoreApplication::sendEvent(m_eventTarget, event);
    else QVulkanWindow::mouseReleaseEvent(event);
}

void VulkanWindow::mouseDoubleClickEvent(QMouseEvent* event) {
    mandelLog("input: doubleclick button=%d target=%p", (int)event->button(), (void*)m_eventTarget);
    if (m_eventTarget) QCoreApplication::sendEvent(m_eventTarget, event);
    else QVulkanWindow::mouseDoubleClickEvent(event);
}

void VulkanWindow::wheelEvent(QWheelEvent* event) {
    mandelLog("input: wheel delta=%d target=%p", event->angleDelta().y(), (void*)m_eventTarget);
    if (m_eventTarget) QCoreApplication::sendEvent(m_eventTarget, event);
    else QVulkanWindow::wheelEvent(event);
}

void VulkanWindow::keyPressEvent(QKeyEvent* event) {
    // The main window owns the F11/accelerator handling; it lives in another
    // QWindow, so hand the event over.
    if (m_eventTarget && m_eventTarget->window())
        QCoreApplication::sendEvent(m_eventTarget->window(), event);
    else
        QVulkanWindow::keyPressEvent(event);
}

void VulkanWindow::keyReleaseEvent(QKeyEvent* event) {
    if (m_eventTarget && m_eventTarget->window())
        QCoreApplication::sendEvent(m_eventTarget->window(), event);
    else
        QVulkanWindow::keyReleaseEvent(event);
}

QVulkanWindowRenderer* VulkanWindow::createRenderer() {
    auto* impl = new VulkanRendererImpl(this);
    m_rendererImpl = impl;
    return impl;
}

void VulkanRendererImpl::initResources() {
    createDescriptorSetLayout();
    createPipelineLayout();
}

void VulkanRendererImpl::initSwapChainResources() {
    // Recreated per swapchain; the pipeline is tied to the render pass.
    destroyPipeline();
    createPipeline();

    if (computeBusy()) {
        // A render is still running on the old image. Keep it (the window
        // just shows it stretched) and reallocate once the GPU is idle, so the
        // GUI thread never waits for the render.
        m_pendingInterop = true;
        mandelLog("vulkan: swapchain=%dx%d, deferring image reallocation",
                  m_window->swapChainImageSize().width(), m_window->swapChainImageSize().height());
    } else {
        registerComputeSurface();
        m_pendingInterop = false;
    }

    // The new image is empty and has a fresh accumulation buffer; restart.
    if (m_window->eventTarget()) {
        QMetaObject::invokeMethod(m_window->eventTarget(), "restartRender", Qt::QueuedConnection);
    }
}

bool VulkanRendererImpl::finishPendingInterop() {
    if (!m_pendingInterop || computeBusy())
        return false;
    m_pendingInterop = false;
    registerComputeSurface();
    return true;
}

bool VulkanRendererImpl::createBackend(ComputeApi api) {
    std::unique_ptr<ComputeBackend> backend;
    if (api == ComputeApi::Cuda)
        backend = createCudaComputeBackend();
    else
        backend = createVulkanComputeBackend();
    if (!backend || !backend->supported())
        return false;

    VkDevice dev = m_window->device();
    if (!dev)
        return false;

    const BackendProbe& probe = probeComputeBackends();
    const bool doubleSupported = (api == ComputeApi::Cuda) ? true : probe.vulkanDoubleSupported;
    if (!backend->bind(dev, m_window->physicalDevice(), m_window->graphicsQueue(),
                       m_window->graphicsQueueFamilyIndex(),
                       m_window->vulkanInstance()->deviceFunctions(dev),
                       m_window->vulkanInstance()->functions(),
                       doubleSupported))
        return false;

    m_api = api;
    m_backend = std::move(backend);
    mandelLog("vulkan: compute backend %s (double=%d)", m_backend->name(),
              doubleSupported ? 1 : 0);
    return true;
}

bool VulkanRendererImpl::ensureBackend() {
    if (m_backend)
        return true;
    return createBackend(m_api);
}

bool VulkanRendererImpl::registerComputeSurface() {
    VkDevice dev = m_window->device();
    if (!dev)
        return false;

    funcs()->vkDeviceWaitIdle(dev);
    destroyDescriptorPool();
    if (m_backend)
        m_backend->destroySurface();
    m_image = VK_NULL_HANDLE;
    m_imageView = VK_NULL_HANDLE;
    m_sampler = VK_NULL_HANDLE;
    m_layoutInitialized = false;
    m_imageWidth = 0;
    m_imageHeight = 0;

    QSize sz = m_window->swapChainImageSize();
    const unsigned defaultW = sz.width() > 0 ? static_cast<unsigned>(sz.width()) : 640;
    const unsigned defaultH = sz.height() > 0 ? static_cast<unsigned>(sz.height()) : 512;

    auto tryBackend = [&](ComputeApi api, unsigned& w, unsigned& h) {
        if (!m_backend || m_backend->api() != api) {
            if (m_backend) {
                m_backend->unbind();
                m_backend.reset();
            }
            if (!createBackend(api))
                return false;
        }
        w = defaultW;
        h = defaultH;
        return m_backend->createSurface(w, h) && m_backend->imageView() != VK_NULL_HANDLE;
    };

    unsigned w = defaultW;
    unsigned h = defaultH;
    bool ok = tryBackend(m_api, w, h);
    if (!ok) {
        const ComputeApi other = (m_api == ComputeApi::Cuda) ? ComputeApi::Vulkan
                                                             : ComputeApi::Cuda;
        if (m_backend) {
            m_backend->unbind();
            m_backend.reset();
        }
        m_api = other;
        mandelLog("vulkan: backend failed, falling back to %d", static_cast<int>(other));
        ok = tryBackend(other, w, h);
    }
    if (!ok) {
        std::cerr << "Vulkan ERROR: no compute backend could create the image" << std::endl;
        mandelLog("vulkan: all compute backends failed");
        return false;
    }

    m_image = m_backend->image();
    m_imageView = m_backend->imageView();
    m_sampler = m_backend->sampler();
    m_imageWidth = w;
    m_imageHeight = h;
    // The Vulkan backend manages the image layout itself and leaves the image
    // in SHADER_READ_ONLY_OPTIMAL; the CUDA path needs the one-time
    // UNDEFINED -> SHADER_READ_ONLY transition below.
    m_layoutInitialized = (m_backend->api() == ComputeApi::Vulkan);
    std::cerr << "Compute backend: " << m_backend->name() << " image " << w << "x" << h
              << std::endl;
    mandelLog("vulkan: backend=%s image=%p view=%p sampler=%p size=%ux%u",
              m_backend->name(), (void*)m_image, (void*)m_imageView, (void*)m_sampler, w, h);

    createDescriptorPool();
    createDescriptorSet();
    return true;
}

bool VulkanRendererImpl::selectComputeApi(ComputeApi api) {
    if (m_backend && m_api == api)
        return true;
    if (!m_window || !m_window->device()) {
        m_api = api;
        return true;
    }

    const ComputeApi previous = m_api;
    funcs()->vkDeviceWaitIdle(m_window->device());
    destroyDescriptorPool();
    if (m_backend) {
        m_backend->unbind();
        m_backend.reset();
    }
    m_image = VK_NULL_HANDLE;
    m_imageView = VK_NULL_HANDLE;
    m_sampler = VK_NULL_HANDLE;
    m_layoutInitialized = false;
    m_api = api;

    if (registerComputeSurface() && m_backend && m_backend->api() == api) {
        if (m_window->eventTarget())
            QMetaObject::invokeMethod(m_window->eventTarget(), "restartRender",
                                      Qt::QueuedConnection);
        return true;
    }

    // Could not switch; restore the previous backend.
    if (m_backend) {
        m_backend->unbind();
        m_backend.reset();
    }
    m_api = previous;
    registerComputeSurface();
    return false;
}

bool VulkanRendererImpl::computeSupportsDouble() const {
    if (m_backend)
        return m_backend->supportsDouble();
    if (m_api == ComputeApi::Cuda)
        return true;
    return probeComputeBackends().vulkanDoubleSupported;
}

bool VulkanRendererImpl::computeBusy() const {
    return m_backend && m_backend->busy();
}

bool VulkanRendererImpl::surfaceSize(unsigned& width, unsigned& height) const {
    if (!m_imageView)
        return false;
    width = m_imageWidth;
    height = m_imageHeight;
    return true;
}

void VulkanRendererImpl::releaseSwapChainResources() {
    funcs()->vkDeviceWaitIdle(m_window->device());
    destroyPipeline();
}

void VulkanRendererImpl::releaseResources() {
    destroyPipeline();
    // Descriptors reference the image view; drop them before the backend.
    destroyDescriptorResources();
    destroyHudTexture();
    // Release the compute backend and its image before the device goes away.
    if (m_backend) {
        m_backend->unbind();
        m_backend.reset();
    }
    m_image = VK_NULL_HANDLE;
    m_imageView = VK_NULL_HANDLE;
    m_sampler = VK_NULL_HANDLE;

    VkDevice dev = m_window->device();
    if (m_vertShader) {
        funcs()->vkDestroyShaderModule(dev, m_vertShader, nullptr);
        m_vertShader = VK_NULL_HANDLE;
    }
    if (m_fragShader) {
        funcs()->vkDestroyShaderModule(dev, m_fragShader, nullptr);
        m_fragShader = VK_NULL_HANDLE;
    }
    if (m_pipelineLayout) {
        funcs()->vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }
    if (m_descSetLayout) {
        funcs()->vkDestroyDescriptorSetLayout(dev, m_descSetLayout, nullptr);
        m_descSetLayout = VK_NULL_HANDLE;
    }
    if (m_descPool) {
        funcs()->vkDestroyDescriptorPool(dev, m_descPool, nullptr);
        m_descPool = VK_NULL_HANDLE;
    }
}

void VulkanRendererImpl::createDescriptorSetLayout() {
    VkDevice dev = m_window->device();

    VkDescriptorSetLayoutBinding binding = {};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo = {};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;

    funcs()->vkCreateDescriptorSetLayout(dev, &layoutInfo, nullptr, &m_descSetLayout);
}

void VulkanRendererImpl::createDescriptorPool() {
    VkDevice dev = m_window->device();

    VkDescriptorPoolSize poolSize = {};
    poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSize.descriptorCount = 2;

    VkDescriptorPoolCreateInfo poolInfo = {};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;

    funcs()->vkCreateDescriptorPool(dev, &poolInfo, nullptr, &m_descPool);
}

void VulkanRendererImpl::createDescriptorSet() {
    VkDevice dev = m_window->device();

    VkDescriptorSet sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSetLayout layouts[2] = { m_descSetLayout, m_descSetLayout };

    VkDescriptorSetAllocateInfo allocInfo = {};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 2;
    allocInfo.pSetLayouts = layouts;

    VkResult res = funcs()->vkAllocateDescriptorSets(dev, &allocInfo, sets);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkAllocateDescriptorSets): " << res << std::endl;
        m_descSet = VK_NULL_HANDLE;
        m_hudDescSet = VK_NULL_HANDLE;
        return;
    }
    m_descSet = sets[0];
    m_hudDescSet = sets[1];

    if (m_imageView && m_sampler) {
        VkDescriptorImageInfo imgInfo = {};
        imgInfo.imageView = m_imageView;
        imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imgInfo.sampler = m_sampler;

        VkWriteDescriptorSet write = {};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = m_descSet;
        write.dstBinding = 0;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.descriptorCount = 1;
        write.pImageInfo = &imgInfo;

        funcs()->vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    }

    updateHudDescriptor();
}

void VulkanRendererImpl::createPipelineLayout() {
    VkDevice dev = m_window->device();

    VkPipelineLayoutCreateInfo layoutInfo = {};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_descSetLayout;

    funcs()->vkCreatePipelineLayout(dev, &layoutInfo, nullptr, &m_pipelineLayout);
}

VkShaderModule VulkanRendererImpl::createShaderModule(const std::vector<uint32_t>& code) {
    VkDevice dev = m_window->device();

    VkShaderModuleCreateInfo createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size() * sizeof(uint32_t);
    createInfo.pCode = code.data();

    VkShaderModule module = VK_NULL_HANDLE;
    funcs()->vkCreateShaderModule(dev, &createInfo, nullptr, &module);
    return module;
}

void VulkanRendererImpl::createPipeline() {
    VkDevice dev = m_window->device();

    m_vertShader = createShaderModule(loadShader(fullscreen_vert_spv, fullscreen_vert_spv_len));
    m_fragShader = createShaderModule(loadShader(fullscreen_frag_spv, fullscreen_frag_spv_len));
    m_hudFragShader = createShaderModule(loadShader(hud_frag_spv, hud_frag_spv_len));
    if (m_vertShader == VK_NULL_HANDLE || m_fragShader == VK_NULL_HANDLE || m_hudFragShader == VK_NULL_HANDLE) {
        std::cerr << "Vulkan ERROR: shader module creation failed" << std::endl;
        return;
    }

    VkPipelineShaderStageCreateInfo shaderStages[2] = {};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = m_vertShader;
    shaderStages[0].pName = "main";
    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = m_fragShader;
    shaderStages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertexInput = {};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly = {};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState = {};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer = {};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rasterizer.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling = {};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState colorBlendAttachment = {};
    colorBlendAttachment.blendEnable = VK_FALSE;
    colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlending = {};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState = {};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo pipelineInfo = {};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = m_pipelineLayout;
    pipelineInfo.renderPass = m_window->defaultRenderPass();
    pipelineInfo.subpass = 0;

    m_pipeline = VK_NULL_HANDLE;
    VkResult res = funcs()->vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkCreateGraphicsPipelines): " << res << std::endl;
        mandelLog("vulkan: pipeline creation FAILED res=%d", (int)res);
        m_pipeline = VK_NULL_HANDLE;
    } else {
        mandelLog("vulkan: pipeline=%p", (void*)m_pipeline);
    }

    // HUD overlay pipeline: same fullscreen triangle, alpha-blended.
    VkPipelineColorBlendAttachmentState hudBlendAttachment = {};
    hudBlendAttachment.blendEnable = VK_TRUE;
    hudBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    hudBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    hudBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    hudBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    hudBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    hudBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    hudBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    colorBlending.pAttachments = &hudBlendAttachment;
    shaderStages[1].module = m_hudFragShader;

    m_hudPipeline = VK_NULL_HANDLE;
    res = funcs()->vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_hudPipeline);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (vkCreateGraphicsPipelines hud): " << res << std::endl;
        mandelLog("vulkan: hud pipeline creation FAILED res=%d", (int)res);
        m_hudPipeline = VK_NULL_HANDLE;
    } else {
        mandelLog("vulkan: hud pipeline=%p", (void*)m_hudPipeline);
    }
}

void VulkanRendererImpl::destroyPipeline() {
    VkDevice dev = m_window->device();
    if (m_pipeline) {
        funcs()->vkDestroyPipeline(dev, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
    }
    if (m_hudPipeline) {
        funcs()->vkDestroyPipeline(dev, m_hudPipeline, nullptr);
        m_hudPipeline = VK_NULL_HANDLE;
    }
    if (m_vertShader) {
        funcs()->vkDestroyShaderModule(dev, m_vertShader, nullptr);
        m_vertShader = VK_NULL_HANDLE;
    }
    if (m_fragShader) {
        funcs()->vkDestroyShaderModule(dev, m_fragShader, nullptr);
        m_fragShader = VK_NULL_HANDLE;
    }
    if (m_hudFragShader) {
        funcs()->vkDestroyShaderModule(dev, m_hudFragShader, nullptr);
        m_hudFragShader = VK_NULL_HANDLE;
    }
}

void VulkanRendererImpl::destroyDescriptorPool() {
    VkDevice dev = m_window->device();
    if (m_descPool) {
        funcs()->vkDestroyDescriptorPool(dev, m_descPool, nullptr);
        m_descPool = VK_NULL_HANDLE;
    }
    // Destroying the pool frees its sets.
    m_descSet = VK_NULL_HANDLE;
    m_hudDescSet = VK_NULL_HANDLE;
}

void VulkanRendererImpl::destroyDescriptorResources() {
    VkDevice dev = m_window->device();
    destroyDescriptorPool();
    if (m_descSetLayout) {
        funcs()->vkDestroyDescriptorSetLayout(dev, m_descSetLayout, nullptr);
        m_descSetLayout = VK_NULL_HANDLE;
    }
    if (m_pipelineLayout) {
        funcs()->vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }
}

void VulkanRendererImpl::updateHudDescriptor() {
    if (!m_hudDescSet || !m_hudImageView || !m_hudSampler)
        return;
    VkDevice dev = m_window->device();

    VkDescriptorImageInfo info = {};
    info.imageView = m_hudImageView;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.sampler = m_hudSampler;

    VkWriteDescriptorSet write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = m_hudDescSet;
    write.dstBinding = 0;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.descriptorCount = 1;
    write.pImageInfo = &info;

    funcs()->vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
}

void VulkanRendererImpl::destroyHudTexture() {
    VkDevice dev = m_window->device();
    if (m_hudMapped && m_hudMemory) {
        funcs()->vkUnmapMemory(dev, m_hudMemory);
        m_hudMapped = nullptr;
    }
    if (m_hudSampler) {
        funcs()->vkDestroySampler(dev, m_hudSampler, nullptr);
        m_hudSampler = VK_NULL_HANDLE;
    }
    if (m_hudImageView) {
        funcs()->vkDestroyImageView(dev, m_hudImageView, nullptr);
        m_hudImageView = VK_NULL_HANDLE;
    }
    if (m_hudImage) {
        funcs()->vkDestroyImage(dev, m_hudImage, nullptr);
        m_hudImage = VK_NULL_HANDLE;
    }
    if (m_hudMemory) {
        funcs()->vkFreeMemory(dev, m_hudMemory, nullptr);
        m_hudMemory = VK_NULL_HANDLE;
    }
    m_hudTexW = 0;
    m_hudTexH = 0;
    m_hudRowPitch = 0;
    m_hudLayoutReady = false;
}

void VulkanRendererImpl::ensureHudTexture(int w, int h) {
    if (w <= 0 || h <= 0)
        return;
    if (m_hudImage && m_hudTexW == w && m_hudTexH == h)
        return;

    if (m_hudImage)
        funcs()->vkDeviceWaitIdle(m_window->device());
    destroyHudTexture();

    VkDevice dev = m_window->device();
    VkPhysicalDevice physDev = m_window->physicalDevice();

    VkImageCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = { static_cast<uint32_t>(w), static_cast<uint32_t>(h), 1 };
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_LINEAR;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult res = funcs()->vkCreateImage(dev, &info, nullptr, &m_hudImage);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud vkCreateImage): " << res << std::endl;
        m_hudImage = VK_NULL_HANDLE;
        return;
    }

    VkMemoryRequirements req;
    funcs()->vkGetImageMemoryRequirements(dev, m_hudImage, &req);

    VkPhysicalDeviceMemoryProperties memProps;
    m_window->vulkanInstance()->functions()->vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);
    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            memType = i;
            break;
        }
    }
    if (memType == UINT32_MAX) {
        std::cerr << "Vulkan ERROR: no host-visible memory for HUD" << std::endl;
        destroyHudTexture();
        return;
    }

    VkMemoryAllocateInfo alloc = {};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memType;
    res = funcs()->vkAllocateMemory(dev, &alloc, nullptr, &m_hudMemory);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud vkAllocateMemory): " << res << std::endl;
        destroyHudTexture();
        return;
    }
    res = funcs()->vkBindImageMemory(dev, m_hudImage, m_hudMemory, 0);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud bind): " << res << std::endl;
        destroyHudTexture();
        return;
    }

    VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
    VkSubresourceLayout layout = {};
    funcs()->vkGetImageSubresourceLayout(dev, m_hudImage, &sub, &layout);
    m_hudRowPitch = layout.rowPitch;
    res = funcs()->vkMapMemory(dev, m_hudMemory, 0, VK_WHOLE_SIZE, 0, &m_hudMapped);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud map): " << res << std::endl;
        m_hudMapped = nullptr;
        destroyHudTexture();
        return;
    }

    VkImageViewCreateInfo viewInfo = {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = m_hudImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.layerCount = 1;
    res = funcs()->vkCreateImageView(dev, &viewInfo, nullptr, &m_hudImageView);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud view): " << res << std::endl;
        destroyHudTexture();
        return;
    }

    VkSamplerCreateInfo samplerInfo = {};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = 0.0f;
    res = funcs()->vkCreateSampler(dev, &samplerInfo, nullptr, &m_hudSampler);
    if (res != VK_SUCCESS) {
        std::cerr << "Vulkan ERROR (hud sampler): " << res << std::endl;
        destroyHudTexture();
        return;
    }

    m_hudTexW = w;
    m_hudTexH = h;
    m_hudLayoutReady = false;
    m_hudDirty = true;
    updateHudDescriptor();
    mandelLog("vulkan: hud texture %dx%d rowPitch=%llu", w, h, (unsigned long long)m_hudRowPitch);
}

void VulkanRendererImpl::setHudImage(const unsigned char* rgba, int width, int height, int pitch) {
    if (!rgba || width <= 0 || height <= 0 || pitch < width * 4) {
        m_hudPixelW = 0;
        m_hudPixelH = 0;
        m_hudPixels.clear();
        return;
    }
    m_hudPixels.resize(static_cast<size_t>(width) * height * 4);
    for (int y = 0; y < height; ++y) {
        std::memcpy(m_hudPixels.data() + static_cast<size_t>(y) * width * 4,
                    rgba + static_cast<size_t>(y) * pitch,
                    static_cast<size_t>(width) * 4);
    }
    m_hudPixelW = width;
    m_hudPixelH = height;
    m_hudDirty = true;
}

void VulkanRendererImpl::startNextFrame() {
    if (!m_window) return;

    static bool frameLogged = false;
    if (!frameLogged) {
        frameLogged = true;
        mandelLog("vulkan: first frame pipeline=%p desc=%p view=%p image=%p",
                  (void*)m_pipeline, (void*)m_descSet, (void*)m_imageView, (void*)m_image);
    }

    // Update descriptor set if image view changed
    if (m_descSet && m_imageView && m_sampler) {
        VkDevice dev = m_window->device();
        VkDescriptorImageInfo imgInfo = {};
        imgInfo.imageView = m_imageView;
        imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imgInfo.sampler = m_sampler;

        VkWriteDescriptorSet write = {};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = m_descSet;
        write.dstBinding = 0;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.descriptorCount = 1;
        write.pImageInfo = &imgInfo;

        funcs()->vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    }

    VkCommandBuffer cmd = m_window->currentCommandBuffer();
    QSize sz = m_window->swapChainImageSize();

    VkRenderPassBeginInfo rpBegin = {};
    rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpBegin.renderPass = m_window->defaultRenderPass();
    rpBegin.framebuffer = m_window->currentFramebuffer();
    rpBegin.renderArea.offset = {0, 0};
    rpBegin.renderArea.extent = {
        static_cast<uint32_t>(sz.width()),
        static_cast<uint32_t>(sz.height())
    };
    VkClearValue clearValue = {};
    clearValue.color.float32[0] = 0.0f;
    clearValue.color.float32[1] = 0.0f;
    clearValue.color.float32[2] = 0.0f;
    clearValue.color.float32[3] = 1.0f;
    rpBegin.clearValueCount = 1;
    rpBegin.pClearValues = &clearValue;

    QVulkanDeviceFunctions* df = m_window->vulkanInstance()->deviceFunctions(m_window->device());

    // HUD overlay: refresh the linear host-visible image used by the HUD pass.
    bool hudUpdated = false;
    if (m_hudVisible && m_hudPixelW > 0 && m_hudPixelH > 0) {
        ensureHudTexture(m_hudPixelW, m_hudPixelH);
        if (m_hudMapped && m_hudDirty) {
            const size_t rowBytes = static_cast<size_t>(m_hudPixelW) * 4;
            for (int y = 0; y < m_hudPixelH; ++y) {
                std::memcpy(static_cast<unsigned char*>(m_hudMapped) + static_cast<size_t>(y) * m_hudRowPitch,
                            m_hudPixels.data() + static_cast<size_t>(y) * rowBytes,
                            rowBytes);
            }
            m_hudDirty = false;
            hudUpdated = true;
        }
    }
    if (m_hudImage && m_hudVisible && (!m_hudLayoutReady || hudUpdated)) {
        VkImageMemoryBarrier hudBarrier = {};
        hudBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        hudBarrier.oldLayout = m_hudLayoutReady ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
        hudBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        hudBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hudBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hudBarrier.image = m_hudImage;
        hudBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        hudBarrier.subresourceRange.levelCount = 1;
        hudBarrier.subresourceRange.layerCount = 1;
        hudBarrier.srcAccessMask = m_hudLayoutReady ? VK_ACCESS_HOST_WRITE_BIT : 0;
        hudBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        df->vkCmdPipelineBarrier(cmd,
            m_hudLayoutReady ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &hudBarrier);
        m_hudLayoutReady = true;
    }

    // The image was created in UNDEFINED layout; move it to the layout the
    // descriptor declares before the first sample.
    if (m_image != VK_NULL_HANDLE && !m_layoutInitialized) {
        VkImageMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = m_image;
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        df->vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
        m_layoutInitialized = true;
    }

    df->vkCmdBeginRenderPass(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);

    // Bind pipeline and draw full-screen triangle
    if (m_pipeline && m_descSet && m_imageView) {
        df->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline);

        VkViewport viewport = {};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(sz.width());
        viewport.height = static_cast<float>(sz.height());
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        df->vkCmdSetViewport(cmd, 0, 1, &viewport);

        VkRect2D scissor = {};
        scissor.offset = {0, 0};
        scissor.extent = {
            static_cast<uint32_t>(sz.width()),
            static_cast<uint32_t>(sz.height())
        };
        df->vkCmdSetScissor(cmd, 0, 1, &scissor);

        df->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &m_descSet, 0, nullptr);
        df->vkCmdDraw(cmd, 3, 1, 0, 0);
    }

    // HUD overlay, alpha-blended on top of the fractal. It is drawn 1:1 in the
    // top-left corner, so the viewport is the HUD texture's size.
    if (m_hudVisible && m_hudPipeline && m_hudDescSet && m_hudImageView && m_hudTexW > 0 && m_hudTexH > 0) {
        VkViewport hudViewport = {};
        hudViewport.x = 0.0f;
        hudViewport.y = 0.0f;
        hudViewport.width = static_cast<float>(m_hudTexW);
        hudViewport.height = static_cast<float>(m_hudTexH);
        hudViewport.minDepth = 0.0f;
        hudViewport.maxDepth = 1.0f;
        df->vkCmdSetViewport(cmd, 0, 1, &hudViewport);

        VkRect2D hudScissor = {};
        hudScissor.offset = {0, 0};
        hudScissor.extent = { static_cast<uint32_t>(m_hudTexW), static_cast<uint32_t>(m_hudTexH) };
        df->vkCmdSetScissor(cmd, 0, 1, &hudScissor);

        df->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_hudPipeline);
        df->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, &m_hudDescSet, 0, nullptr);
        df->vkCmdDraw(cmd, 3, 1, 0, 0);
    }

    df->vkCmdEndRenderPass(cmd);

    m_window->frameReady();
    m_window->requestUpdate();
}

// VulkanRenderer implementation
VulkanRenderer::VulkanRenderer(QWidget* parent)
    : m_parent(parent)
    , m_window(nullptr)
    , m_container(nullptr)
    , m_instance(nullptr)
    , m_rendererImpl(nullptr)
    , m_device(VK_NULL_HANDLE)
    , m_physDevice(VK_NULL_HANDLE)
    , m_queue(VK_NULL_HANDLE)
    , m_queueFamily(0)
{}

VulkanRenderer::~VulkanRenderer() {
    cleanup();
}

bool VulkanRenderer::initialize() {
    m_instance = new QVulkanInstance();
    // External-memory interop uses core 1.1 structures.
    m_instance->setApiVersion(QVersionNumber(1, 1));
    if (!m_instance->create()) {
        return false;
    }

    m_window = new VulkanWindow();
    m_window->setVulkanInstance(m_instance);
    m_window->setEventTarget(m_parent);

    const BackendProbe& probe = probeComputeBackends();

    // CUDA interop needs the NVIDIA GPU. When CUDA is not usable, take the
    // device the probe found for Vulkan compute.
    const auto devices = m_window->availablePhysicalDevices();
    int chosen = -1;
    for (int i = 0; i < devices.size(); ++i) {
        mandelLog("vulkan: device[%d] vendor=0x%04x name=%s", i,
                  devices[i].vendorID, devices[i].deviceName);
    }
    if (probe.cudaSupported) {
        for (int i = 0; i < devices.size(); ++i) {
            if (devices[i].vendorID == 0x10DE) { // NVIDIA
                chosen = i;
                break;
            }
        }
    }
    if (chosen < 0 && probe.vulkanDeviceIndex >= 0) {
        for (int i = 0; i < devices.size(); ++i) {
            if (samePhysicalDevice(devices[i], probe.vulkanDeviceProps)) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0 && probe.vulkanDeviceIndex < devices.size())
            chosen = probe.vulkanDeviceIndex;
    }
    if (chosen >= 0) {
        m_window->setPhysicalDeviceIndex(chosen);
        mandelLog("vulkan: selected device index %d (%s)", chosen, devices[chosen].deviceName);
    } else {
        mandelLog("vulkan: no preferred device found, using Qt default");
    }

    // 64-bit floats are required by the double precision compute shaders.
    const bool wantDouble = probe.cudaSupported || probe.vulkanDoubleSupported;
    if (wantDouble) {
        m_window->setEnabledFeaturesModifier([](VkPhysicalDeviceFeatures& features) {
            features.shaderFloat64 = VK_TRUE;
        });
    }

    // External memory is only used by the CUDA backend.
    if (probe.cudaCompiled && probe.cudaSupported) {
        m_window->setDeviceExtensions({ "VK_KHR_external_memory_fd",
                                        "VK_KHR_external_memory" });
    }
    m_container = QWidget::createWindowContainer(m_window, m_parent);
    m_container->setGeometry(m_parent->rect());

    // Get Vulkan device info after window is created
    // We need to wait for the window to be initialized
    m_window->requestUpdate();

    return true;
}

void VulkanRenderer::resize(int width, int height) {
    if (m_window) {
        m_window->resize(width, height);
    }
    if (m_container) {
        m_container->resize(width, height);
    }
}

void VulkanRenderer::update() {
    if (m_window) {
        m_window->requestUpdate();
    }
}

void VulkanRenderer::cleanup() {
    // The container owns the embedded QWindow; deleting it destroys the
    // window (and the QVulkanWindowRenderer) as well.
    delete m_container;
    m_container = nullptr;
    m_window = nullptr;
    delete m_instance;
    m_instance = nullptr;
    m_rendererImpl = nullptr;
}

QWidget* VulkanRenderer::widget() {
    return m_container;
}

void* VulkanRenderer::getVulkanImageView() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return (impl && impl->backend()) ? impl->backend()->imageView() : nullptr;
}

void* VulkanRenderer::getVulkanSampler() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return (impl && impl->backend()) ? impl->backend()->sampler() : nullptr;
}

bool VulkanRenderer::isReady() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl && impl->surfaceReady();
}

ComputeBackend* VulkanRenderer::computeBackend() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->backend() : nullptr;
}

ComputeApi VulkanRenderer::computeApi() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->computeApi() : preferredComputeApi();
}

bool VulkanRenderer::selectComputeApi(ComputeApi api) {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->selectComputeApi(api) : false;
}

bool VulkanRenderer::computeBusy() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl && impl->computeBusy();
}

bool VulkanRenderer::computeSupportsDouble() const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->computeSupportsDouble() : true;
}

bool VulkanRenderer::computeSurfaceSize(unsigned& width, unsigned& height) const {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->surfaceSize(width, height) : false;
}

bool VulkanRenderer::refreshSurface() {
    VulkanRendererImpl* impl = m_window ? m_window->rendererImpl() : nullptr;
    return impl ? impl->finishPendingInterop() : false;
}

void VulkanRenderer::setShowHud(bool show) {
    if (m_window && m_window->rendererImpl())
        m_window->rendererImpl()->setHudVisible(show);
}

void VulkanRenderer::setHudImage(const unsigned char* rgba, int width, int height, int pitch) {
    if (m_window && m_window->rendererImpl())
        m_window->rendererImpl()->setHudImage(rgba, width, height, pitch);
}
