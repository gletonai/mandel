// copyright by letonga 2015

#include "glwidget.h"

#include "renderer_vulkan.h"
#include <QVulkanWindow>
#include <QVulkanInstance>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <QImage>
#include <QPainter>
#include <QGuiApplication>
#include <QScreen>
#include <QVBoxLayout>

GLWidget::GLWidget(QWidget *parent, Qt::WindowFlags f)
    : QWidget(parent, f)
    , m_renderer(nullptr)
    , m_lastPos(0, 0)
    , m_isMoving(false)
    , m_isMovingSecondary(false)
    , m_isChangingMaxIter(false)
    , m_set(MandelbrotSet)
    , m_iter(0)
    , m_iterPerFrame(32)
    , m_maxIter(32)
    , m_quality(1.0)
    , m_z0(0.0, 0.0)
    , m_c0(0.0, 0.0)
    , m_zoom(5.0)
    , m_maxZoom(5.0)
    , m_preceise(false)
    , m_frameTime(0.0f)
    , m_showHud(true)
    , m_initialized(false)
    , m_renderPending(false)
    , m_resizing(false)
    , m_lastBackendApi(-1)
    , m_doubleSupportKnown(true)
{
    setFocusPolicy(Qt::StrongFocus);

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    m_font = QFont("Courier", 10);
    QFontMetrics fm(m_font);
    m_rowHeight = fm.height();
    m_titleColumnWidth = fm.horizontalAdvance("Iterations: ");
    m_columnWidth = fm.horizontalAdvance("9.999999e+99+i*9.999999e+99");
    m_hudStatus = "Ready";
    m_hudTimer.setInterval(100);
    connect(&m_hudTimer, &QTimer::timeout, this, [this]() { updateHudOverlay(); });
    m_hudTimer.start();

    m_renderer = new VulkanRenderer(this);
    if (m_renderer) {
        m_initialized = m_renderer->initialize();
        QWidget* rw = m_renderer->widget();
        if (rw) {
            rw->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
            layout->addWidget(rw);
        }
    }
    connect(&m_timer, SIGNAL(timeout()), this, SLOT(makeObject()));
    m_settleTimer.setSingleShot(true);
    connect(&m_settleTimer, SIGNAL(timeout()), this, SLOT(settleResize()));
    // The Vulkan image is registered once the window is exposed; poll until
    // the backend is ready so the first render is not lost.
    QTimer::singleShot(50, this, SLOT(makeObject()));
}

GLWidget::~GLWidget() {
    m_timer.stop();
    m_settleTimer.stop();
    m_hudTimer.stop();
    if (m_renderer) {
        m_renderer->cleanup();
        delete m_renderer;
    }
}

QSize GLWidget::minimumSizeHint() const {
    return QSize(320, 256);
}

QSize GLWidget::sizeHint() const {
    return QSize(640, 512);
}

void GLWidget::resizeEvent(QResizeEvent *event) {
    QWidget::resizeEvent(event);
    if (m_renderer) {
        m_renderer->resize(width(), height());
    }
    // Let the window settle before rendering: results started for an
    // intermediate size are discarded.
    m_iter = 0;
    m_renderPending = false;
    m_resizing = true;
    m_settleTimer.start(150);
    updateHudOverlay();
}

void GLWidget::settleResize() {
    m_resizing = false;
    m_iter = 0;
    m_renderPending = false;
    updateHudOverlay();
    makeObject();
}

void GLWidget::restartFractal() {
    m_iter = 0;
    // A result computed for the previous parameters/type is not worth showing.
    m_renderPending = false;
    if (m_renderer) {
        m_renderer->setShowHud(m_showHud);
    }
    updateHudOverlay();
    makeObject();
}

void GLWidget::useFloat() {
    m_preceise = false;
    restartFractal();
}

void GLWidget::useDouble() {
    m_preceise = true;
    restartFractal();
}

void GLWidget::useCudaBackend() {
    selectBackend(ComputeApi::Cuda);
}

void GLWidget::useVulkanBackend() {
    selectBackend(ComputeApi::Vulkan);
}

void GLWidget::useCpuBackend() {
    selectBackend(ComputeApi::Cpu);
}

void GLWidget::selectBackend(ComputeApi api) {
    if (!m_renderer || !m_renderer->computeBackend())
        return;
    if (m_renderer->computeApi() == api)
        return;
    if (m_renderer->selectComputeApi(api)) {
        m_iter = 0;
        m_renderPending = false;
        updateHudOverlay();
        makeObject();
    } else {
        // Keep the menu in sync with the backend that is actually running.
        syncBackendState();
    }
}

void GLWidget::syncBackendState() {
    if (!m_renderer)
        return;
    ComputeBackend* backend = m_renderer->computeBackend();
    if (!backend)
        return;

    const int api = static_cast<int>(backend->api());
    if (api != m_lastBackendApi) {
        m_lastBackendApi = api;
        emit backendChanged(api);
    }

    const bool doubleSupported = backend->supportsDouble();
    if (doubleSupported != m_doubleSupportKnown) {
        m_doubleSupportKnown = doubleSupported;
        emit doubleSupportChanged(doubleSupported);
    }
    if (!doubleSupported && m_preceise) {
        m_preceise = false;
        m_iter = 0;
        m_renderPending = false;
    }
}

void GLWidget::selectMandelbrot() {
    m_set = MandelbrotSet;
    restartFractal();
}

void GLWidget::selectJulia() {
    m_set = JuliaSet;
    restartFractal();
}

void GLWidget::selectBuddha() {
    m_set = Buddhabrot;
    restartFractal();
}

void GLWidget::selectAntiBuddha() {
    m_set = AntiBuddhabrot;
    restartFractal();
}

void GLWidget::selectLogisticMap() {
    m_set = LogisticMap;
    restartFractal();
}

void GLWidget::resetVars() {
    m_z0 = std::complex<double>(0.0, 0.0);
    m_c0 = std::complex<double>(0.0, 0.0);
    m_zoom = m_maxZoom;
    restartFractal();
}

void GLWidget::toggleHud() {
    m_showHud = !m_showHud;
    if (m_renderer) {
        m_renderer->setShowHud(m_showHud);
    }
    if (m_showHud) {
        updateHudOverlay();
    }
    if (m_initialized) {
        makeObject();
    }
}

void GLWidget::mousePressEvent(QMouseEvent *event) {
    const Qt::MouseButton& button = event->button();
    m_lastPos = event->pos();
    if (button == Qt::LeftButton) {
        m_isMoving = true;
    } else if (button == Qt::MiddleButton) {
        m_isChangingMaxIter = true;
    } else if (button == Qt::RightButton) {
        m_isMovingSecondary = true;
    }
}

void GLWidget::mouseMoveEvent(QMouseEvent *event) {
    int dx = event->position().x() - m_lastPos.x();
    int dy = event->position().y() - m_lastPos.y();
    if (m_isMoving || m_isMovingSecondary) {
        int D = std::max(width(), height());
        switch (m_set) {
            case MandelbrotSet:
            case Buddhabrot:
            case AntiBuddhabrot:
            case LogisticMap:
                if (m_isMoving) {
                    m_c0 += std::complex<double>(m_zoom * -dx / D, m_zoom * dy / D);
                } else {
                    m_z0 += std::complex<double>(m_zoom * dx / D, m_zoom * -dy / D);
                }
                break;
            case JuliaSet:
                if (m_isMovingSecondary) {
                    m_c0 += std::complex<double>(m_zoom * dx / D, m_zoom * -dy / D);
                } else {
                    m_z0 += std::complex<double>(m_zoom * -dx / D, m_zoom * dy / D);
                }
                break;
        }
        m_iter = 0;
        updateHudOverlay();
        makeObject();
    }
    m_lastPos = event->pos();
}

void GLWidget::mouseReleaseEvent(QMouseEvent *event) {
    const Qt::MouseButton& button = event->button();
    if (button == Qt::LeftButton) {
        m_isMoving = false;
    } else if (button == Qt::MiddleButton) {
        m_isChangingMaxIter = false;
    } else if (button == Qt::RightButton) {
        m_isMovingSecondary = false;
    } else if (button == Qt::XButton1) {
        m_maxIter -= (m_maxIter >> 2);
        m_iter = 0;
        updateHudOverlay();
        makeObject();
    } else if (button == Qt::XButton2) {
        m_maxIter += (m_maxIter >> 1);
        m_iter = 0;
        updateHudOverlay();
        makeObject();
    }
}

void GLWidget::mouseDoubleClickEvent(QMouseEvent *event) {
    // Double-left resets c (the primary drag parameter); double-right resets z.
    if (event->button() == Qt::LeftButton) {
        m_c0 = std::complex<double>(0.0, 0.0);
        restartFractal();
    } else if (event->button() == Qt::RightButton) {
        m_z0 = std::complex<double>(0.0, 0.0);
        restartFractal();
    } else {
        QWidget::mouseDoubleClickEvent(event);
    }
}

void GLWidget::wheelEvent(QWheelEvent *event) {
    int delta = event->angleDelta().y();
    if (m_isChangingMaxIter) {
        if (delta > 0) m_maxIter += (m_maxIter >> 1);
        else m_maxIter -= (m_maxIter >> 2);
        m_iter = 0;
        updateHudOverlay();
        makeObject();
    } else {
        double d = 0.001 * (double)delta;
        int minDim = std::min(width(), height());
        double limit = .5 * minDim * (m_preceise ? DBL_EPSILON : double(FLT_EPSILON));
        m_zoom *= (1.0 - d);
        if (m_zoom > m_maxZoom) m_zoom = m_maxZoom;
        if (m_zoom < limit) m_zoom = limit;
        m_iter = 0;
        updateHudOverlay();
        makeObject();
    }
}

void GLWidget::updateHudOverlay() {
    if (!m_renderer) {
        return;
    }

    const bool calculating = m_resizing || m_renderPending ||
        (m_renderer && m_renderer->computeBusy()) || (m_iter < m_maxIter);
    // Progress itself is in the Iterations row; Status is just the state.
    m_hudStatus = calculating ? QString("Calculating...") : QString("Ready");

    // Only the text block is rendered; the renderer draws it 1:1 at the
    // top-left corner. Keeps the per-update cost tiny.
    const int margin = 10;
    const int rows = 10;
    const int w = margin + m_titleColumnWidth + m_columnWidth + margin;
    const int h = margin + rows * m_rowHeight + margin;
    if (w <= 0 || h <= 0) {
        return;
    }

    QImage img(w, h, QImage::Format_RGBA8888);
    img.fill(Qt::transparent);

    QPainter painter(&img);
    painter.setPen(Qt::white);
    painter.setFont(m_font);

    const int x = margin;
    int y = margin;
    auto row = [&](const QString& title, const QString& value) {
        painter.drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, title);
        painter.drawText(QRect(x + m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, value);
        y += m_rowHeight;
    };

    row("z:", QString::asprintf("%g+i*%g", m_z0.real(), m_z0.imag()));
    row("c:", QString::asprintf("%g+i*%g", m_c0.real(), m_c0.imag()));
    row("Zoom:", QString::asprintf("%g", m_maxZoom / m_zoom));
    if (m_iter < m_maxIter)
        row("Iterations:", QString::asprintf("%u %3.1f%%", m_maxIter, 100 * m_iter / float(m_maxIter)));
    else
        row("Iterations:", QString::asprintf("%u", m_maxIter));
    if (m_set == Buddhabrot || m_set == AntiBuddhabrot) {
        const unsigned spp = samplesPerPixel(
            width(), height(), m_maxIter, m_set == AntiBuddhabrot);
        row("Quality:", QString::asprintf("%.2fx (%u orbits/px)",
                                          m_quality, spp));
    } else {
        row("Quality:", QString::asprintf("%.2fx", m_quality));
    }
    row("Fps:", QString::asprintf("%3.2f", m_frameTime > 0.0f ? 1000.0f / m_frameTime : 0.0f));
    row("Kernel:", m_preceise ? "double" : "float");
    ComputeBackend* backend = m_renderer ? m_renderer->computeBackend() : nullptr;
    row("Backend:", backend ? backend->name() : "...");
    row("Area:", QString::asprintf("%ux%u", width(), height()));
    row("Status:", m_hudStatus);
    painter.end();

    m_renderer->setHudImage(img.constBits(), w, h, img.bytesPerLine());
}

void GLWidget::restartRender() {
    // New swapchain image means a new (uninitialized) accumulation buffer.
    m_iter = 0;
    m_renderPending = false;
    updateHudOverlay();
    if (!m_resizing) {
        makeObject();
    }
}

void GLWidget::makeObject() {
    if (!m_renderer) return;

    if (m_resizing) {
        // Wait for the window to settle; settleResize() renders afterwards.
        return;
    }

    if (!m_renderer->isReady()) {
        // Vulkan device/image not available yet; try again shortly.
        m_timer.setSingleShot(true);
        m_timer.setInterval(50);
        m_timer.start();
        return;
    }

    if (!m_renderer->computeBackend()) {
        m_renderer->update();
        return;
    }

    // The renderer may have fallen back to another backend than the menu
    // predicted; reflect what is actually bound.
    syncBackendState();

    // Finish a deferred surface reallocation (resize happened while the GPU
    // was busy). The new image starts from scratch.
    if (m_renderer->refreshSurface()) {
        m_iter = 0;
        m_renderPending = false;
        updateHudOverlay();
    }

    // Keep the UI responsive: never block on a running GPU render.
    if (m_renderer->computeBusy()) {
        m_timer.setSingleShot(true);
        m_timer.setInterval(10);
        m_timer.start();
        return;
    }

    // A finished render is available: display it (and optionally dump it).
    if (m_renderPending) {
        m_renderPending = false;
        updateHudOverlay();
        static bool frameDumped = false;
        if (!frameDumped) {
            const char* dumpPath = std::getenv("MANDEL_DUMP_FRAME");
            ComputeBackend* backend = m_renderer->computeBackend();
            if (dumpPath && *dumpPath && backend)
                frameDumped = backend->dumpFrame(dumpPath);
        }
        m_renderer->update();
    }

    if (m_iter >= m_maxIter) {
        return; // everything rendered and displayed
    }

    // Split the iteration budget into a few steps so the HUD status can show
    // progress (and each completed step is displayed).
    const unsigned step = std::min<unsigned>(m_iterPerFrame, std::max(1u, m_maxIter / 8));
    const unsigned di = m_iter < m_maxIter ? std::min(step, m_maxIter - m_iter) : 0u;
    if (di == 0) {
        m_renderer->update();
        return;
    }

    // Status of the frame this chunk will produce.
    // Render at the size of the shared image, not the widget: the widget can
    // lag the swapchain during a resize, which left part of the image unpainted.
    unsigned rw = static_cast<unsigned>(width());
    unsigned rh = static_cast<unsigned>(height());
    unsigned iw = 0;
    unsigned ih = 0;
    if (m_renderer->computeSurfaceSize(iw, ih)) {
        rw = iw;
        rh = ih;
    }

    bool ok = false;
    float ft = calculate(m_set, m_preceise, rw, rh, m_z0, m_c0, m_zoom, m_iter, m_iter + di, &ok);
    if (!ok) {
        // GPU still busy (or interop not ready); retry shortly.
        m_timer.setSingleShot(true);
        m_timer.setInterval(10);
        m_timer.start();
        return;
    }
    if (di == step) {
        m_frameTime = ft;
    }
    m_iter += di;
    m_renderPending = true;
    updateHudOverlay();

    m_renderer->setHudData(m_z0, m_c0, m_zoom, m_maxZoom, m_iter, m_maxIter, m_frameTime, width(), height(), m_preceise);
    m_renderer->setShowHud(m_showHud);

    // Poll for completion; the completed frame is displayed on the next call.
    m_timer.setSingleShot(true);
    m_timer.setInterval(10);
    m_timer.start();
}

unsigned GLWidget::samplesPerPixel(unsigned w, unsigned h, unsigned endIter,
                                   bool anti) const {
    // Keep the orbit work roughly constant: fewer samples per pixel as the
    // iteration budget or the resolution grows. The quality knob scales the
    // whole budget; every backend receives this same number.
    constexpr double refPixels = 1920.0 * 1080.0;
    constexpr double refIter = 64.0;
    constexpr double baseSamples = 8.0;
    constexpr double maxOrbitsPerChunk = 1000.0 * 1000.0 * 1000.0;

    const double pixels = std::max(1.0, double(w) * double(h));
    const double iter = double(std::max(1u, endIter));
    double samples = m_quality * baseSamples * (refIter / iter) *
                     (refPixels / pixels);
    if (anti)
        samples *= 2.0;
    // One work cap for every backend, not a per-backend default.
    samples = std::min(samples, maxOrbitsPerChunk / pixels);
    return static_cast<unsigned>(std::clamp(std::lround(samples), 1L, 8192L));
}

void GLWidget::adjustQuality(bool up) {
    const double factor = up ? 1.5 : (1.0 / 1.5);
    m_quality = std::clamp(m_quality * factor, 0.25, 64.0);
    m_iter = 0;
    m_renderPending = false;
    updateHudOverlay();
    makeObject();
}

void GLWidget::increaseQuality() { adjustQuality(true); }
void GLWidget::decreaseQuality() { adjustQuality(false); }

void GLWidget::keyPressEvent(QKeyEvent* event) {
    switch (event->key()) {
        case Qt::Key_Plus:
        case Qt::Key_Equal:
            adjustQuality(true);
            event->accept();
            return;
        case Qt::Key_Minus:
            adjustQuality(false);
            event->accept();
            return;
        default:
            break;
    }
    QWidget::keyPressEvent(event);
}

float GLWidget::calculate(FractalType set, bool preceise, unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>&  c0, double zoom, unsigned begIter, unsigned endIter, bool* ok) {
    float frameTime = 0.f;
    bool success = false;

    ComputeBackend* backend = m_renderer ? m_renderer->computeBackend() : nullptr;
    if (!backend) {
        if (ok) *ok = false;
        return frameTime;
    }

    ComputeSet computeSet = ComputeSet::Mandelbrot;
    switch (set) {
        case MandelbrotSet:    computeSet = ComputeSet::Mandelbrot; break;
        case JuliaSet:         computeSet = ComputeSet::Julia; break;
        case Buddhabrot:       computeSet = ComputeSet::Buddhabrot; break;
        case AntiBuddhabrot:   computeSet = ComputeSet::AntiBuddhabrot; break;
        case LogisticMap:      computeSet = ComputeSet::LogisticMap; break;
    }

    const unsigned samples = samplesPerPixel(
        w, h, endIter, computeSet == ComputeSet::AntiBuddhabrot);
    success = backend->run(computeSet, preceise, z0, c0, zoom,
                           begIter, endIter, samples, &frameTime);
    if (ok) *ok = success;
    return frameTime;
}