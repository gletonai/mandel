#pragma once
#ifndef GLWIDGET_H
#define GLWIDGET_H

// copyright by letonga 2015

#include "renderer.h"

#include <QtGlobal>
#include <QtWidgets>
#include <complex>

class GLWidget : public QWidget {
    Q_OBJECT

public:
    enum FractalType {MandelbrotSet, JuliaSet, Buddhabrot, AntiBuddhabrot, LogisticMap};

    GLWidget(
        QWidget *parent = nullptr,
        Qt::WindowFlags f = Qt::WindowFlags()
    );
    ~GLWidget();

    QSize minimumSizeHint() const;
    QSize sizeHint() const;

public slots:
    void useFloat();
    void useDouble();
    void useCudaBackend();
    void useVulkanBackend();
    void useCpuBackend();
    void selectMandelbrot();
    void selectJulia();
    void selectBuddha();
    void selectAntiBuddha();
    void selectLogisticMap();
    void resetVars();
    void toggleHud();
    void increaseQuality();
    void decreaseQuality();

signals:
    // Emitted when the renderer fell back to a different backend than the
    // menu selected (e.g. CUDA interop unavailable). 0 = CUDA, 1 = Vulkan.
    void backendChanged(int api);
    // Emitted when the active backend can or cannot run double precision.
    void doubleSupportChanged(bool supported);

protected slots:
    void makeObject();
    // Called when the renderer re-created the shared image; restarts a render.
    void restartRender();
    // Called once a resize has stopped changing.
    void settleResize();

protected:
    void resizeEvent(QResizeEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;

    float calculate(FractalType set, bool preceise, unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>&  c0, double zoom, unsigned begIter, unsigned endIter, bool* ok);
    // Orbits per pixel for a chunk: scaled by the iteration budget and the
    // resolution so the work stays roughly constant, then by the quality knob.
    unsigned samplesPerPixel(unsigned w, unsigned h, unsigned endIter, bool anti) const;
    void adjustQuality(bool up);
    void selectBackend(ComputeApi api);
    // Reflect the backend actually bound by the renderer in the GUI state.
    void syncBackendState();

    void updateHudOverlay();
    // Discard any in-flight result and restart rendering from iteration 0.
    void restartFractal();

    Renderer* m_renderer;

    QPoint m_lastPos;
    bool m_isMoving, m_isMovingSecondary, m_isChangingMaxIter;

    FractalType m_set;
    unsigned m_iter;
    unsigned m_iterPerFrame;
    unsigned m_maxIter;
    double m_quality;
    std::complex<double> m_z0;
    std::complex<double> m_c0;
    double m_zoom;
    double m_maxZoom;
    bool m_preceise;
    float m_frameTime;
    bool m_showHud;
    bool m_initialized;
    bool m_renderPending;
    bool m_resizing;
    int m_lastBackendApi;
    bool m_doubleSupportKnown;

    QFont m_font;
    int m_rowHeight;
    int m_titleColumnWidth;
    int m_columnWidth;
    QString m_hudStatus;
    QTimer m_hudTimer;

    QTimer m_timer;
    QTimer m_settleTimer;
};

#endif
