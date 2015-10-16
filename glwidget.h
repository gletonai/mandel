#pragma once
#ifndef GLWIDGET_H
#define GLWIDGET_H

// copyright by letonga 2015

#include <QtGlobal>
#if QT_VERSION >= QT_VERSION_CHECK(5,0,0)
	#include <QtWidgets>
#else
	#include <QtGui>
#endif
#include <QtOpenGL>
#include <complex>

class GLWidget : public QGLWidget
{
	Q_OBJECT

public:
	enum FractalType {MandelbrotSet, JuliaSet, Buddhabrot, AntiBuddhabrot, LogisticMap};
	
	GLWidget(
		const QGLFormat &format, 
		QWidget *parent = NULL, 
		const QGLWidget *shareWidget = NULL, 
		Qt::WindowFlags f = 0
	);
    virtual ~GLWidget();

    QSize minimumSizeHint() const;
    QSize sizeHint() const;
	
public slots:
	void useFloat();
	void useDouble();
	void selectMandelbrot();
	void selectJulia();
	void selectBuddha();
	void selectAntiBuddha();
	void selectLogisticMap();
	void resetVars();
	void toggleHud();
	
protected slots:
	void makeObject();
	
protected:
	void paintEvent(QPaintEvent *event);
	void drawHud(QPainter *painter);
	void initializeGL();
	void paintGL();
    void resizeGL(int width, int height);

	void mousePressEvent(QMouseEvent *event);
    void mouseMoveEvent(QMouseEvent *event);
    void mouseReleaseEvent(QMouseEvent *event);
	void wheelEvent(QWheelEvent *event);
	
	static float calculate(FractalType set, bool preceise, unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>&  c0, double zoom, unsigned begIter, unsigned endIter);
	
	QFont	m_font;
	int 	m_rowHeight;
	int 	m_titleColumnWidth;
	int 	m_columnWidth;
	bool	m_showHud;
	
	GLuint	m_textureWidth;
	GLuint	m_textureHeight;
	GLint	m_texture;
    QPoint	m_lastPos;
	bool	m_isMoving, m_isMovingSecondary, m_isChangingMaxIter;

	FractalType				m_set;
	unsigned				m_iter;
	unsigned				m_iterPerFrame;
	unsigned				m_maxIter;
	std::complex<double>	m_z0;
	std::complex<double>	m_c0;
	double					m_zoom;
	double					m_maxZoom;
	bool					m_preceise;
	float					m_frameTime;
	
	QTimer	m_timer;
};

#endif
