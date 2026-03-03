// copyright by letonga 2015

#include <algorithm>
#include <cfloat>
#include <iostream>
#include <QScreen>
#include <QGuiApplication>
#include "gpumandel.h"
#include "glwidget.h"

GLWidget::GLWidget(QWidget *parent, Qt::WindowFlags f)
    : QOpenGLWidget(parent, f)
	, m_font("Currier", 10)
	, m_showHud(true)
	, m_texture(0)
	, m_textureWidth(0)
	, m_textureHeight(0)
	, m_lastPos(0,0)
	, m_isMoving(false)
	, m_isMovingSecondary(false)
	, m_isChangingMaxIter(false)
	, m_set(MandelbrotSet)
	, m_iter(0)
	, m_iterPerFrame(32)
	, m_maxIter(32)
	, m_maxZoom(5.0)
	, m_zoom(5.0)
	, m_preceise(true)
	, m_frameTime(0.0)
	, m_z0(0.0,0.0)
	, m_c0(0.0,0.0)
{
	QFontMetrics m(m_font);
	m_rowHeight = m.height();
	m_titleColumnWidth = m.horizontalAdvance("Iterations: ");
	m_columnWidth = m.horizontalAdvance("9.999999e+99+i*9.999999e+99");
	
	connect(&m_timer, SIGNAL(timeout()), this, SLOT(makeObject()));
}

GLWidget::~GLWidget() {
	if (m_texture) {
		unregisterTexture(m_texture);
		m_texture = 0;
	}
}

QSize GLWidget::minimumSizeHint() const {
    return QSize(320, 256);
}

QSize GLWidget::sizeHint() const {
    return QSize(640, 512);
}

void GLWidget::initializeGL() {
	initializeOpenGLFunctions();
	if (m_texture) {
		unregisterTexture(m_texture);
		m_texture = 0;
	}
	QScreen *screen = QGuiApplication::primaryScreen();
	m_textureWidth = screen->geometry().width();
	m_textureHeight = screen->geometry().height();
	m_texture = registerTexture(m_textureWidth, m_textureHeight);
	m_iter = 0;
	makeObject();
}

void GLWidget::paintEvent(QPaintEvent *event) {
	if (m_showHud) {
		QPainter painter(this);
		paintGL();
		drawHud(&painter);
	} else {
		QOpenGLWidget::paintEvent(event);
	}
}

void GLWidget::drawHud(QPainter *painter) {
	QString msg;
	
	painter->setPen(Qt::white);
	painter->setFont(m_font);

	int x = 10;
	int y = 10;
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "z:");
	msg = QString::asprintf("%g+i*%g", m_z0.real(), m_z0.imag());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "c:");
	msg = QString::asprintf("%g+i*%g", m_c0.real(), m_c0.imag());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Zoom:");
	msg = QString::asprintf("%g", m_maxZoom/m_zoom);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Iterations:");
	if (m_iter < m_maxIter)	msg = QString::asprintf("%u %3.1f%%", m_maxIter, 100*m_iter/float(m_maxIter));
	else					msg = QString::asprintf("%u", m_maxIter);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;

	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Fps:");
	msg = QString::asprintf("%3.2f", 1000.0f/m_frameTime);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;

	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Kernel:");
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, m_preceise ? "double" : "float");
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Area:");
	msg = QString::asprintf("%ux%u", width(), height());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
}

void GLWidget::paintGL() {
	glClearColor(0.0f,0.0f,0.0f,1.0f);
	glEnable(GL_TEXTURE_2D);
	glDisable(GL_LIGHTING);
	glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);

	glLoadIdentity();
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	glBindTexture(GL_TEXTURE_2D, m_texture);
	glColor4f(1.0f,1.0f,1.0f,1.0f);

	// Calculate texture coordinates to display the portion matching widget size
	float texCoordX = (float)width() / (float)m_textureWidth;
	float texCoordY = (float)height() / (float)m_textureHeight;

	// Clamp texture coordinates to valid range
	texCoordX = std::min(texCoordX, 1.0f);
	texCoordY = std::min(texCoordY, 1.0f);

	glBegin(GL_QUADS);
		glTexCoord2f(0.0f, texCoordY);
		glVertex2f(0.0f, height());

		glTexCoord2f(texCoordX, texCoordY);
		glVertex2f(width(), height());

		glTexCoord2f(texCoordX, 0.0f);
		glVertex2f(width(), 0.0f);

		glTexCoord2f(0.0f, 0.0f);
		glVertex2f(0.0f, 0.0f);
	glEnd();
	glBindTexture(GL_TEXTURE_2D, 0);
}

void GLWidget::resizeGL(int width, int height) {
	glViewport(0,0,width,height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, width, 0, height, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
	m_iter = 0;
	makeObject();
}

void GLWidget::useFloat() {
	m_preceise = false;
	m_iter = 0;
	makeObject();
}

void GLWidget::useDouble() {
	m_preceise = true;
	m_iter = 0;
	makeObject();
}

void GLWidget::selectMandelbrot() {
	m_set = MandelbrotSet;
	m_iter = 0;
	makeObject();
}

void GLWidget::selectJulia() {
	m_set = JuliaSet;
	m_iter = 0;
	makeObject();
}

void GLWidget::selectBuddha() {
	m_set = Buddhabrot;
	m_iter = 0;
	makeObject();
}

void GLWidget::selectAntiBuddha() {
	m_set = AntiBuddhabrot;
	m_iter = 0;
	makeObject();
}

void GLWidget::selectLogisticMap() {
	m_set = LogisticMap;
	m_iter = 0;
	makeObject();
}

void GLWidget::resetVars() {
	m_z0 = std::complex<double>(0.0,0.0);
	m_c0 = std::complex<double>(0.0,0.0);
	m_zoom = m_maxZoom;
	m_iter = 0;
	makeObject();
}

void GLWidget::toggleHud() {
	m_showHud = !m_showHud;
	update();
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
                    m_c0 += std::complex<double>(m_zoom*-dx/D, m_zoom*dy/D);
				} else {
                    m_z0 += std::complex<double>(m_zoom*dx/D, m_zoom*-dy/D);
				}
				break;
			case JuliaSet:
				if (m_isMovingSecondary) {
                    m_c0 += std::complex<double>(m_zoom*dx/D, m_zoom*-dy/D);
				} else {
                    m_z0 += std::complex<double>(m_zoom*-dx/D, m_zoom*dy/D);
				}
				break;
		}
		m_iter = 0;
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
		m_maxIter -= (m_maxIter>>2);
		makeObject();
	} else if (button == Qt::XButton2) {
		m_maxIter += (m_maxIter>>1);
		makeObject();
	}
}

void GLWidget::wheelEvent(QWheelEvent *event) {
	int delta = event->angleDelta().y();
	if (m_isChangingMaxIter) {
		if (delta > 0) m_maxIter += (m_maxIter>>1);
		else m_maxIter -= (m_maxIter>>2);
		makeObject();
	} else {
		double d = 0.001*(double)delta;
		int minDim = std::min(width(), height());
		double limit = .5*minDim*(m_preceise ? DBL_EPSILON : double(FLT_EPSILON));
		m_zoom *= (1.0 - d);
		if (m_zoom > m_maxZoom)	m_zoom = m_maxZoom;
		if (m_zoom < limit) m_zoom = limit;
		m_iter = 0;
		makeObject();
	}
}

void GLWidget::makeObject() {
	unsigned di = std::min(m_iterPerFrame, m_maxIter - m_iter);
	float ft = calculate(m_set, m_preceise, width(), height(), m_z0, m_c0, m_zoom, m_iter, m_iter + di);
	if (di == m_iterPerFrame) {
		m_frameTime = ft;
	}
	m_iter += di;
	update();
	if (m_iter < m_maxIter) {
		m_timer.setSingleShot(true);
		m_timer.setInterval(int(1000/60.f+.5f));
		m_timer.start();
	}
}

float GLWidget::calculate(FractalType set, bool preceise, unsigned w, unsigned h, const std::complex<double>& z0, const std::complex<double>&  c0, double zoom, unsigned begIter, unsigned endIter) {
	float frameTime = 0.f;
	if (preceise) {
		switch (set) {
			case MandelbrotSet:
				runMandelbrot<double>(w, h, z0, c0, zoom, begIter, endIter, &frameTime);
				break;
			case JuliaSet:
				runJulia<double>(w, h, z0, c0, zoom, begIter, endIter, &frameTime);
				break;
			case Buddhabrot:
				runBuddha<double>(w, h, z0, c0, zoom, begIter, endIter, &frameTime);
				break;
			case AntiBuddhabrot:
				runAntiBuddha<double>(w, h, z0, c0, zoom, begIter, endIter, &frameTime);
				break;
			case LogisticMap:
				runLogisticMap<double>(w, h, z0, c0, zoom, begIter, endIter, &frameTime);
				break;
		}
	} else {
		std::complex<float> z0f(z0.real(), z0.imag());
		std::complex<float> c0f(c0.real(), c0.imag());
		switch (set) {
			case MandelbrotSet:
				runMandelbrot<float>(w, h, z0f, c0f, zoom, begIter, endIter, &frameTime);
				break;
			case JuliaSet:
				runJulia<float>(w, h, z0f, c0f, zoom, begIter, endIter, &frameTime);
				break;
			case Buddhabrot:
				runBuddha<float>(w, h, z0f, c0f, zoom, begIter, endIter, &frameTime);
				break;
			case AntiBuddhabrot:
				runAntiBuddha<float>(w, h, z0f, c0f, zoom, begIter, endIter, &frameTime);
				break;
			case LogisticMap:
				runLogisticMap<float>(w, h, z0f, c0f, zoom, begIter, endIter, &frameTime);
				break;
		}
	}
	return frameTime;
}

