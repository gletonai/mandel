// copyright by letonga 2015

#include "glwidget.h"
#include "gpumandel.h"
#include <algorithm>
#include <cfloat>
#include <iostream>

GLWidget::GLWidget(QWidget *parent, QGLWidget *shareWidget)
    : QGLWidget(parent, shareWidget)
	, m_font("Currier", 10)
	, m_showHud(true)
	, m_texture(0), m_textureWidth(0), m_textureHeight(0)
	, m_lastPos(0,0), m_isMoving(false), m_isMovingSecondary(false), m_isChangingMaxIter(false)
	, m_set(MandelbrotSet)
	, m_maxIter(32), m_maxZoom(5.0), m_zoom(5.0), m_preceise(true), m_frameTime(0.0)
	, m_z0(0.0,0.0)
	, m_c0(0.0,0.0)
{
	QFontMetrics m(m_font);
	m_rowHeight = m.height();
	m_titleColumnWidth = m.width("Iterations: ");
	m_columnWidth = m.width("9.999999e+99+i*9.999999e+99");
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
	if (m_texture) {
		unregisterTexture(m_texture);
		m_texture = 0;
	}
	QDesktopWidget desktop;
	m_textureWidth = desktop.width();
	m_textureHeight = desktop.height();
	m_texture = registerTexture(m_textureWidth, m_textureHeight);
	makeObject();
}

void GLWidget::paintEvent(QPaintEvent *event) {
	if (m_showHud) {
		QPainter painter(this);
	//	painter.setPen(Qt::NoPen);
	//	painter.setBrush(Qt::NoBrush);
	//	painter.drawRect(rect());
		glPushAttrib(GL_ALL_ATTRIB_BITS);
		paintGL();
		glPopAttrib();
		drawHud(&painter);
	} else {
		QGLWidget::paintEvent(event);
	}
}

void GLWidget::drawHud(QPainter *painter) {
	QString msg;
	
	painter->setPen(Qt::white);
	painter->setFont(m_font);

	int x = 10;
	int y = 10;
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "z:");
	msg.sprintf("%g+i*%g", m_z0.real(), m_z0.imag());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "c:");
	msg.sprintf("%g+i*%g", m_c0.real(), m_c0.imag());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Zoom:");
	msg.sprintf("%g", m_maxZoom/m_zoom);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Iterations:");
	msg.sprintf("%u", m_maxIter);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;

	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Fps:");
	msg.sprintf("%3.2f", 1000.0f/m_frameTime);
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;

	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Kernel:");
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, m_preceise ? "double" : "float");
	y += m_rowHeight;
	
	painter->drawText(QRect(x, y, m_titleColumnWidth, m_rowHeight), Qt::AlignLeft, "Area:");
	msg.sprintf("%ux%u", width(), height());
	painter->drawText(QRect(x+m_titleColumnWidth, y, m_columnWidth, m_rowHeight), Qt::AlignLeft, msg);
	y += m_rowHeight;
}

void GLWidget::paintGL() {
	glClearColor(0.0f,0.0f,0.0f,0.0f);
	glEnable(GL_TEXTURE_2D);
	glDisable(GL_LIGHTING);
	glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glLoadIdentity();
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	glBindTexture(GL_TEXTURE_2D, m_texture);
    glColor4f(1.0f,1.0f,1.0f,1.0f);
	glBegin(GL_QUADS);
		glTexCoord2f(0.0f, height()/(float)m_textureHeight);
		glVertex2f(0.0f, height());
		
		glTexCoord2f(width()/(float)m_textureWidth, height()/(float)m_textureHeight);
		glVertex2f(width(), height());
		
		glTexCoord2f(width()/(float)m_textureWidth, 0.0f);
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
	makeObject();
}

void GLWidget::useFloat() {
	m_preceise = false;
	makeObject();
	update();
}

void GLWidget::useDouble() {
	m_preceise = true;
	makeObject();
	update();
}

void GLWidget::selectMandelbrot() {
	m_set = MandelbrotSet;
	makeObject();
	update();
}

void GLWidget::selectJulia() {
	m_set = JuliaSet;
	makeObject();
	update();
}

void GLWidget::selectBuddha() {
	m_set = BuddhaBrot;
	makeObject();
	update();
}

void GLWidget::selectAntiBuddha() {
	m_set = AntiBuddhaBrot;
	makeObject();
	update();
}

void GLWidget::selectLogisticMap() {
	m_set = LogisticMap;
	makeObject();
	update();
}

void GLWidget::resetVars() {
	m_z0 = std::complex<double>(0.0,0.0);
	m_c0 = std::complex<double>(0.0,0.0);
	m_zoom = m_maxZoom;
	makeObject();
	update();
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
	} else if (button == Qt::MidButton) {
		m_isChangingMaxIter = true;
	} else if (button == Qt::RightButton) {
		m_isMovingSecondary = true;
	}
}

void GLWidget::mouseMoveEvent(QMouseEvent *event) {
    int dx = event->x() - m_lastPos.x();
    int dy = event->y() - m_lastPos.y();
	if (m_isMoving || m_isMovingSecondary) {
		int D = std::max(width(), height());
		switch (m_set) {
			case MandelbrotSet:
			case BuddhaBrot:
			case AntiBuddhaBrot:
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
		makeObject();
		update();
	}
    m_lastPos = event->pos();
}

void GLWidget::mouseReleaseEvent(QMouseEvent *event) {
	const Qt::MouseButton& button = event->button();
	if (button == Qt::LeftButton) {
		m_isMoving = false;
	} else if (button == Qt::MidButton) {
		m_isChangingMaxIter = false;
	} else if (button == Qt::RightButton) {
		m_isMovingSecondary = false;
	} else if (button == Qt::XButton1) {
		m_maxIter -= (m_maxIter>>2);
		makeObject();
		update();
	} else if (button == Qt::XButton2) {
		m_maxIter += (m_maxIter>>1);
		makeObject();
		update();
	}
}

void GLWidget::wheelEvent(QWheelEvent *event) {
	if (m_isChangingMaxIter) {
		if (event->delta() > 0) m_maxIter += (m_maxIter>>1);
		else m_maxIter -= (m_maxIter>>2);
		makeObject();
		update();
	} else {
		double d = 0.001*(double)event->delta();
		int minDim = std::min(width(), height());
		double limit = .5*minDim*(m_preceise ? DBL_EPSILON : double(FLT_EPSILON));
		m_zoom *= (1.0 - d);
		if (m_zoom > m_maxZoom)	m_zoom = m_maxZoom;
		if (m_zoom < limit) m_zoom = limit;
		makeObject();
		update();
	}
}

void GLWidget::makeObject() {
	if (m_preceise) {
		switch (m_set) {
			case MandelbrotSet:
				runMandelbrot<double>(width(), height(), m_z0, m_c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case JuliaSet:
				runJulia<double>(width(), height(), m_z0, m_c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case BuddhaBrot:
				runBuddha<double>(width(), height(), m_z0, m_c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case AntiBuddhaBrot:
				runAntiBuddha<double>(width(), height(), m_z0, m_c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case LogisticMap:
				runLogisticMap<double>(width(), height(), m_z0, m_c0, m_zoom, m_maxIter, &m_frameTime);
				break;
		}
	} else {
		std::complex<float> z0(m_z0.real(), m_z0.imag());
		std::complex<float> c0(m_c0.real(), m_c0.imag());
		switch (m_set) {
			case MandelbrotSet:
				runMandelbrot<float>(width(), height(), z0, c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case JuliaSet:
				runJulia<float>(width(), height(), z0, c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case BuddhaBrot:
				runBuddha<float>(width(), height(), z0, c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case AntiBuddhaBrot:
				runBuddha<float>(width(), height(), z0, c0, m_zoom, m_maxIter, &m_frameTime);
				break;
			case LogisticMap:
				runLogisticMap<float>(width(), height(), z0, c0, m_zoom, m_maxIter, &m_frameTime);
				break;
		}
	}
}

#ifndef WIN32
    #include "glwidget.moc"
#endif
