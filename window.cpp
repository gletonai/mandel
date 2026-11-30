// copyright by letonga 2015

#include "window.h"
#include "glwidget.h"
#include <QSurfaceFormat>

window::window() {
	QSurfaceFormat fmt;
	fmt.setSamples(4);
	QSurfaceFormat::setDefaultFormat(fmt);
    GLWidget *glw = new GLWidget(this);
    setCentralWidget(glw);
	
	QMenuBar *mb = menuBar();
	
	{
		QAction* quitAction = new QAction("Quit", this);
		quitAction->setShortcut(QKeySequence(Qt::Key_Q));
		connect(quitAction, SIGNAL(triggered()), SLOT(close()) );
		mb->addMenu("File")->addAction(quitAction);
	}
	{
		QAction* fltAction = new QAction("Float", this);
		fltAction->setShortcut(QKeySequence(Qt::Key_F));
		connect(fltAction, SIGNAL(triggered()), glw, SLOT(useFloat()));
		
		QAction* dblAction = new QAction("Double", this);
		dblAction->setShortcut(QKeySequence(Qt::Key_D));
		connect(dblAction, SIGNAL(triggered()), glw, SLOT(useDouble()));
		
		QMenu* m = mb->addMenu("Kernel");
		m->addAction(fltAction);
		m->addAction(dblAction);
	}
	{
		QAction* hudAction = new QAction("Toggle Hud", this);
		hudAction->setShortcut(QKeySequence(Qt::Key_H));
		connect(hudAction, SIGNAL(triggered()), glw, SLOT(toggleHud()));
		
		QAction* mandelbrotAction = new QAction("Mandelbrot set", this);
		mandelbrotAction->setShortcut(QKeySequence(Qt::Key_M));
		connect(mandelbrotAction, SIGNAL(triggered()), glw, SLOT(selectMandelbrot()));
		
		QAction* juliaAction = new QAction("Julia set", this);
		juliaAction->setShortcut(QKeySequence(Qt::Key_J));
		connect(juliaAction, SIGNAL(triggered()), glw, SLOT(selectJulia()));
		
		QAction* buddhaAction = new QAction("BuddhaBrot", this);
		buddhaAction->setShortcut(QKeySequence(Qt::Key_B));
		connect(buddhaAction, SIGNAL(triggered()), glw, SLOT(selectBuddha()));
		
		QAction* antiBuddhaAction = new QAction("Anti-BuddhaBrot", this);
		antiBuddhaAction->setShortcut(QKeySequence(Qt::Key_A));
		connect(antiBuddhaAction, SIGNAL(triggered()), glw, SLOT(selectAntiBuddha()));
		
		QAction* logisticMapAction = new QAction("LogisticMap", this);
		logisticMapAction->setShortcut(QKeySequence(Qt::Key_L));
		connect(logisticMapAction, SIGNAL(triggered()), glw, SLOT(selectLogisticMap()));
		
		QAction* resetAction = new QAction("Reset", this);
		resetAction->setShortcut(QKeySequence(Qt::Key_R));
		connect(resetAction, SIGNAL(triggered()), glw, SLOT(resetVars()));

		QAction* fullScreenAction = new QAction("Full Screen", this);
//		fullScreenAction->setShortcut(QKeySequence(Qt::Key_F11));
		connect(fullScreenAction, SIGNAL(triggered()), this, SLOT(toggleFullScreen()));

		QMenu *m = mb->addMenu("View");
		m->addAction(hudAction);
		m->addAction(mandelbrotAction);
		m->addAction(juliaAction);
		m->addAction(buddhaAction);
		m->addAction(antiBuddhaAction);
		m->addAction(logisticMapAction);
		m->addAction(resetAction);
		m->addAction(fullScreenAction);
	}

	// The fractal is rendered inside an embedded QWindow (QVulkanWindow), so
	// the usual window-scoped shortcuts would never see the key events.
	for (QAction* action : findChildren<QAction*>()) {
		if (!action->shortcut().isEmpty())
			action->setShortcutContext(Qt::ApplicationShortcut);
	}
}

window::~window() {
}

void window::toggleFullScreen() {
	if (!isFullScreen()) {
		showFullScreen();
		menuBar()->setHidden(true);
	} else {
		showNormal();
		menuBar()->setHidden(false);
	}
}

void window::keyReleaseEvent(QKeyEvent* event)
{
    QWidget::keyReleaseEvent(event);
	if (event->key() == Qt::Key_F11) {
		toggleFullScreen();
	}
}

