// copyright by letonga 2015

#ifdef WIN32
    #include <Windows.h>
    #include <QtWidgets/QLabel>
    #include <QtWidgets/QMenu>
    #include <QtWidgets/QMenuBar>
    #include <QtWidgets/QAction>
#else
    #include <QtGui/QLabel>
    #include <QtGui/QMenu>
    #include <QtGui/QMenuBar>
    #include <QtGui/QAction>
#endif
#include "window.h"
#include "glwidget.h"

window::window() {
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
		
		QAction* resetAction = new QAction("Reset", this);
		resetAction->setShortcut(QKeySequence(Qt::Key_R));
		connect(resetAction, SIGNAL(triggered()), glw, SLOT(resetVars()));

		QMenu *m = mb->addMenu("View");
		m->addAction(hudAction);
		m->addAction(mandelbrotAction);
		m->addAction(juliaAction);
		m->addAction(buddhaAction);
		m->addAction(resetAction);
	}	
}

window::~window() {
}

#ifndef WIN32
    #include "window.moc"
#endif
