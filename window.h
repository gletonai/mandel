#pragma once
#ifndef window_H
#define window_H

// copyright by letonga 2015

#include <QtGlobal>
#if QT_VERSION >= QT_VERSION_CHECK(5,0,0)
	#include <QtWidgets>
#else
	#include <QtGui>
#endif

class window : public QMainWindow
{
	Q_OBJECT
	
public slots:
	void toggleFullScreen();

public:
	window();
	virtual ~window();
	
protected:
	virtual void keyReleaseEvent(QKeyEvent*);
};

#endif // window_H
