// copyright by letonga 2015

#pragma once
#ifndef window_H
#define window_H

#ifdef WIN32
	#include <QtWidgets/QMainWindow>
#else
	#include <QtGui/QMainWindow>
#endif

class window : public QMainWindow
{
	Q_OBJECT

public:
	window();
	virtual ~window();
};

#endif // window_H
