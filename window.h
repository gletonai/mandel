#pragma once
#ifndef window_H
#define window_H

// copyright by letonga 2015

#include <QtGlobal>
#include <QtWidgets>

class window : public QMainWindow
{
	Q_OBJECT
	
public slots:
	void toggleFullScreen();
	void onBackendChanged(int api);
	void onDoubleSupportChanged(bool supported);

public:
	window();
	virtual ~window();

protected:
	virtual void keyPressEvent(QKeyEvent*);
	virtual void keyReleaseEvent(QKeyEvent*);

private:
	QAction* m_quitAction = nullptr;
	QAction* m_floatAction = nullptr;
	QAction* m_doubleAction = nullptr;
	QAction* m_cudaAction = nullptr;
	QAction* m_vulkanAction = nullptr;
	QAction* m_cpuAction = nullptr;
	QAction* m_hudAction = nullptr;
	QAction* m_mandelbrotAction = nullptr;
	QAction* m_juliaAction = nullptr;
	QAction* m_buddhaAction = nullptr;
	QAction* m_antiBuddhaAction = nullptr;
	QAction* m_logisticAction = nullptr;
	QAction* m_resetAction = nullptr;
	QAction* m_qualityUpAction = nullptr;
	QAction* m_qualityDownAction = nullptr;
	QAction* m_fullScreenAction = nullptr;
};

#endif // window_H
