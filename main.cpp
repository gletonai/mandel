// copyright by letonga 2015

#include <QtGui/QApplication>
#include "window.h"
#include "gpumandel.h"

int main(int argc, char** argv) {
	listDevices();
	QApplication app(argc, argv);
	window window;
	window.show();
	return app.exec();
}
