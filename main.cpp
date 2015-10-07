// copyright by letonga 2015

#ifdef WIN32
    #include <QtWidgets/QApplication>
#else
    #include <QtGui/QApplication>
#endif
#include "window.h"
#include "gpumandel.h"

int main(int argc, char** argv) {
	listDevices();
	QApplication app(argc, argv);
	window window;
	window.show();
	return app.exec();
}
