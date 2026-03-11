// copyright by letonga 2015

#include "window.h"
#include "gpumandel.h"

#ifdef WIN32
#include <Windows.h>
int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, char*, int nShowCmd)
#else
int main(int argc, char** argv)
#endif
{
#ifdef WIN32
	int argc = 0;
	char **argv = NULL;
#endif
	listDevices();
	QApplication app(argc, argv);
	app.setWindowIcon(QIcon::fromTheme("mandel"));
	window window;
	window.show();
	return app.exec();
}
