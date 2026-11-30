// copyright by letonga 2015

#include "window.h"
#if defined(MANDEL_HAVE_CUDA)
#include "gpumandel.h"
#endif

#include <cstdio>
#include <cstring>

#ifndef MANDEL_VERSION
#define MANDEL_VERSION "unknown"
#endif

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
	if (argc > 1 && std::strcmp(argv[1], "--version") == 0) {
		std::printf("mandel %s\n", MANDEL_VERSION);
		return 0;
	}
#if defined(MANDEL_HAVE_CUDA)
	listDevices();
#endif
	QApplication app(argc, argv);
	window window;
	window.show();
	return app.exec();
}
