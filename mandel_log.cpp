// copyright by letonga 2015

#include "mandel_log.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

static void ensureParentDir(const char* filePath) {
    if (!filePath) return;
    std::string path(filePath);
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return;
    const std::string dir = path.substr(0, slash);
    std::string current;
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            current = dir.substr(0, i);
            if (!current.empty()) ::mkdir(current.c_str(), 0777);
        }
    }
}

void mandelLog(const char* fmt, ...) {
    const char* path = std::getenv("MANDEL_DEBUG_LOG");
    if (!path || !*path) return;
    ensureParentDir(path);
    FILE* f = std::fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(f, fmt, ap);
    va_end(ap);
    std::fputc('\n', f);
    std::fclose(f);
}
