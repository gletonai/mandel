# copyright by letonga 2015

cmake_minimum_required(VERSION 2.8)
project(mandel)

if(WIN32)
	set(CMAKE_AUTOMOC ON)
	set(CMAKE_INCLUDE_CURRENT_DIR ON)
	find_package(Qt5Widgets REQUIRED)
    find_package(Qt5OpenGL REQUIRED)
	add_definitions(${Qt5Widgets_DEFINITIONS})
	add_definitions(${Qt5OpenGL_DEFINITIONS})
else()
	find_package(Qt4 REQUIRED)
endif()
find_package(CUDA REQUIRED)
find_package(OpenGL REQUIRED)

include(FindCUDA)
if(WIN32)
	include_directories(${Qt5Widgets_INCLUDE_DIRS} ${Qt5OpenGL_INCLUDE_DIRS}${OPENGL_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${Qt5Widgets_EXECUTABLE_COMPILE_FLAGS} ${Qt5OpenGL_EXECUTABLE_COMPILE_FLAGS}")
else()
	include_directories(${QT_INCLUDES} ${OPENGL_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
endif()

set(mandel_SRCS glwidget.cpp window.cpp main.cpp gpumandel.cu)

#list(APPEND CMAKE_CXX_FLAGS "-std=c++0x -O3 -ffast-math -Wall")
#list(APPEND CUDA_NVCC_FLAGS --compiler-options -fno-strict-aliasing -lineinfo -use_fast_math -Xptxas -dlcm=cg)
#list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_20,code=sm_20)
#list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_30,code=sm_30)
#list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_35,code=sm_35)

cuda_add_executable(mandel ${mandel_SRCS} ${CUDA_SOURCES})
if(WIN32)
	qt5_use_modules(mandel Widgets OpenGL)
	target_link_libraries(mandel ${Qt5Widgets_LIBRARIES} ${Qt5OpenGL_LIBRARIES} ${CUDA_LIBRARIES} ${OPENGL_gl_LIBRARY})
else()
	qt4_automoc(${mandel_SRCS})
	target_link_libraries(mandel ${QT_QTCORE_LIBRARY} ${QT_QTGUI_LIBRARY} ${QT_QTOPENGL_LIBRARY} ${CUDA_LIBRARIES} ${OPENGL_gl_LIBRARY})
endif()

install(TARGETS mandel RUNTIME DESTINATION bin)
