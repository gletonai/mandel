# copyright by letonga 2015

cmake_minimum_required(VERSION 2.8.12)
project(mandel)

set(CMAKE_AUTOMOC ON)
set(CMAKE_INCLUDE_CURRENT_DIR ON)
find_package(CUDA REQUIRED)
find_package(OpenGL REQUIRED)
find_package(Qt5Widgets REQUIRED)
find_package(Qt5OpenGL REQUIRED)
add_definitions(${Qt5Widgets_DEFINITIONS})
add_definitions(${Qt5OpenGL_DEFINITIONS})

if(WIN32)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} /SUBSYSTEM:WINDOWS")
endif()

include(FindCUDA)
include_directories(${Qt5Widgets_INCLUDE_DIRS} ${Qt5OpenGL_INCLUDE_DIRS} ${OPENGL_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${Qt5Widgets_EXECUTABLE_COMPILE_FLAGS} ${Qt5OpenGL_EXECUTABLE_COMPILE_FLAGS}")
set(mandel_SRCS glwidget.cpp window.cpp main.cpp gpumandel.cu)

if(WIN32)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:x64 /Ox /Wall")
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --compiler-options -lineinfo -use_fast_math -Xptxas -dlcm=cg")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -O2 -march=native -Wall")
    set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --compiler-options -fno-strict-aliasing -lineinfo -use_fast_math -Xptxas -dlcm=cg")
endif()

#set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_20,code=sm_21")
#set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_30,code=sm_30")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_35,code=sm_35")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_50,code=sm_50")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_50,code=sm_52")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_60,code=sm_60")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -gencode arch=compute_60,code=sm_61")

if(WIN32)
    cuda_add_executable(mandel WIN32 ${mandel_SRCS} ${CUDA_SOURCES})
else()
    cuda_add_executable(mandel ${mandel_SRCS} ${CUDA_SOURCES})
endif()

qt5_use_modules(mandel Widgets OpenGL)
target_link_libraries(mandel ${Qt5Widgets_LIBRARIES} ${Qt5OpenGL_LIBRARIES} ${CUDA_LIBRARIES} ${OPENGL_gl_LIBRARY})
install(TARGETS mandel RUNTIME DESTINATION bin)
