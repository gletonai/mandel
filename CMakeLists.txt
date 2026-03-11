cmake_minimum_required(VERSION 3.20)

# Project
project(mandel LANGUAGES CXX)

# C++17 for Qt6
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Qt6 packages
find_package(Qt6 REQUIRED COMPONENTS Core Widgets OpenGLWidgets OpenGL)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Enable automoc for Qt
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

# Source files
set(SOURCES
    main.cpp
    window.cpp
    glwidget.cpp
    resources.qrc
)

# Header files
set(HEADERS
    window.h
    glwidget.h
    gpumandel.h
)

# CUDA file
set(CUDA_SOURCES
    gpumandel.cu
)

# Find nvcc
set(CUDA_NVCC ${CUDAToolkit_NVCC_EXECUTABLE})

# CUDA architecture flags (Pascal 6.1 and newer)
set(CUDA_ARCH_FLAGS
    -gencode arch=compute_61,code=sm_61
    -gencode arch=compute_70,code=sm_70
    -gencode arch=compute_75,code=sm_75
    -gencode arch=compute_80,code=sm_80
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
    -gencode arch=compute_90,code=sm_90
)

# Custom command to compile CUDA file
set(CUDA_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gpumandel.o)
add_custom_command(
    OUTPUT ${CUDA_OUTPUT}
    COMMAND ${CUDA_NVCC} -c ${CMAKE_CURRENT_SOURCE_DIR}/gpumandel.cu
            -o ${CUDA_OUTPUT}
            -I${CUDAToolkit_INCLUDE_DIRS}
            ${CUDA_ARCH_FLAGS}
            -std=c++17
            --expt-relaxed-constexpr
            -Xcompiler -fPIC
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gpumandel.cu
    COMMENT "Compiling CUDA source gpumandel.cu"
)

add_custom_target(cuda_compile DEPENDS ${CUDA_OUTPUT})

# Add executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})
add_dependencies(${PROJECT_NAME} cuda_compile)

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt6::Core
    Qt6::Widgets
    Qt6::OpenGLWidgets
    Qt6::OpenGL
    ${CUDA_OUTPUT}
    CUDA::cudart
    CUDA::cuda_driver
)
