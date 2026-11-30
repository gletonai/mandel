cmake_minimum_required(VERSION 3.20)

# Project
project(mandel LANGUAGES CXX)

# C++17 for Qt6
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Qt6 packages
find_package(Qt6 REQUIRED COMPONENTS Core Widgets Gui)
find_package(Vulkan REQUIRED)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Compile GLSL shaders to SPIR-V and embed them as C arrays
find_program(GLSLC_EXECUTABLE glslc REQUIRED)
find_program(XXD_EXECUTABLE xxd REQUIRED)
set(SHADER_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fullscreen.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fullscreen.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hud.frag
)
set(SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${SHADER_SOURCES})
foreach(shader IN LISTS SHADER_SOURCES)
    get_filename_component(shader_name ${shader} NAME)
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.1
                -o ${SHADER_OUT}/${shader_name}.spv ${shader}
        RESULT_VARIABLE glslc_result
        ERROR_VARIABLE glslc_error)
    if(NOT glslc_result EQUAL 0)
        message(FATAL_ERROR "glslc failed for ${shader_name}: ${glslc_error}")
    endif()
    string(REPLACE "." "_" shader_var "${shader_name}_spv")
    execute_process(
        COMMAND ${XXD_EXECUTABLE} -i -n ${shader_var}
                ${SHADER_OUT}/${shader_name}.spv ${SHADER_OUT}/${shader_name}.spv.h
        RESULT_VARIABLE xxd_result)
    if(NOT xxd_result EQUAL 0)
        message(FATAL_ERROR "xxd failed for ${shader_name}")
    endif()
endforeach()

# Enable automoc for Qt
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

# Source files
set(SOURCES
    main.cpp
    window.cpp
    glwidget.cpp
)

# Header files
set(HEADERS
    window.h
    glwidget.h
    gpumandel.h
    renderer.h
)

list(APPEND SOURCES renderer_vulkan.cpp)
list(APPEND HEADERS renderer_vulkan.h)

# CUDA file
set(CUDA_SOURCES
    gpumandel.cu
)

# Find nvcc
set(CUDA_NVCC ${CUDAToolkit_NVCC_EXECUTABLE})

# CUDA architecture flags (Pascal 6.1 and newer, limited to what this nvcc
# supports). CUDA 13 dropped Maxwell/Pascal/Volta, so a hard-coded list
# containing compute_61/compute_70 breaks newer toolkits.
set(CUDA_WANTED_ARCHS 61 70 75 80 86 89 90)
execute_process(
    COMMAND ${CUDA_NVCC} --list-gpu-arch
    OUTPUT_VARIABLE CUDA_SUPPORTED_ARCHS
    ERROR_QUIET
    RESULT_VARIABLE CUDA_LIST_RESULT
)
set(CUDA_ARCH_FLAGS)
foreach(arch IN LISTS CUDA_WANTED_ARCHS)
    if(CUDA_LIST_RESULT EQUAL 0 AND
       NOT CUDA_SUPPORTED_ARCHS MATCHES "compute_${arch}([^0-9]|$)")
        continue()
    endif()
    list(APPEND CUDA_ARCH_FLAGS -gencode arch=compute_${arch},code=sm_${arch})
endforeach()
if(NOT CUDA_ARCH_FLAGS)
    message(FATAL_ERROR "nvcc supports none of: ${CUDA_WANTED_ARCHS}")
endif()
message(STATUS "CUDA architectures: ${CUDA_ARCH_FLAGS}")

# nvcc gets one -I per directory; CUDAToolkit_INCLUDE_DIRS is a list and
# cannot be interpolated as `-I${...}` (the second entry would become an
# input file argument).
set(CUDA_INCLUDE_FLAGS)
foreach(dir IN LISTS CUDAToolkit_INCLUDE_DIRS Vulkan_INCLUDE_DIRS)
    if(NOT "${dir}" STREQUAL "")
        list(APPEND CUDA_INCLUDE_FLAGS -I${dir})
    endif()
endforeach()

set(CUDA_DEFINES)

# Custom command to compile CUDA file
set(CUDA_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gpumandel.o)
add_custom_command(
    OUTPUT ${CUDA_OUTPUT}
    COMMAND ${CUDA_NVCC} -c ${CMAKE_CURRENT_SOURCE_DIR}/gpumandel.cu
            -o ${CUDA_OUTPUT}
            ${CUDA_INCLUDE_FLAGS}
            ${CUDA_DEFINES}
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
    ${Vulkan_INCLUDE_DIRS}
    ${SHADER_OUT}
)

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt6::Core
    Qt6::Widgets
    Qt6::Gui
    Vulkan::Vulkan
    ${CUDA_OUTPUT}
    CUDA::cudart
    CUDA::cuda_driver
)
