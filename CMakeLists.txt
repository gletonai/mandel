cmake_minimum_required(VERSION 3.20)

# Project
project(mandel VERSION 1.3.0 LANGUAGES CXX)

# C++17 for Qt6
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compute backends to build: any of CUDA, VULKAN, CPU (OpenMP).
#   cmake -DMANDEL_BACKENDS="VULKAN"     # portable GPU, no CUDA toolkit
#   cmake -DMANDEL_BACKENDS="CUDA"       # NVIDIA GPU
#   cmake -DMANDEL_BACKENDS="CPU"        # OpenMP only
#   cmake -DMANDEL_BACKENDS="CUDA;VULKAN;CPU" # all (default)
set(MANDEL_BACKENDS "CUDA;VULKAN;CPU" CACHE STRING
    "Compute backends to build (CUDA, VULKAN, CPU, or a ;-list)")
set_property(CACHE MANDEL_BACKENDS PROPERTY STRINGS
    "CUDA" "VULKAN" "CPU" "CUDA;VULKAN;CPU")

set(_mandel_backends "")
foreach(backend IN LISTS MANDEL_BACKENDS)
    string(TOUPPER "${backend}" backend_upper)
    if(backend_upper STREQUAL "CUDA" OR backend_upper STREQUAL "VULKAN" OR
       backend_upper STREQUAL "CPU")
        list(APPEND _mandel_backends ${backend_upper})
    else()
        message(FATAL_ERROR
            "Unknown compute backend '${backend}'. Use CUDA, VULKAN and/or CPU.")
    endif()
endforeach()
list(REMOVE_DUPLICATES _mandel_backends)
list(LENGTH _mandel_backends MANDEL_BACKEND_COUNT)
if(MANDEL_BACKEND_COUNT EQUAL 0)
    message(FATAL_ERROR "MANDEL_BACKENDS is empty; enable CUDA, VULKAN and/or CPU")
endif()

set(MANDEL_ENABLE_CUDA OFF)
set(MANDEL_ENABLE_VULKAN OFF)
set(MANDEL_ENABLE_CPU OFF)
if("CUDA" IN_LIST _mandel_backends)
    set(MANDEL_ENABLE_CUDA ON)
endif()
if("VULKAN" IN_LIST _mandel_backends)
    set(MANDEL_ENABLE_VULKAN ON)
endif()
if("CPU" IN_LIST _mandel_backends)
    set(MANDEL_ENABLE_CPU ON)
endif()

# Find Qt6 packages
find_package(Qt6 REQUIRED COMPONENTS Core Widgets Gui)
find_package(Vulkan REQUIRED)

if(MANDEL_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(NOT CUDAToolkit_FOUND)
        list(REMOVE_ITEM _mandel_backends CUDA)
        list(LENGTH _mandel_backends MANDEL_BACKEND_COUNT)
        if(MANDEL_BACKEND_COUNT EQUAL 0)
            message(FATAL_ERROR
                "CUDA was requested but the CUDA toolkit was not found.\n"
                "Install the toolkit or configure with -DMANDEL_BACKENDS=VULKAN.")
        endif()
        message(WARNING
            "CUDA toolkit not found; building only: ${_mandel_backends}")
        set(MANDEL_ENABLE_CUDA OFF)
    endif()
endif()

if(MANDEL_ENABLE_CPU)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(NOT OpenMP_CXX_FOUND)
        list(REMOVE_ITEM _mandel_backends CPU)
        list(LENGTH _mandel_backends MANDEL_BACKEND_COUNT)
        if(MANDEL_BACKEND_COUNT EQUAL 0)
            message(FATAL_ERROR
                "CPU was requested but OpenMP was not found. Install an OpenMP\n"
                "capable compiler or configure without CPU.")
        endif()
        message(WARNING
            "OpenMP not found; building only: ${_mandel_backends}")
        set(MANDEL_ENABLE_CPU OFF)
    endif()
endif()

list(LENGTH _mandel_backends MANDEL_BACKEND_COUNT)
message(STATUS "Compute backends: ${_mandel_backends}")

# Compile GLSL shaders to SPIR-V and embed them as C arrays.
find_program(GLSLC_EXECUTABLE glslc REQUIRED)
find_program(XXD_EXECUTABLE xxd REQUIRED)
set(SHADER_OUT ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})

set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)

function(embed_shader out_name source)
    execute_process(
        COMMAND ${GLSLC_EXECUTABLE} --target-env=vulkan1.1 -I ${SHADER_DIR}
                ${ARGN} -o ${SHADER_OUT}/${out_name}.spv ${source}
        RESULT_VARIABLE glslc_result
        ERROR_VARIABLE glslc_error)
    if(NOT glslc_result EQUAL 0)
        message(FATAL_ERROR "glslc failed for ${out_name}: ${glslc_error}")
    endif()
    string(REPLACE "." "_" shader_var "${out_name}")
    string(REPLACE "-" "_" shader_var "${shader_var}")
    execute_process(
        COMMAND ${XXD_EXECUTABLE} -i -n ${shader_var}_spv
                ${SHADER_OUT}/${out_name}.spv ${SHADER_OUT}/${out_name}.spv.h
        RESULT_VARIABLE xxd_result
        ERROR_VARIABLE xxd_error)
    if(NOT xxd_result EQUAL 0)
        message(FATAL_ERROR "xxd failed for ${out_name}: ${xxd_error}")
    endif()
endfunction()

# Present/HUD shaders, always needed.
set(SHADER_SOURCES
    ${SHADER_DIR}/fullscreen.vert
    ${SHADER_DIR}/fullscreen.frag
    ${SHADER_DIR}/hud.frag
)
embed_shader(fullscreen.vert ${SHADER_DIR}/fullscreen.vert)
embed_shader(fullscreen.frag ${SHADER_DIR}/fullscreen.frag)
embed_shader(hud.frag ${SHADER_DIR}/hud.frag)

if(MANDEL_ENABLE_VULKAN)
    set(COMPUTE_SET_NAMES mandelbrot julia buddha antibuddha logistic)
    set(COMPUTE_SET_ID 0)
    foreach(set_name IN LISTS COMPUTE_SET_NAMES)
        foreach(bits 32 64)
            embed_shader(iter_${set_name}_${bits} ${SHADER_DIR}/compute_iter.comp
                         -DSET_ID=${COMPUTE_SET_ID} -DREAL_BITS=${bits})
        endforeach()
        math(EXPR COMPUTE_SET_ID "${COMPUTE_SET_ID} + 1")
    endforeach()
    foreach(bits 32 64)
        embed_shader(paint_iter_${bits} ${SHADER_DIR}/compute_paint.comp
                     -DPAINT_HITS=0 -DREAL_BITS=${bits})
        embed_shader(paint_hits_${bits} ${SHADER_DIR}/compute_paint.comp
                     -DPAINT_HITS=1 -DREAL_BITS=${bits})
        embed_shader(clear_${bits} ${SHADER_DIR}/compute_clear.comp
                     -DREAL_BITS=${bits})
        embed_shader(max_${bits} ${SHADER_DIR}/compute_max.comp
                     -DREAL_BITS=${bits})
    endforeach()
    set(SHADER_SOURCES ${SHADER_SOURCES}
        ${SHADER_DIR}/compute_common.glsl
        ${SHADER_DIR}/compute_iter.comp
        ${SHADER_DIR}/compute_paint.comp
        ${SHADER_DIR}/compute_clear.comp
        ${SHADER_DIR}/compute_max.comp)
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${SHADER_SOURCES})

# Enable automoc for Qt
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

# Source files
set(SOURCES
    main.cpp
    window.cpp
    glwidget.cpp
    compute_backend.cpp
    backend_probe.cpp
    mandel_log.cpp
    presented_image.cpp
)

# Header files
set(HEADERS
    window.h
    glwidget.h
    renderer.h
    compute_backend.h
    backend_probe.h
    mandel_log.h
    presented_image.h
)

list(APPEND SOURCES renderer_vulkan.cpp)
list(APPEND HEADERS renderer_vulkan.h)

if(MANDEL_ENABLE_VULKAN)
    list(APPEND SOURCES compute_vulkan.cpp)
    list(APPEND HEADERS compute_vulkan.h)
endif()

if(MANDEL_ENABLE_CUDA)
    list(APPEND SOURCES compute_cuda.cpp)
    list(APPEND HEADERS gpumandel.h)
endif()

if(MANDEL_ENABLE_CPU)
    list(APPEND SOURCES compute_cpu.cpp)
endif()

add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

target_compile_definitions(${PROJECT_NAME} PRIVATE
    MANDEL_BACKEND_COUNT=${MANDEL_BACKEND_COUNT}
    MANDEL_VERSION="${PROJECT_VERSION}"
)
if(MANDEL_ENABLE_CUDA)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MANDEL_HAVE_CUDA=1)
endif()
if(MANDEL_ENABLE_VULKAN)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MANDEL_HAVE_VULKAN_COMPUTE=1)
endif()
if(MANDEL_ENABLE_CPU)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MANDEL_HAVE_OPENMP=1)
endif()

# Include directories
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${Vulkan_INCLUDE_DIRS}
    ${SHADER_OUT}
)

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt6::Core
    Qt6::Widgets
    Qt6::Gui
    Vulkan::Vulkan
)

if(MANDEL_ENABLE_CPU)
    target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MANDEL_ENABLE_CUDA)
    # nvcc gets one -I per directory; CUDAToolkit_INCLUDE_DIRS is a list and
    # cannot be interpolated as `-I${...}`.
    set(CUDA_INCLUDE_FLAGS)
    foreach(dir IN LISTS CUDAToolkit_INCLUDE_DIRS Vulkan_INCLUDE_DIRS)
        if(NOT "${dir}" STREQUAL "")
            list(APPEND CUDA_INCLUDE_FLAGS -I${dir})
        endif()
    endforeach()

    # CUDA architecture flags (Pascal 6.1 and newer, limited to what this nvcc
    # supports).
    set(CUDA_WANTED_ARCHS 61 70 75 80 86 89 90)
    execute_process(
        COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} --list-gpu-arch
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

    set(CUDA_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gpumandel.o)
    add_custom_command(
        OUTPUT ${CUDA_OUTPUT}
        COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -c
                ${CMAKE_CURRENT_SOURCE_DIR}/gpumandel.cu
                -o ${CUDA_OUTPUT}
                ${CUDA_INCLUDE_FLAGS}
                ${CUDA_ARCH_FLAGS}
                -std=c++17
                --expt-relaxed-constexpr
                -Xcompiler -fPIC
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gpumandel.cu
        COMMENT "Compiling CUDA source gpumandel.cu"
    )
    add_custom_target(cuda_compile DEPENDS ${CUDA_OUTPUT})
    add_dependencies(${PROJECT_NAME} cuda_compile)
    target_include_directories(${PROJECT_NAME} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(${PROJECT_NAME} PRIVATE
        ${CUDA_OUTPUT}
        CUDA::cudart
        CUDA::cuda_driver
    )
endif()
