cmake_minimum_required(VERSION 3.20)

# Project
project(mandel VERSION 1.3.1 LANGUAGES CXX)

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

    # CUDA architecture selection. CUDAARCHS is the environment form of CMake's
    # CMAKE_CUDA_ARCHITECTURES; it is read here because this project drives nvcc
    # directly instead of enabling CUDA as a CMake language.
    #
    # Accepted values: native, all, all-major, or a ';', ',' or space separated
    # list of 89, 8.9, sm_89, 89-real, 89-virtual, 8.9+PTX. A bare architecture
    # means real and virtual code, as CMake documents. With CUDAARCHS unset the
    # build targets the cards in this machine (native).
    execute_process(
        COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} --list-gpu-arch
        OUTPUT_VARIABLE CUDA_SUPPORTED_ARCHS
        ERROR_QUIET
        RESULT_VARIABLE CUDA_LIST_RESULT
    )
    set(CUDA_SUPPORTED_LIST)
    if(CUDA_LIST_RESULT EQUAL 0)
        string(REGEX MATCHALL "compute_[0-9a-z]+" _cuda_matches "${CUDA_SUPPORTED_ARCHS}")
        foreach(_match IN LISTS _cuda_matches)
            string(REPLACE "compute_" "" _arch "${_match}")
            list(APPEND CUDA_SUPPORTED_LIST "${_arch}")
        endforeach()
    endif()
    set(_cuda_numeric ${CUDA_SUPPORTED_LIST})
    list(FILTER _cuda_numeric INCLUDE REGEX "^[0-9]+$")
    list(SORT _cuda_numeric COMPARE NATURAL)
    set(_cuda_top "")
    if(_cuda_numeric)
        list(GET _cuda_numeric -1 _cuda_top)
    endif()

    # "8.9+PTX" / "89" / "89-real" / "89-virtual" -> number and kind.
    function(_mandel_cuda_normalize token out_num out_kind)
        set(kind both)
        if(token MATCHES "\\+[Pp][Tt][Xx]$")
            string(REGEX REPLACE "\\+[Pp][Tt][Xx]$" "" token "${token}")
        elseif(token MATCHES "-virtual$")
            set(kind virtual)
            string(REPLACE "-virtual" "" token "${token}")
        elseif(token MATCHES "-real$")
            set(kind real)
            string(REPLACE "-real" "" token "${token}")
        endif()
        string(REPLACE "sm_" "" token "${token}")
        string(REPLACE "compute_" "" token "${token}")
        string(REPLACE "." "" token "${token}")
        if(NOT token MATCHES "^[0-9]+[a-z]?$")
            message(FATAL_ERROR "CUDAARCHS: '${token}' is not a CUDA architecture")
        endif()
        set(${out_num} "${token}" PARENT_SCOPE)
        set(${out_kind} "${kind}" PARENT_SCOPE)
    endfunction()

    # The cards in this machine: __nvcc_device_query (next to nvcc) or nvidia-smi.
    function(_mandel_cuda_native_archs out_var)
        get_filename_component(_nvcc_dir "${CUDAToolkit_NVCC_EXECUTABLE}" DIRECTORY)
        set(_caps "")
        set(_result 1)
        if(EXISTS "${_nvcc_dir}/__nvcc_device_query")
            execute_process(
                COMMAND "${_nvcc_dir}/__nvcc_device_query"
                OUTPUT_VARIABLE _caps
                ERROR_QUIET
                RESULT_VARIABLE _result
            )
        endif()
        if(NOT _result EQUAL 0 OR _caps STREQUAL "")
            execute_process(
                COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                OUTPUT_VARIABLE _caps
                ERROR_QUIET
                RESULT_VARIABLE _result
            )
            string(REPLACE "." "" _caps "${_caps}")
        endif()
        string(REGEX MATCHALL "[0-9]+[a-z]?" _caps "${_caps}")
        if(NOT _caps)
            message(FATAL_ERROR
                "CUDAARCHS is unset and this machine's GPU could not be queried; "
                "set CUDAARCHS (e.g. 89) or configure without the CUDA backend.")
        endif()
        set(${out_var} "${_caps}" PARENT_SCOPE)
    endfunction()

    # all-major: the baseline architecture of each major version.
    function(_mandel_cuda_first_per_major out_var)
        set(_sorted ${ARGN})
        list(SORT _sorted COMPARE NATURAL)
        set(_out)
        set(_seen)
        foreach(_arch IN LISTS _sorted)
            if(NOT _arch MATCHES "^[0-9]+$")
                continue()
            endif()
            string(LENGTH "${_arch}" _len)
            if(_len EQUAL 3)
                string(SUBSTRING "${_arch}" 0 2 _major)
            else()
                string(SUBSTRING "${_arch}" 0 1 _major)
            endif()
            if(NOT _major IN_LIST _seen)
                list(APPEND _seen "${_major}")
                list(APPEND _out "${_arch}")
            endif()
        endforeach()
        set(${out_var} "${_out}" PARENT_SCOPE)
    endfunction()

    set(CUDA_REAL_ARCHS)
    set(CUDA_VIRTUAL_ARCHS)
    set(_cudaarchs "$ENV{CUDAARCHS}")
    if(_cudaarchs STREQUAL "" OR _cudaarchs STREQUAL "native")
        _mandel_cuda_native_archs(_caps)
        set(CUDA_REAL_ARCHS "${_caps}")
        set(CUDA_VIRTUAL_ARCHS "${_caps}")
    elseif(_cudaarchs STREQUAL "all")
        set(CUDA_REAL_ARCHS "${CUDA_SUPPORTED_LIST}")
        if(_cuda_top)
            set(CUDA_VIRTUAL_ARCHS "${_cuda_top}")
        endif()
    elseif(_cudaarchs STREQUAL "all-major")
        _mandel_cuda_first_per_major(_real ${CUDA_SUPPORTED_LIST})
        set(CUDA_REAL_ARCHS "${_real}")
        if(_cuda_top)
            set(CUDA_VIRTUAL_ARCHS "${_cuda_top}")
        endif()
    else()
        string(REGEX REPLACE "[;,]" " " _raw "${_cudaarchs}")
        separate_arguments(_tokens UNIX_COMMAND "${_raw}")
        foreach(_token IN LISTS _tokens)
            _mandel_cuda_normalize("${_token}" _num _kind)
            if(CUDA_SUPPORTED_LIST)
                if(NOT _num IN_LIST CUDA_SUPPORTED_LIST)
                    message(WARNING
                        "CUDAARCHS: ${_num} is not listed by nvcc --list-gpu-arch; dropping it")
                    continue()
                endif()
            endif()
            if(_kind STREQUAL "real" OR _kind STREQUAL "both")
                list(APPEND CUDA_REAL_ARCHS "${_num}")
            endif()
            if(_kind STREQUAL "virtual" OR _kind STREQUAL "both")
                list(APPEND CUDA_VIRTUAL_ARCHS "${_num}")
            endif()
        endforeach()
    endif()

    list(REMOVE_DUPLICATES CUDA_REAL_ARCHS)
    list(REMOVE_DUPLICATES CUDA_VIRTUAL_ARCHS)
    if(NOT CUDA_REAL_ARCHS AND NOT CUDA_VIRTUAL_ARCHS)
        message(FATAL_ERROR
            "CUDAARCHS='${_cudaarchs}' selects no usable CUDA architecture")
    endif()

    set(CUDA_ARCH_FLAGS)
    foreach(arch IN LISTS CUDA_REAL_ARCHS)
        list(APPEND CUDA_ARCH_FLAGS -gencode arch=compute_${arch},code=sm_${arch})
    endforeach()
    foreach(arch IN LISTS CUDA_VIRTUAL_ARCHS)
        list(APPEND CUDA_ARCH_FLAGS -gencode arch=compute_${arch},code=compute_${arch})
    endforeach()
    message(STATUS
        "CUDA architectures: real [${CUDA_REAL_ARCHS}] virtual [${CUDA_VIRTUAL_ARCHS}]")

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
