# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This is a desktop GPU fractal explorer written in C++17, Qt6, and Vulkan. It renders the Mandelbrot set, Julia set, Buddhabrot, Anti-Buddhabrot, and a logistic map visualization. The fractal kernels can run through any of three interchangeable compute backends:

- **CUDA** — the original GPU path. The renderer creates an exportable `VkImage`, the CUDA backend imports it through Vulkan external memory (OPAQUE_FD), and CUDA kernels write it through a surface object.
- **Vulkan compute** — a portable GPU path. Compute shaders write the renderer's storage image directly; no CUDA toolkit or external memory is involved.
- **CPU (OpenMP)** — an OpenMP-parallel CPU path. It computes into a host staging buffer and uploads it into the renderer's `VkImage` with a buffer-to-image copy. The CPU Buddhabrot sampler uses a reduced orbit budget.

Whichever backend is active, the Vulkan renderer samples the resulting image as a full-screen textured triangle and composites a HUD on top. The presented image is a presentation resource and is owned by the renderer (`PresentedImage`); backends only borrow it and never create or destroy it.

## Build requirements

- CMake >= 3.20
- C++17 compiler
- Qt6 (Core, Widgets, Gui with Vulkan support), the Vulkan loader and headers
- `glslc` and `xxd` (shaders are compiled and embedded at configure time)
- CUDA Toolkit (optional; needed only for the CUDA backend)
- OpenMP-capable C++ compiler (optional; needed only for the CPU backend)
- Linux is the primary target; `main.cpp` also contains a `WinMain` stub for Windows

## Build and run

The repository already has a `build/` directory configured with Ninja.

```bash
# Configure and build (both backends when CUDA is available)
cd build
cmake .. -G Ninja
ninja
./mandel
```

Select the backends at configure time with `MANDEL_BACKENDS`:

```bash
# Portable GPU build, no CUDA toolkit required
cmake -S . -B build-vulkan -G Ninja -DMANDEL_BACKENDS="VULKAN;CPU"
cmake --build build-vulkan

# NVIDIA-only GPU build (smallest binary)
cmake -S . -B build-cuda -G Ninja -DMANDEL_BACKENDS="CUDA;CPU"

# OpenMP only
cmake -S . -B build-cpu -G Ninja -DMANDEL_BACKENDS=CPU

# All backends (default; a missing toolkit/OpenMP drops that backend with a
# warning)
cmake -S . -B build -G Ninja -DMANDEL_BACKENDS="CUDA;VULKAN;CPU"
```

There are no tests, linters, or CI scripts in the repo.

## High-level architecture

```
main.cpp -> window.cpp -> glwidget.cpp -> renderer_vulkan (present)
                |                |
                |                +-> PresentedImage (presented_image.h)
                |                +-> ComputeBackend (compute_backend.h)
                |                      +-> CudaComputeBackend   (compute_cuda.cpp)
                |                      +-> VulkanComputeBackend (compute_vulkan.cpp)
                |                      +-> CpuComputeBackend    (compute_cpu.cpp)
                |
                +-> backend_probe.cpp (runtime backend availability)
```

`backend_probe.cpp` reports which backends were compiled and which can run on this machine (a CUDA runtime device plus an NVIDIA Vulkan device for CUDA; a compute-capable Vulkan device for Vulkan compute; OpenMP availability for CPU). `preferredComputeApi()` picks the startup backend: `MANDEL_COMPUTE=cuda|vulkan|cpu` overrides, otherwise the best available GPU (CUDA, then Vulkan), then CPU.

### `main.cpp`

Entry point. Calls `listDevices()` (CUDA builds only) to print CUDA devices, then creates the Qt application and the main window.

### `window.cpp` / `window.h`

A plain `QMainWindow` that owns the `GLWidget` central widget and adds a menu bar with keyboard shortcuts. It also toggles fullscreen via `F11`.

Menu actions and their targets:
- **File → Quit** (`Q`): closes the window.
- **Kernel → Float** (`F`) / **Double** (`D`): switches kernel precision. Float is the default.
- **Kernel → CUDA compute / Vulkan compute / CPU (OpenMP)**: the backend group is only present when more than one backend was compiled. An unavailable backend is disabled; the active one is checked. The default is the best available GPU (CUDA, then Vulkan), then CPU. Double is disabled when the active backend cannot run FP64 kernels.
- **View → Toggle Hud** (`H`), **Mandelbrot set** (`M`), **Julia set** (`J`), **BuddhaBrot** (`B`), **Anti-BuddhaBrot** (`A`), **LogisticMap** (`L`), **Reset** (`R`), **Full Screen**.

### `glwidget.cpp` / `glwidget.h`

A `QWidget` that holds fractal state and input handling and delegates drawing and compute to a `Renderer`:

1. Keeps fractal state (`m_set`, `m_z0`, `m_c0`, `m_zoom`, `m_maxIter`, etc.) and progressive iteration logic.
2. Handles user input:
   - **Left drag**: pan the primary parameter (`m_c0` for most sets; `m_z0` for Julia).
   - **Right drag**: pan the secondary parameter (`m_z0` for most sets; `m_c0` for Julia).
   - **Middle drag + wheel**: change `m_maxIter`.
   - **Wheel**: zoom in/out, clamped to float/double epsilon limits.
   - **Mouse X1/X2 buttons**: decrease/increase `m_maxIter`.
3. `makeObject()` drives progressive rendering: each timer tick advances `m_iter` by `m_iterPerFrame` up to `m_maxIter`, calls `calculate()`, and polls the backend's completion fence. `calculate()` forwards to `Renderer::computeBackend()->run()` for the active set and precision.
4. Switching backends (`useCudaBackend()` / `useVulkanBackend()`) calls `Renderer::selectComputeApi()`, which recreates the shared image and restarts the render.
5. Emits `backendChanged(int)` / `doubleSupportChanged(bool)` when the renderer falls back or when the active backend lacks FP64, so the menu stays truthful.

### `renderer.h`

Abstract `Renderer` interface used by `GLWidget`: initialization, resizing, repaint requests, HUD data, and the compute backend accessors (`computeBackend()`, `computeApi()`, `selectComputeApi()`, `computeBusy()`, `computeSupportsDouble()`, `computeSurfaceSize()`).

### `renderer_vulkan.cpp` / `.h`

Vulkan presentation backend. Embeds a `QVulkanWindow`, chooses a physical device (NVIDIA when CUDA is used, otherwise the probed device), creates the compute backend, and draws the compute image as a full-screen textured triangle plus an alpha-blended HUD. Shaders live in `shaders/` and are compiled to SPIR-V by `glslc` at configure time and embedded as C arrays.

The renderer owns the presented image through `PresentedImage`: it creates the image, its memory (exportable and dedicated when the active backend needs CUDA interop), the image view and the sampler, and it moves the image to `SHADER_READ_ONLY_OPTIMAL` at rest. Backends receive a borrowed `ComputeSurface` from `attachSurface()` and only write into it; the Vulkan compute backend transitions `SHADER_READ_ONLY_OPTIMAL → GENERAL → SHADER_READ_ONLY_OPTIMAL` per chunk, while the CUDA backend writes through its imported surface object. `selectComputeApi()` asks the old backend to detach, destroys the `PresentedImage`, and lets the new backend create/attach a fresh one.

State variables of note:
- `m_set`: current fractal type (`MandelbrotSet`, `JuliaSet`, `Buddhabrot`, `AntiBuddhabrot`, `LogisticMap`).
- `m_preceise`: toggles between `float` and `double` kernels.
- `m_z0` / `m_c0`: complex parameters; interpretation depends on the active set.
- `m_zoom` / `m_maxZoom`: zoom factor.
- `m_iter` / `m_maxIter` / `m_iterPerFrame`: progressive iteration budget.

### `compute_backend.h` / `compute_backend.cpp`

The `ComputeBackend` interface plus the factories `createCudaComputeBackend()` / `createVulkanComputeBackend()` (return `nullptr` when not compiled) and `computeBackendCount()`. The interface declares `surfaceUsage()` / `surfaceNeedsExternalMemory()` so the renderer can create the right image, and `attachSurface()` / `detachSurface()` to bind to the borrowed `ComputeSurface`.

### `compute_cuda.cpp`

Thin adapter over `gpumandel.cu`. Imports the renderer-owned image with `registerVulkanImage()`, dispatches the templated `run*` functions, and reports completion via `vulkanRenderBusy()`.

### `compute_vulkan.cpp` / `compute_vulkan.h`

Vulkan compute backend. Writes into the renderer-owned `VK_FORMAT_R32G32B32A32_SFLOAT` image; owns a `MandelPoint` state SSBO, a max-hit SSBO, compute pipelines, a descriptor set, a command buffer, and a fence. The image is in `SHADER_READ_ONLY_OPTIMAL` when attached; each chunk transitions it to `GENERAL`, writes, and transitions back.

- Kernels are dispatched in the same chunk order as the CUDA path: iterate (or random-orbit sampling) → optional max reduction → paint.
- The per-pixel state buffer is sized for the double layout (`32` bytes/point); the float shaders use their own `20`-byte stride consistently.
- `Buddhabrot`/`Anti-Buddhabrot` use a counter-based PCG32 RNG seeded per chunk instead of `curand`.
- `run()` returns the previous chunk's GPU time from timestamp queries.
- `dumpFrame()` reads the image back and writes a PPM.

Shaders:
- `shaders/compute_common.glsl` — `Real` type selection (`REAL_BITS`), `Point` struct (std430), PCG helpers.
- `shaders/compute_iter.comp` — `SET_ID` 0 Mandelbrot, 1 Julia, 2 Buddhabrot, 3 Anti-Buddhabrot, 4 LogisticMap.
- `shaders/compute_paint.comp` — `PAINT_HITS` 0 escape-time gradient, 1 hit density.
- `shaders/compute_clear.comp`, `shaders/compute_max.comp` — accumulation reset and max-hit reduction.

Every shader is compiled twice (`-DREAL_BITS=32|64`). CMake's `embed_shader()` compiles and `xxd`-embeds each variant into `build/shaders/*.spv.h`.

### `gpumandel.cu` / `gpumandel.h`

CUDA runtime and kernels (compiled only when the CUDA backend is enabled).

- `listDevices()`: prints CUDA devices at startup.
- `registerVulkanImage()` / `unregisterVulkanImage()`: export the renderer-owned allocation's FD, import it into CUDA as external memory, and create/destroy only the CUDA-side import, mipmapped array, surface object and work buffers. The `VkImage`, memory, view and sampler stay under `PresentedImage`'s ownership.
- `runMandelbrot<T>()`, `runJulia<T>()`, `runBuddha<T>()`, `runAntiBuddha<T>()`, `runLogisticMap<T>()`: templated entry points instantiated explicitly for `float` and `double`.
- A global `GpuMandelContext g_ctx` holds CUDA events, the mapped graphics resource, the surface object, the pitched `MandelPoint<T>` buffer, `curandState`, and launch dimensions (`dimBlock` is fixed at `{24, 16}`).
- Kernels write color via `surf2Dwrite` using the global `g_surfObj` device surface object.

### `mandel_log.cpp` / `.h`

`mandelLog()` appends to `$MANDEL_DEBUG_LOG` when set. It is compiled unconditionally, so logging works in Vulkan-only builds too.

## Build details

`CMakeLists.txt` does not use CMake’s first-class CUDA language support. For the CUDA backend it:

1. Finds `CUDAToolkit` with `QUIET`; if unavailable the backend is dropped (and the build fails only if no backend remains).
2. Defines `CUDA_ARCH_FLAGS` from `CUDAARCHS` (the standard CMake variable's
   environment form): `native` when unset, or `all`, `all-major`, or a list of
   `89`, `8.9`, `sm_89`, `89-real`, `89-virtual`, `8.9+PTX`. Bare means real
   and virtual. Explicit values are filtered against `nvcc --list-gpu-arch`.
3. Uses `add_custom_command` to invoke `nvcc` manually and links `gpumandel.o` plus `CUDA::cudart` / `CUDA::cuda_driver`.

Compile definitions: `MANDEL_HAVE_CUDA`, `MANDEL_HAVE_VULKAN_COMPUTE`, `MANDEL_BACKEND_COUNT`, `MANDEL_VERSION`.

The project version lives in `project(... VERSION ...)` at the top of `CMakeLists.txt` and is printed by `./build/mandel --version`. Keep it in sync with the `vX.Y.Z` git tag.

## Common development commands

```bash
# Build
cmake --build build

# Run after building
./build/mandel

# Clean and reconfigure
rm -rf build
cmake -S . -B build -G Ninja
cmake --build build
```

## Things to know when modifying code

- The drawing backend is always Vulkan; `renderer_vulkan.cpp` is always compiled. `GLWidget` stays backend-agnostic.
- Add a new compute backend by implementing `ComputeBackend` and wiring a factory + probe entry; the menu is driven by `computeBackendCount()`.
- CUDA kernels are templated on `float`/`double` and explicitly instantiated at the bottom of `gpumandel.cu`. New kernels need both instantiations.
- The Vulkan compute shaders are compiled per set and precision from one source via `-D` defines. If you change the `Point` struct or the push-constant block, keep the C++ `StateF`/`StateD` and `PushParams<R>` layouts (and their `static_assert`s) in sync.
- The renderer owns the presented image; backends only borrow it. `selectComputeApi()` and swapchain recreation detach the backend and tear down the descriptor set before `PresentedImage` is destroyed.
- On the dev machine all three backends are compiled and the menu offers the switch; `MANDEL_COMPUTE=vulkan|cuda|cpu` selects the startup one for testing. Float is the default precision.
