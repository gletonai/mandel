# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

This is a desktop GPU fractal explorer written in C++17, Qt6, Vulkan, and CUDA. It renders the Mandelbrot set, Julia set, Buddhabrot, Anti-Buddhabrot, and a logistic map visualization using CUDA kernels, then displays the result through a Vulkan drawing backend. The backend samples an image whose device memory is shared with CUDA through Vulkan external-memory (OPAQUE_FD) interop.

## Build requirements

- CMake >= 3.20
- C++17 compiler
- Qt6 (Core, Widgets, Gui with Vulkan support), the Vulkan loader and headers
- CUDA Toolkit (nvcc + cudart + cuda_driver; the build picks the architectures this nvcc supports)
- Linux is the primary target; `main.cpp` also contains a `WinMain` stub for Windows

## Build and run

The repository already has a `build/` directory configured with Ninja.

```bash
# Configure and build
cd build
cmake .. -G Ninja
ninja

# Run
./mandel
```

If the build directory is missing or stale, recreate it:

```bash
rm -rf build
cmake -S . -B build -G Ninja
cmake --build build
./build/mandel
```

There are no tests, linters, or CI scripts in the repo.

## High-level architecture

```
main.cpp    -> window.cpp  -> glwidget.cpp  -> renderer_vulkan  -> gpumandel.cu
( Qt app )   ( QMainWindow) ( input/state ) ( backend )   ( CUDA kernels )
```

### `main.cpp`

Entry point. Calls `listDevices()` to print available CUDA devices, then creates the Qt application and the main window.

### `window.cpp` / `window.h`

A plain `QMainWindow` that owns the `GLWidget` central widget and adds a menu bar with keyboard shortcuts. It also toggles fullscreen via `F11`.

Menu actions and their targets:
- **File → Quit** (`Q`): closes the window.
- **Kernel → Float** (`F`) / **Double** (`D`): switches kernel precision.
- **View → Toggle Hud** (`H`), **Mandelbrot set** (`M`), **Julia set** (`J`), **BuddhaBrot** (`B`), **Anti-BuddhaBrot** (`A`), **LogisticMap** (`L`), **Reset** (`R`), **Full Screen**: delegated to `GLWidget` slots or `window::toggleFullScreen()`.

### `glwidget.cpp` / `glwidget.h`

A `QWidget` that holds fractal state and input handling and delegates actual drawing to a `Renderer` backend:

1. Keeps the same fractal state (`m_set`, `m_z0`, `m_c0`, `m_zoom`, `m_maxIter`, etc.) and progressive iteration logic.
2. Handles user input:
   - **Left drag**: pan the primary parameter (`m_c0` for most sets; `m_z0` for Julia).
   - **Right drag**: pan the secondary parameter (`m_z0` for most sets; `m_c0` for Julia).
   - **Middle drag + wheel**: change `m_maxIter`.
   - **Wheel**: zoom in/out, clamped to float/double epsilon limits.
   - **Mouse X1/X2 buttons**: decrease/increase `m_maxIter`.
3. Dispatches CUDA work through `makeObject()`, which calls `GLWidget::calculate()`. Rendering is progressive: each timer tick advances `m_iter` by `m_iterPerFrame` up to `m_maxIter`, so Buddhabrot/Buddha-heavy modes accumulate over multiple frames.
4. Forwards geometry changes to the renderer child widget in `resizeEvent()`.

### `renderer.h`

A small abstract interface (`Renderer`) used by `GLWidget` to initialize, resize, request repaints, and pass HUD data to the Vulkan backend. `supportsCudaInterop()` lets `GLWidget` know whether the backend can consume the CUDA-generated texture.

### `renderer_vulkan.cpp` / `.h`

Vulkan backend. Embeds a `QVulkanWindow` into a container widget, registers an exportable `VkImage` with CUDA via external memory, and draws the CUDA-written image as a full-screen textured triangle. Shaders live in `shaders/*.vert|frag` and are compiled to SPIR-V by `glslc` at configure time and embedded as C arrays.

State variables of note:
- `m_set`: current fractal type (`MandelbrotSet`, `JuliaSet`, `Buddhabrot`, `AntiBuddhabrot`, `LogisticMap`).
- `m_preceise`: toggles between `float` and `double` CUDA kernels.
- `m_z0` / `m_c0`: complex parameters; interpretation depends on the active set.
- `m_zoom` / `m_maxZoom`: zoom factor.
- `m_iter` / `m_maxIter` / `m_iterPerFrame`: progressive iteration budget.

### `gpumandel.cu` / `gpumandel.h`

CUDA runtime and kernels.

- `listDevices()`: prints CUDA devices at startup.
- `registerVulkanImage()` / `unregisterVulkanImage()`: create an exportable `VkImage`, import it into CUDA as external memory, and expose the surface object plus image view/sampler used by the backend.
- `runMandelbrot<T>()`, `runJulia<T>()`, `runBuddha<T>()`, `runAntiBuddha<T>()`, `runLogisticMap<T>()`: templated entry points instantiated explicitly for `float` and `double` in `gpumandel.cu`.
- A global `GpuMandelContext g_ctx` holds CUDA events, the mapped graphics resource, the surface object, the pitched `MandelPoint<T>` buffer, `curandState`, and launch dimensions (`dimBlock` is fixed at `{24, 16}`).
- Kernels write color to the mapped texture via `surf2Dwrite` using the global `g_surfObj` device surface object.

## CUDA build details

`CMakeLists.txt` does not use CMake’s first-class CUDA language support. Instead it:

1. Finds `CUDAToolkit` and Qt6.
2. Defines `CUDA_ARCH_FLAGS` for Pascal through Hopper (`sm_61` to `sm_90`).
3. Uses `add_custom_command` to invoke `nvcc` manually:
   ```bash
   nvcc -c gpumandel.cu -o gpumandel.o
        -I${CUDAToolkit_INCLUDE_DIRS}
        -gencode arch=compute_XX,code=sm_XX ...
        -std=c++17 --expt-relaxed-constexpr -Xcompiler -fPIC
   ```
4. Links the resulting `gpumandel.o` object into the `mandel` executable along with `CUDA::cudart` and `CUDA::cuda_driver`.

If you add new `.cu` files or change the architecture list, update the `CUDA_SOURCES` and `CUDA_ARCH_FLAGS` variables in `CMakeLists.txt`.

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

- The drawing backend is Vulkan; `renderer_vulkan.cpp` is always compiled. `GLWidget` stays backend-agnostic behind `Renderer`.
- Fractal kernels are templated on `float` and `double` and explicitly instantiated at the bottom of `gpumandel.cu`. If you add a new kernel, add instantiations for both types or linking will fail.
- `GLWidget::calculate` is a static method that selects the float or double template instantiation at runtime based on `m_preceise`. It is only called when the active renderer reports `supportsCudaInterop() == true`.
- The Vulkan backend registers the CUDA image from `initResources()` once the device exists, selects the NVIDIA GPU explicitly (the machine also exposes AMD Vulkan devices), and moves the image to `SHADER_READ_ONLY_OPTIMAL` before the first draw. `GLWidget::makeObject()` polls `Renderer::isReady()` until that has happened.
