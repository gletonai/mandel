<div align="center">

# mandel

**A GPU fractal explorer for people who zoom until the hardware gives up.**

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![Qt 6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)
![Vulkan 1.1](https://img.shields.io/badge/Vulkan-1.1-AC162C?logo=vulkan&logoColor=white)
![CUDA optional](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white)
![Version](https://img.shields.io/badge/version-1.3.2-blue)

Mandelbrot · Julia · Buddhabrot · Anti-Buddhabrot · Bifurcation map

One Vulkan presentation pipeline, three interchangeable compute backends —
**CUDA**, **Vulkan compute**, or **OpenMP** — switchable at runtime from the menu.

</div>

---

## ✨ Features

- **Five fractal views** — Mandelbrot, Julia, Buddhabrot, Anti-Buddhabrot and a
  quadratic bifurcation map, all computed with the same progressive renderer.
- **Three compute backends, one image.** CUDA writes through Vulkan external
  memory, Vulkan compute shaders write the storage image directly, and OpenMP
  fills a staging buffer that is copied into it. The presentation path never
  changes.
- **Hot-swappable backends.** When more than one backend is compiled, the
  `Kernel` menu switches between them without restarting the application.
- **Float or double precision.** Double is offered only where the device can
  actually run FP64 kernels, so deep zooms stay honest.
- **Progressive refinement.** The iteration budget is split into chunks; you
  see the image converge and the HUD reports the percentage.
- **Direct manipulation.** Drag both complex parameters of the active set,
  zoom from the wheel, adjust the iteration budget with middle-drag + wheel.
- **HUD overlay** with `z`, `c`, zoom, iterations, FPS, kernel, backend, canvas
  size and status — toggle it with `H`.
- **Fullscreen** exploration (`F11`) with an on-demand menu bar (`F10`).
- **Frame capture.** Set `MANDEL_DUMP_FRAME` to write the first finished frame
  as a binary PPM.
- **Portable builds.** A Vulkan-only build needs no CUDA toolkit; a CPU-only
  build needs no GPU at all.

## 🧮 Fractal views

| Key | View | What you are looking at |
|-----|------|--------------------------|
| `M` | **Mandelbrot set** | Escape-time iteration of `z ↦ z² + c`. Drag to move `c`; dragging the secondary parameter moves the seed `z₀` for perturbed starts. |
| `J` | **Julia set** | Fixed `c`, every pixel is an initial `z`. Left-drag shifts the `z` domain; right-drag changes `c`. |
| `B` | **Buddhabrot** | Monte-Carlo histogram of *escaping* random orbits inside the current view. Needs more iterations to get clean; the CPU backend uses a reduced orbit budget. |
| `A` | **Anti-Buddhabrot** | Same random-orbit sampling, but accumulates the orbits that *stay bounded* for the iteration budget. |
| `L` | **Bifurcation map** | Quadratic-family view: each column fixes a real parameter `c`, and the orbit's real values are accumulated over the budget — the familiar period-doubling diagram. |

## ⚙️ Compute backends

| Backend | Runs on | FP64 | Implementation |
|---------|---------|------|----------------|
| **CUDA** | NVIDIA GPU with a working CUDA runtime | yes | `gpumandel.cu` kernels writing a `cudaSurfaceObject_t` imported from the renderer's exportable `VkImage` (OPAQUE_FD external memory). |
| **Vulkan compute** | Any Vulkan 1.1 device with a graphics+compute queue family and storage-image support | if `shaderFloat64` | GLSL compute shaders writing the storage image in place; counter-based PCG32 RNG instead of cuRAND. |
| **CPU (OpenMP)** | Anything with an OpenMP-capable compiler | yes | Parallel C++ kernels into a host staging buffer, uploaded with one buffer-to-image copy. |

Presentation is always Vulkan: the active backend only produces the
`VK_FORMAT_R32G32B32A32_SFLOAT` image, which is then sampled by a full-screen
triangle and composited with the HUD.

At startup the probe picks the best available path — CUDA, then Vulkan, then
CPU — and selects the Vulkan device that matches it (the NVIDIA device when
CUDA is usable, otherwise a discrete GPU, then any compute-capable device).
If the best backend cannot be created, the renderer falls back and updates
the menu to match.

## 📦 Requirements

| Dependency | Needed for | Notes |
|------------|------------|-------|
| CMake ≥ 3.20 | all | |
| C++17 compiler | all | GCC or Clang |
| Qt 6 — Core, Widgets, Gui | all | |
| Vulkan loader and headers | all | Presentation is Vulkan-only |
| `glslc` | all | Shaderc; compiles and embeds the shaders at configure time |
| `xxd` | all | Embeds SPIR-V into C arrays; ships with Vim |
| CUDA Toolkit | CUDA backend | Optional; dropped with a warning if missing |
| OpenMP | CPU backend | Optional; usually already enabled in the compiler |

Linux is the primary target. `main.cpp` carries a `WinMain` stub, but Windows
is not exercised.

<details>
<summary>Package names on common distributions</summary>

```sh
# Arch Linux
sudo pacman -S cmake ninja qt6-base vulkan-icd-loader vulkan-headers shaderc vim

# Debian / Ubuntu
sudo apt install build-essential cmake ninja-build qt6-base-dev \
                 libvulkan-dev glslc xxd

# Gentoo
sudo emerge dev-build/cmake dev-qt/qtbase dev-util/vulkan-headers \
             media-libs/vulkan-loader dev-util/shaderc app-editors/vim
```

Install the CUDA toolkit from your distribution or NVIDIA's repository if you
want the CUDA backend.

</details>

## 🔨 Building

```sh
git clone git@github.com:gletonai/mandel.git
cd mandel

cmake -S . -B build -G Ninja
cmake --build build
./build/mandel
```

The default configuration builds **CUDA + Vulkan + CPU**. Backends whose
toolchain is missing are dropped with a warning; configure fails only if no
backend is left. Choose a subset with `MANDEL_BACKENDS`:

```sh
# Portable GPU build: no CUDA toolkit required
cmake -S . -B build-vulkan -G Ninja -DMANDEL_BACKENDS="VULKAN;CPU"
cmake --build build-vulkan

# NVIDIA-only GPU build
cmake -S . -B build-cuda -G Ninja -DMANDEL_BACKENDS="CUDA;CPU"

# CPU only (OpenMP)
cmake -S . -B build-cpu -G Ninja -DMANDEL_BACKENDS=CPU
cmake --build build-cpu
```

The CUDA backend is compiled for this machine's cards (`native`) unless
`CUDAARCHS` says otherwise. It is the standard CMake variable's environment
form and accepts `native`, `all`, `all-major`, or a `;`/`,`/space separated
list of `89`, `8.9`, `sm_89`, `89-real`, `89-virtual`, `8.9+PTX`. A bare
architecture means real and virtual code, as CMake documents:

```sh
CUDAARCHS=89 cmake -S . -B build-cuda -G Ninja -DMANDEL_BACKENDS=CUDA
```

On a build machine whose GPU cannot be queried, set `CUDAARCHS` explicitly
(for example `all` or a concrete list).

Rebuild after editing a shader: the `glslc` → `xxd` step runs at configure
time, and CMake re-runs it automatically when the `.glsl`/`.comp` sources
change.

Check what you built:

```sh
./build/mandel --version     # prints "mandel 1.3.2"
```

## 🖱️ Controls

### Mouse

| Input | Action |
|-------|--------|
| **Left drag** | Pan the primary parameter — `c` for Mandelbrot/Buddhabrot/bifurcation, `z` for Julia |
| **Right drag** | Pan the secondary parameter — `z`, or `c` for Julia |
| **Wheel** | Zoom in / out, clamped to the precision limit of the active kernel |
| **Middle drag + wheel** | Change the maximum iteration count |
| **Mouse button 4 / 5** (`X1` / `X2`) | Decrease / increase the maximum iteration count |
| **Double-click left** | Reset `c` |
| **Double-click right** | Reset `z` |

### Keyboard

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `F` / `D` | Float / double kernels |
| `M` `J` `B` `A` `L` | Mandelbrot, Julia, Buddhabrot, Anti-Buddhabrot, bifurcation map |
| `H` | Toggle the HUD |
| `R` | Reset the view |
| `+` / `-` (also keypad) | Increase / decrease orbit quality (Buddhabrot sets) |
| `F11` | Fullscreen on / off |
| `F10` | Show / hide the menu bar while fullscreen |

The orbit quality is a multiplier on a budget that already scales with the
iteration limit and the resolution; the same orbits-per-pixel value is passed
to CUDA, Vulkan and CPU.

The backend switch lives in **Kernel → CUDA compute / Vulkan compute / CPU
(OpenMP)** and only appears when the binary contains more than one backend.
Unavailable backends are disabled; the active one is checked. `Double` is
disabled when the active device lacks FP64 support.

## 📟 HUD

| Row | Meaning |
|-----|---------|
| `z`, `c` | Current complex parameters of the active view |
| `Zoom` | Zoom factor |
| `Iterations` | Maximum iteration budget, with progress while refining |
| `Quality` | Orbit-quality multiplier and the resulting orbits/pixel for the Buddhabrot sets |
| `Fps` | Chunks per second, derived from the last chunk's compute time |
| `Kernel` | `float` or `double` |
| `Backend` | Active compute backend and CPU thread count |
| `Area` | Canvas size in pixels |
| `Status` | `Calculating...` or `Ready` |

## 🌍 Environment variables

| Variable | Value | Effect |
|----------|-------|--------|
| `MANDEL_COMPUTE` | `cuda`, `vulkan` or `cpu` | Startup backend, used when that backend is supported |
| `MANDEL_DEBUG_LOG` | file path | Append diagnostic lines to the file; parent directories are created |
| `MANDEL_DUMP_FRAME` | file path | Write the first fully rendered frame as a binary PPM (`P6`) |

```sh
MANDEL_COMPUTE=vulkan MANDEL_DUMP_FRAME=frame.ppm ./build/mandel
```

## 🏗️ Architecture

```
main.cpp
  └── window (QMainWindow)          menus, shortcuts, fullscreen
        ├── GLWidget (QWidget)      fractal state, input, progressive rendering
        │     └── Renderer (interface)
        │           └── VulkanRenderer ── VulkanWindow (QVulkanWindow)
        │                 ├── PresentedImage      image + memory + view + sampler (owner)
        │                 └── ComputeBackend      borrows a ComputeSurface
        │                       ├── CudaComputeBackend    (gpumandel.cu)
        │                       ├── VulkanComputeBackend  (compute_vulkan.cpp)
        │                       └── CpuComputeBackend     (compute_cpu.cpp, OpenMP)
        └── backend_probe         compiled vs. runnable backends
```

**Ownership rule:** the renderer owns the presented image and sampler.
Backends declare the usage flags the image needs, attach to it, and write into
it; they never create, resize or destroy it. Switching backends detaches the
old one, destroys the image, and attaches the new backend to a fresh one.

### How a frame is produced

1. `GLWidget` holds the fractal state and splits the iteration budget into
   chunks.
2. The active backend computes one chunk into the presented image — iterate,
   optionally reduce hit counts, then paint.
3. The renderer samples the image with a full-screen textured triangle and
   alpha-blends the Qt-rendered HUD on top.
4. The chunk is displayed while the next one is scheduled, so the image
   refines in place.
5. Resizing or switching backends recreates the surface and restarts the
   accumulation.

### Shaders

All shaders live in `shaders/` and are compiled to SPIR-V by `glslc` at
configure time, then embedded with `xxd`.

| Shader | Role |
|--------|------|
| `fullscreen.vert` / `fullscreen.frag` | Present the compute image |
| `hud.frag` | Composite the RGBA HUD texture |
| `compute_common.glsl` | `Real` type selection (`REAL_BITS`), point layout, PCG helpers |
| `compute_iter.comp` | Escaping iterations and random-orbit sampling (`SET_ID` 0–4) |
| `compute_paint.comp` | Escape-time gradient or hit-density coloring |
| `compute_clear.comp` | Reset the accumulation buffers |
| `compute_max.comp` | Reduce the maximum hit count for normalization |

The compute shaders are compiled once per view and precision
(`-DREAL_BITS=32|64`), so the same source serves float and double builds.

## 🗂️ Repository layout

| Path | Contents |
|------|----------|
| `main.cpp` | Entry point, `--version`, CUDA device listing |
| `window.cpp/.h` | Main window, menus, shortcuts, fullscreen |
| `glwidget.cpp/.h` | Fractal state, input, progressive render loop, HUD text |
| `renderer.h` | Backend-agnostic renderer interface |
| `renderer_vulkan.cpp/.h` | Vulkan presentation backend and device selection |
| `presented_image.cpp/.h` | Owned image, memory, view, sampler |
| `compute_backend.cpp/.h` | `ComputeBackend` interface and factories |
| `backend_probe.cpp/.h` | Runtime backend and device probing |
| `compute_cuda.cpp`, `gpumandel.cu/.h` | CUDA backend and kernels |
| `compute_vulkan.cpp/.h` | Vulkan compute backend |
| `compute_cpu.cpp` | OpenMP CPU backend |
| `mandel_log.cpp/.h` | Debug logging via `MANDEL_DEBUG_LOG` |
| `shaders/` | GLSL sources for presentation, HUD and compute |
| `CMakeLists.txt` | Build configuration and shader embedding |

## 📝 Notes and limitations

- There are **no tests, linters or CI workflows** in this repository.
- The CUDA path needs both a CUDA runtime device and an NVIDIA Vulkan device,
  because the output is imported through external memory.
- Deep zoom is bounded by the active kernel's precision: roughly half the
  smaller viewport dimension times machine epsilon. Switch to `double` for
  deeper zooms.
- The CPU backend is the slowest path by a wide margin, and its Buddhabrot
  sampler uses a reduced orbit budget. It exists as a correctness fallback and
  for machines without a usable GPU.
- The project version is declared in `CMakeLists.txt`
  (`project(mandel VERSION …)`) and printed by `--version`; keep it in sync
  with the `vX.Y.Z` tag.

## 📄 License

Source files carry a `copyright by letonga 2015` header. No license file is
included in this repository.
