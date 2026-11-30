// Shared definitions for the Vulkan compute fractal kernels.
// Compiled twice, with -DREAL_BITS=32 (float) and 64 (double).

#if REAL_BITS == 64
#define REAL double
#else
#define REAL float
#endif

// Matches MandelPointF/MandelPointD in compute_vulkan.cpp and the
// MandelPoint<T> layout used by the CUDA kernels.
struct Point {
    REAL zx, zy;
    uint iterations;
    uint pathIterations;
    uint hits;
};

// Counter-based PCG32 hash. curand is not available outside CUDA, so the
// Buddhabrot sampler derives its stream from (seed, invocation).
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float nextUniform(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    uint r = (word >> 22u) ^ word;
    // curand_uniform returns (0, 1]; 2^-32 offset keeps 0 out.
    return (float(r) + 0.5) * (1.0 / 4294967296.0);
}

bool escaped(REAL zx, REAL zy) {
    return zx * zx + zy * zy > REAL(4.0);
}
