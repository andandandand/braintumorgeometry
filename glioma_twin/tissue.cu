// Closed faces point back to the same voxel, yielding exactly zero flux.
// Match growth.py's per-axis plus, minus order and separate rounded operations.
#include <cuda_runtime.h>
#include <cfloat>

__global__ void diffuse(const float* __restrict__ c, const float* __restrict__ d,
                        const int* __restrict__ neighbor, const float* __restrict__ decay,
                        float* __restrict__ out, int n, float scale, bool react) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float x = c[i], k = d[i], y = x;
    #pragma unroll
    for (int face = 0; face < 6; ++face) {
        int j = neighbor[face*n + i];
        float v = c[j], h = d[j];
        bool plus = (face % 2 == 0);
        float lo = plus ? k : h, hi = plus ? h : k;
        float w = (scale * lo) * hi / fmaxf(lo + hi, FLT_MIN);
        float flux = (plus ? v - x : x - v) * w;
        y = plus ? y + flux : y - flux;
    }
    out[i] = react ? y / (y + (1.0f-y)*decay[i]) : y;
}

extern "C" int step(const float *c, const float *d, const int *neighbors,
                    const float *decay, float *out, int n, float scale, int react,
                    cudaStream_t stream) {
    diffuse<<<(n+255)/256, 256, 0, stream>>>(c, d, neighbors, decay, out, n, scale, react);
    return cudaGetLastError();
}
