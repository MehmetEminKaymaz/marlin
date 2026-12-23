// CUDA C: ders kitabı döşemeli çekirdek (32x32 paylaşımlı bellek döşemesi), kopyalama dahil.
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>
static double zaman() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
constexpr int T = 32;
__global__ void carp(const float* a, const float* b, float* c, int n) {
    __shared__ float as[T][T], bs[T][T];
    int r = blockIdx.y * T + threadIdx.y, s = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < n; k0 += T) {
        as[threadIdx.y][threadIdx.x] = (r < n && k0 + threadIdx.x < n) ? a[r * n + k0 + threadIdx.x] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (s < n && k0 + threadIdx.y < n) ? b[(k0 + threadIdx.y) * n + s] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += as[threadIdx.y][k] * bs[k][threadIdx.x];
        __syncthreads();
    }
    if (r < n && s < n) c[r * n + s] = acc;
}
static void calistir(const float* ha, const float* hb, float* hc, int n) {
    float *a, *b, *c; size_t boyut = sizeof(float) * n * n;
    cudaMalloc(&a, boyut); cudaMalloc(&b, boyut); cudaMalloc(&c, boyut);
    cudaMemcpy(a, ha, boyut, cudaMemcpyHostToDevice); cudaMemcpy(b, hb, boyut, cudaMemcpyHostToDevice);
    carp<<<dim3((n + T - 1) / T, (n + T - 1) / T), dim3(T, T)>>>(a, b, c, n);
    cudaMemcpy(hc, c, boyut, cudaMemcpyDeviceToHost);
    cudaFree(a); cudaFree(b); cudaFree(c);
}
int main() {
    const int n = 2048;
    float* a = (float*)malloc(sizeof(float) * n * n); float* b = (float*)malloc(sizeof(float) * n * n);
    float* c = (float*)malloc(sizeof(float) * n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = ((i * 7 + j * 3) % 11) * 0.5f - 2.0f;
            b[i * n + j] = ((i * 5 + j * 2) % 13) * 0.25f - 1.0f;
        }
    calistir(a, b, c, n);                         // ısınma
    double once = zaman();
    for (int r = 0; r < 5; ++r) calistir(a, b, c, n);
    double sure = (zaman() - once) / 5.0;
    double t = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) t = t + (double)c[i * n + j] * ((i + j) % 3);
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, t, (double)c[0], (double)c[n * n - 1]);
    return 0;
}
