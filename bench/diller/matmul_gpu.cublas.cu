// Kütüphane referansı: cuBLAS SGEMM (NVIDIA'nın elle ayarlanmış çekirdekleri), kopyalama dahil.
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cublas_v2.h>
#include <cuda_runtime.h>
static double zaman() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void calistir(cublasHandle_t h, const float* ha, const float* hb, float* hc, int n) {
    float *a, *b, *c; size_t boyut = sizeof(float) * n * n;
    cudaMalloc(&a, boyut); cudaMalloc(&b, boyut); cudaMalloc(&c, boyut);
    cudaMemcpy(a, ha, boyut, cudaMemcpyHostToDevice); cudaMemcpy(b, hb, boyut, cudaMemcpyHostToDevice);
    const float bir = 1.0f, sifir = 0.0f;
    // Satır sıralı C = A * B, sütun sıralı cuBLAS için C^T = B^T * A^T olarak çağrılır.
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &bir, b, n, a, n, &sifir, c, n);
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
    cublasHandle_t h;
    cublasCreate(&h);
    calistir(h, a, b, c, n);                      // ısınma
    double once = zaman();
    for (int r = 0; r < 5; ++r) calistir(h, a, b, c, n);
    double sure = (zaman() - once) / 5.0;
    double t = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) t = t + (double)c[i * n + j] * ((i + j) % 3);
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, t, (double)c[0], (double)c[n * n - 1]);
    cublasDestroy(h);
    return 0;
}
