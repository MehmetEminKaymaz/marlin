// CUDA C: atama çekirdeği; toplamlar önce blok içinde paylaşımlı bellekte
// (atomicAdd), sonra blok başına bir kez genel bellekte toplanır.
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>
static double zaman() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
constexpr int D = 4, K = 8, B = 256;
__global__ void ata(const double* x, const double* c, int* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double enIyi = 1.0e300; int secilen = 0;
    for (int j = 0; j < K; ++j) {
        double u = 0.0;
        for (int t = 0; t < D; ++t) { double f = x[i * D + t] - c[j * D + t]; u = u + f * f; }
        if (u < enIyi) { enIyi = u; secilen = j; }
    }
    a[i] = secilen;
}
__global__ void topla(const double* x, const int* a, double* toplam, double* say, int n) {
    __shared__ double st[K * D], ss[K];
    if (threadIdx.x < K * D) st[threadIdx.x] = 0.0;
    if (threadIdx.x < K) ss[threadIdx.x] = 0.0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        int j = a[i];
        atomicAdd(&ss[j], 1.0);
        for (int t = 0; t < D; ++t) atomicAdd(&st[j * D + t], x[i * D + t]);
    }
    __syncthreads();
    if (threadIdx.x < K * D) atomicAdd(&toplam[threadIdx.x], st[threadIdx.x]);
    if (threadIdx.x < K) atomicAdd(&say[threadIdx.x], ss[threadIdx.x]);
}
__global__ void bol(double* c, const double* toplam, const double* say) {
    int e = threadIdx.x;
    if (e < K * D && say[e / D] > 0.0) c[e] = toplam[e] / say[e / D];
}
static void kmeans(const double* hx, const double* hc0, double* hc, int n, int turlar) {
    double *x, *c, *toplam, *say; int* a;
    cudaMalloc(&x, sizeof(double) * n * D); cudaMalloc(&c, sizeof(double) * K * D);
    cudaMalloc(&toplam, sizeof(double) * K * D); cudaMalloc(&say, sizeof(double) * K); cudaMalloc(&a, sizeof(int) * n);
    cudaMemcpy(x, hx, sizeof(double) * n * D, cudaMemcpyHostToDevice);
    cudaMemcpy(c, hc0, sizeof(double) * K * D, cudaMemcpyHostToDevice);
    for (int tur = 0; tur < turlar; ++tur) {
        ata<<<(n + B - 1) / B, B>>>(x, c, a, n);
        cudaMemset(toplam, 0, sizeof(double) * K * D); cudaMemset(say, 0, sizeof(double) * K);
        topla<<<512, B>>>(x, a, toplam, say, n);
        bol<<<1, 32>>>(c, toplam, say);
    }
    cudaMemcpy(hc, c, sizeof(double) * K * D, cudaMemcpyDeviceToHost);
    cudaFree(x); cudaFree(c); cudaFree(toplam); cudaFree(say); cudaFree(a);
}
int main() {
    const int n = 2000000;
    double* x = (double*)malloc(sizeof(double) * n * D);
    long long s = 7;
    for (int i = 0; i < n * D; ++i) { s = (s * 1103515245 + 12345) % 2147483648LL; x[i] = s / 2147483648.0; }
    double c0[K * D], c[K * D];
    for (int j = 0; j < K; ++j) for (int t = 0; t < D; ++t) c0[j * D + t] = x[(j * 1000) * D + t];
    kmeans(x, c0, c, n, 1);                       // ısınma
    double once = zaman();
    kmeans(x, c0, c, n, 20);
    double sure = zaman() - once;
    double h = 0.0;
    for (int j = 0; j < K; ++j) for (int t = 0; t < D; ++t) h = h + c[j * D + t] * (j + 1);
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, h, c[0], c[K * D - 1]);
    return 0;
}
