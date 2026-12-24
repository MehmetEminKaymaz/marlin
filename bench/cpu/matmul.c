// Karşılaştırma: OpenMP ile paralel, i-k-j sıralı basit çarpım (BLAS değil).
#include "zaman.h"
int main(void) {
    int n = 1024;
    double* a = malloc(sizeof(double) * n * n);
    double* b = malloc(sizeof(double) * n * n);
    double* c = calloc((size_t)n * n, sizeof(double));
    for (long long i = 0; i < (long long)n * n; ++i) { a[i] = 0.001; b[i] = 0.002; }
    double once = zaman();
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; ++j) c[i * n + j] += aik * b[k * n + j];
        }
    double sure = zaman() - once;
    printf("matmul_ms %f\nsagla %.17g\n", sure * 1000.0, c[5 * n + 7]);
    return 0;
}
