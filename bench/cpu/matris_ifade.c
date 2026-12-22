// Karşılaştırma: OpenMP.
#include "zaman.h"
int main(void) {
    long long n = 2048LL * 2048;
    double* a = malloc(sizeof(double) * n);
    double* b = malloc(sizeof(double) * n);
    double* c = malloc(sizeof(double) * n);
    double* x = malloc(sizeof(double) * n);
    double* y = malloc(sizeof(double) * n);
    for (long long i = 0; i < n; ++i) { a[i] = 1.0; b[i] = 0.25; c[i] = 0.125; }
    double once = zaman();
    memcpy(x, a, sizeof(double) * n);
    for (int k = 0; k < 20; ++k) {
        #pragma omp parallel for
        for (long long i = 0; i < n; ++i) y[i] = x[i] * 0.5 + b[i];
        #pragma omp parallel for
        for (long long i = 0; i < n; ++i) x[i] = y[i] * 0.5 - c[i];
    }
    double sure = zaman() - once;
    printf("matris_ifade_ms %f\nsagla %.17g %.17g\n", sure * 1000.0, x[17 * 2048 + 33], x[n - 1]);
    return 0;
}
