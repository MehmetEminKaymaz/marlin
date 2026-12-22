// Karşılaştırma: OpenMP.
#include "zaman.h"
static void adim(const double* x, double* y, long long n) {
    #pragma omp parallel for
    for (long long i = 0; i < n; ++i) y[i] = sqrt(x[i]) * 1.5 + y[i] * 0.5;
}
int main(void) {
    long long n = 10000000;
    double* x = malloc(sizeof(double) * n);
    double* y = malloc(sizeof(double) * n);
    for (long long i = 0; i < n; ++i) { x[i] = (i % 1000) * 1.0; y[i] = 0.0; }
    double once = zaman();
    for (int k = 0; k < 20; ++k) adim(x, y, n);
    double sure = zaman() - once;
    printf("paralel_ms %f\nsagla %.17g %.17g\n", sure * 1000.0, y[999], y[n - 2]);
    return 0;
}
