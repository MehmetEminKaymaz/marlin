#include "zaman.h"
static void saxpy(double a, const double* x, double* y, long long n) {
    for (long long i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
int main(void) {
    long long n = 100000;
    double* x = malloc(sizeof(double) * n);
    double* y = malloc(sizeof(double) * n);
    for (long long i = 0; i < n; ++i) { x[i] = (i % 100) * 0.01; y[i] = 1.0; }
    double once = zaman();
    for (int k = 0; k < 2000; ++k) saxpy(0.5, x, y, n);
    double sure = zaman() - once;
    printf("saxpy_ms %f\nsagla %.17g %.17g\n", sure * 1000.0, y[12345], y[n - 1]);
    free(x); free(y);
    return 0;
}
