#include "ortak.h"
int main(void) {
    long n = 16000000;
    double* x = malloc(sizeof(double) * n); double* y = malloc(sizeof(double) * n);
    #pragma omp parallel for
    for (long i = 0; i < n; ++i) { x[i] = (i % 1000) * 0.001; y[i] = (i % 7) * 0.5; }
    double once = zaman();
    for (int tur = 0; tur < 20; ++tur) {
        #pragma omp parallel for
        for (long i = 0; i < n; ++i) y[i] = x[i] * 1.5 + y[i] * 0.5 + 0.25;
    }
    double sure = zaman() - once;
    double t = 0.0;
    #pragma omp parallel for reduction(+:t)
    for (long i = 0; i < n; ++i) t += y[i];
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, t, y[0], y[n - 1]);
    return 0;
}
