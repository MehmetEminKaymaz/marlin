#include "zaman.h"
static double* carp(const double* a, const double* b, int n) {
    double* c = calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; ++j) c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
        }
    return c;
}
int main(void) {
    int n = 512;
    double* a = malloc(sizeof(double) * n * n);
    double* b = malloc(sizeof(double) * n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = ((i * 7 + j) % 13) * 0.1;
            b[i * n + j] = ((i + j * 3) % 11) * 0.1;
        }
    double once = zaman();
    double* c = carp(a, b, n);
    double sure = zaman() - once;
    printf("matris_dongu_ms %f\nsagla %.17g %.17g\n", sure * 1000.0, c[3 * n + 5], c[(n - 1) * n + n - 1]);
    return 0;
}
