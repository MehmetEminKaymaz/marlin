// OpenMP: satırlar çekirdeklere dağıtılır, iç döngü i-k-j sırasıyla.
#include "ortak.h"
int main(void) {
    int n = 1024;
    double* a = calloc((size_t)n * n, 8); double* b = calloc((size_t)n * n, 8); double* c = calloc((size_t)n * n, 8);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = ((i * 7 + j * 3) % 11) * 0.5 - 2.0;
            b[i * n + j] = ((i * 5 + j * 2) % 13) * 0.25 - 1.0;
        }
    double once = zaman();
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; ++j) c[i * n + j] += aik * b[k * n + j];
        }
    double sure = zaman() - once;
    double t = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) t = t + c[i * n + j] * ((i + j) % 3);
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, t, c[0], c[n * n - 1]);
    return 0;
}
