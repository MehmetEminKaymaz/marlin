// Karşılaştırma: OpenMP, `parallel for simd reduction` (toplama sırası
// serbest: hem çekirdeklere hem vektör kanallarına bölünür).
#include "zaman.h"
int main(void) {
    long long n = 2048;
    double* a = malloc(sizeof(double) * n * n);
    double* b = malloc(sizeof(double) * n * n);
    for (long long i = 0; i < n; ++i)
        for (long long j = 0; j < n; ++j) {
            a[i * n + j] = ((i * 7 + j) % 13) * 0.5;
            b[i * n + j] = ((i + j * 3) % 11) * 0.25;
        }
    double once = zaman();
    double t = 0.0;
    for (int k = 0; k < 20; ++k) {
        double s = 0.0;
        #pragma omp parallel for simd reduction(+:s)
        for (long long i = 0; i < n * n; ++i) s += a[i] * b[i] + k;
        t += s;
    }
    double sure = zaman() - once;
    printf("matris_toplam_ms %f\nsagla %.17g\n", sure * 1000.0, t);
    return 0;
}
