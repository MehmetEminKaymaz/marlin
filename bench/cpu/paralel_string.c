// Karşılaştırma: OpenMP; stringler sabit, başvuru sayacı yok.
#include "zaman.h"
int main(void) {
    char adlar[8][16];
    for (int j = 0; j < 8; ++j) snprintf(adlar[j], sizeof adlar[j], "ad%d", j * 111);
    long long n = 4000000;
    long long* r = calloc(n, sizeof(long long));
    double once = zaman();
    for (int k = 0; k < 5; ++k) {
        #pragma omp parallel for
        for (long long i = 0; i < n; ++i) r[i] = (long long)strlen(adlar[i % 8]) + k;
    }
    double sure = zaman() - once;
    printf("paralel_string_ms %f\nsagla %lld %lld %lld\n", sure * 1000.0, r[0], r[7], r[n - 1]);
    return 0;
}
