// Karşılaştırma: sıralı C (küçük işte paralellik kazandırmaz).
#include "zaman.h"
int main(void) {
    enum { N = 32 * 32 };
    static double x[N], b[N], c[N];
    for (int i = 0; i < N; ++i) { x[i] = 1.0; b[i] = 0.25; c[i] = 0.5; }
    double once = zaman();
    double s = 0.0;
    for (int k = 0; k < 200000; ++k) {
        for (int i = 0; i < N; ++i) x[i] = x[i] * 0.5 + b[i];
        double t = 0.0;
        for (int i = 0; i < N; ++i) t += x[i] * c[i];
        s += t;
    }
    double sure = zaman() - once;
    printf("kucuk_matris_ms %f\nsagla %.17g %.17g\n", sure * 1000.0, s, x[3 * 32 + 7]);
    return 0;
}
