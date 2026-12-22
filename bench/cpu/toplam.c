#include "zaman.h"
static double topla(const double* l, long long n) {
    double t = 0.0;
    for (long long i = 0; i < n; ++i) t += l[i];
    return t;
}
int main(void) {
    long long n = 100000;
    double* l = malloc(sizeof(double) * n);
    for (long long i = 0; i < n; ++i) l[i] = (i % 1000) * 0.001;
    double once = zaman(), t = 0.0;
    for (int k = 0; k < 2000; ++k) t += topla(l, n);
    double sure = zaman() - once;
    printf("toplam_ms %f\nsagla %.17g\n", sure * 1000.0, t);
    free(l);
    return 0;
}
