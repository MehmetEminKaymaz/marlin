#include "zaman.h"
static void sirala(long long* a, long long lo, long long hi) {
    while (lo < hi) {
        long long pivot = a[(lo + hi) / 2], i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) ++i;
            while (a[j] > pivot) --j;
            if (i <= j) { long long t = a[i]; a[i] = a[j]; a[j] = t; ++i; --j; }
        }
        if (j - lo < hi - i) { sirala(a, lo, j); lo = i; }
        else { sirala(a, i, hi); hi = j; }
    }
}
int main(void) {
    long long n = 2000000, s = 12345;
    long long* a = malloc(sizeof(long long) * n);
    for (long long i = 0; i < n; ++i) { s = (s * 1103515245 + 12345) % 2147483648LL; a[i] = s; }
    double once = zaman();
    sirala(a, 0, n - 1);
    double sure = zaman() - once;
    printf("sirala_ms %f\nsagla %lld %lld %lld\n", sure * 1000.0, a[0], a[n / 2], a[n - 1]);
    return 0;
}
