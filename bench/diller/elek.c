#include "ortak.h"
static long long elek(long long n) {
    int* asal = NULL;
    long long len = 0, cap = 0;
    for (long long i = 0; i <= n; ++i) {          // Marlin'deki push ile aynı: büyüyen dizi
        if (len == cap) { cap = cap ? cap * 2 : 4; asal = realloc(asal, sizeof(int) * cap); }
        asal[len++] = 1;
    }
    asal[0] = asal[1] = 0;
    for (long long i = 2; i * i <= n; ++i)
        if (asal[i] == 1)
            for (long long j = i * i; j <= n; j += i) asal[j] = 0;
    long long say = 0;
    for (long long k = 0; k <= n; ++k) say += asal[k];
    free(asal);
    return say;
}
int main(void) {
    double once = zaman();
    long long s = 0;
    for (int k = 0; k < 3; ++k) s += elek(20000000);
    printf("ms %f\nsagla %lld\n", (zaman() - once) * 1000.0, s);
    return 0;
}
