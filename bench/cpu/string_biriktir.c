// Karşılaştırma: C'de tipik yol, kapasitesi iki katına büyüyen tampon.
#include "zaman.h"
typedef struct { char* d; long long n, cap; } Buf;
static void ekle(Buf* b, const char* s, long long n) {
    if (b->n + n + 1 > b->cap) { while (b->n + n + 1 > b->cap) b->cap = b->cap ? b->cap * 2 : 16; b->d = realloc(b->d, b->cap); }
    memcpy(b->d + b->n, s, n); b->n += n; b->d[b->n] = 0;
}
int main(void) {
    double once = zaman();
    Buf b = {0};
    for (long long i = 0; i < 100000; ++i) {
        char t[32]; int n = snprintf(t, sizeof t, "%lld", i % 10);
        ekle(&b, t, n);
        if (i % 1000 == 999) ekle(&b, ",", 1);
    }
    double sure = zaman() - once;
    printf("string_biriktir_ms %f\nsagla %lld %c %c\n", sure * 1000.0, b.n, b.d[0], b.d[b.n - 1]);
    return 0;
}
