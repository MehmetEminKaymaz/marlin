// Karşılaştırma: açık adresli basit hash tablosu (anahtar sırası tutulmaz).
#include "zaman.h"
typedef struct { long long* k; long long* v; char* dolu; long long kap, say; } Map;
static unsigned long long h(long long k) { unsigned long long x = (unsigned long long)k; x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
static long long* bul(Map* m, long long k, int ekle);
static void buyut(Map* m) {
    Map y = { calloc(m->kap * 2, 8), calloc(m->kap * 2, 8), calloc(m->kap * 2, 1), m->kap * 2, 0 };
    for (long long i = 0; i < m->kap; ++i) if (m->dolu[i]) *bul(&y, m->k[i], 1) = m->v[i];
    free(m->k); free(m->v); free(m->dolu); *m = y;
}
static long long* bul(Map* m, long long k, int ekle) {
    if (ekle && (m->say + 1) * 2 > m->kap) buyut(m);
    for (unsigned long long i = h(k) & (m->kap - 1);; i = (i + 1) & (m->kap - 1)) {
        if (!m->dolu[i]) {
            if (!ekle) return NULL;
            m->dolu[i] = 1; m->k[i] = k; m->v[i] = 0; m->say++;
            return &m->v[i];
        }
        if (m->k[i] == k) return &m->v[i];
    }
}
int main(void) {
    Map m = { calloc(16, 8), calloc(16, 8), calloc(16, 1), 16, 0 };
    double once = zaman();
    for (long long i = 0; i < 2000000; ++i) {
        long long k = (i * 7919) % 100000;
        long long* v = bul(&m, k, 0);
        if (v) *v = *v + 1; else *bul(&m, k, 1) = 1;
    }
    double sure = zaman() - once;
    printf("map_ms %f\nsagla %lld %lld %lld\n", sure * 1000.0, m.say, *bul(&m, 0, 0), *bul(&m, 99999, 0));
    return 0;
}
