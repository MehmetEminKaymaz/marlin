// Marlin'in stringleriyle aynı iş: her birleştirme yeni bir yer ayırır.
#include "ortak.h"
typedef struct { long long length; char data[]; } Str;
static Str* yeni(const char* d, long long n) {
    Str* s = malloc(sizeof(Str) + n + 1);
    s->length = n; memcpy(s->data, d, n); s->data[n] = 0;
    return s;
}
static Str* str_int(long long v) { char b[32]; int n = snprintf(b, sizeof b, "%lld", v); return yeni(b, n); }
static Str* birlestir(Str* a, Str* b) {
    Str* s = malloc(sizeof(Str) + a->length + b->length + 1);
    s->length = a->length + b->length;
    memcpy(s->data, a->data, a->length); memcpy(s->data + a->length, b->data, b->length);
    s->data[s->length] = 0;
    return s;
}
int main(void) {
    double once = zaman();
    long long toplam = 0;
    Str* k = yeni("k", 1); Str* tire = yeni("-", 1);
    for (long long i = 0; i < 3000000; ++i) {
        Str* a = str_int(i); Str* b = birlestir(k, a); free(a);
        Str* c = birlestir(b, tire); free(b);
        Str* d = str_int(i % 97); Str* s = birlestir(c, d); free(c); free(d);
        toplam += s->length;
        if (s->length == 10 && memcmp(s->data, "k500000-62", 10) == 0) toplam += 1000000;
        free(s);
    }
    printf("ms %f\nsagla %lld\n", (zaman() - once) * 1000.0, toplam);
    return 0;
}
