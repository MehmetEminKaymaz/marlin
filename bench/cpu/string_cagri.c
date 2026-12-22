// Karşılaştırma: stringler sabit; parametre ve dizi elemanı yalnızca işaretçi.
#include "zaman.h"
static long long puan(const char* s, long long k) { return (long long)strlen(s) + k; }
int main(void) {
    char adlar[16][16];
    for (int j = 0; j < 16; ++j) snprintf(adlar[j], sizeof adlar[j], "ad%d", j * 7);
    const char* kopya[16];
    for (int j = 0; j < 16; ++j) kopya[j] = "";
    double once = zaman();
    long long toplam = 0;
    for (long long i = 0; i < 5000000; ++i) {
        const char* s = adlar[i % 16];
        toplam += puan(s, i % 3);
        kopya[i % 16] = s;
    }
    double sure = zaman() - once;
    printf("string_cagri_ms %f\nsagla %lld %lld\n", sure * 1000.0, toplam, (long long)strlen(kopya[5]));
    return 0;
}
