// OpenMP: atama paralel; toplamlar dizi indirgemesiyle (reduction(+: toplam[:32])).
#include "ortak.h"
int main(void) {
    int n = 2000000, d = 4, k = 8;
    double* x = malloc(sizeof(double) * n * d);
    long long s = 7;
    for (int i = 0; i < n * d; ++i) { s = (s * 1103515245 + 12345) % 2147483648LL; x[i] = s / 2147483648.0; }
    double c[8 * 4];
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) c[j * d + t] = x[(j * 1000) * d + t];
    int* a = calloc(n, sizeof(int));
    double once = zaman();
    for (int tur = 0; tur < 20; ++tur) {
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            double enIyi = 1.0e300; int secilen = 0;
            for (int j = 0; j < k; ++j) {
                double u = 0.0;
                for (int t = 0; t < d; ++t) { double f = x[i * d + t] - c[j * d + t]; u = u + f * f; }
                if (u < enIyi) { enIyi = u; secilen = j; }
            }
            a[i] = secilen;
        }
        double toplam[8 * 4] = {0}, say[8] = {0};
        #pragma omp parallel for reduction(+: toplam[:32], say[:8])
        for (int i = 0; i < n; ++i) {
            int j = a[i];
            say[j] += 1.0;
            for (int t = 0; t < d; ++t) toplam[j * d + t] += x[i * d + t];
        }
        for (int j = 0; j < k; ++j)
            if (say[j] > 0.0) for (int t = 0; t < d; ++t) c[j * d + t] = toplam[j * d + t] / say[j];
    }
    double sure = zaman() - once;
    double h = 0.0;
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) h = h + c[j * d + t] * (j + 1);
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, h, c[0], c[k * d - 1]);
    return 0;
}
