#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
int main() {
    const int n = 1000000, d = 4, k = 8;
    std::vector<double> x(n * d);
    int64_t s = 7;
    for (auto& v : x) { s = (s * 1103515245 + 12345) % 2147483648LL; v = s / 2147483648.0; }
    std::array<double, k * d> c{}, toplam{};
    std::array<double, k> say{};
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) c[j * d + t] = x[(j * 1000) * d + t];
    std::vector<int> a(n);
    auto once = std::chrono::steady_clock::now();
    for (int tur = 0; tur < 20; ++tur) {
        for (int i = 0; i < n; ++i) {
            double enIyi = 1.0e300; int secilen = 0;
            for (int j = 0; j < k; ++j) {
                double u = 0.0;
                for (int t = 0; t < d; ++t) { double f = x[i * d + t] - c[j * d + t]; u = u + f * f; }
                if (u < enIyi) { enIyi = u; secilen = j; }
            }
            a[i] = secilen;
        }
        toplam.fill(0.0); say.fill(0.0);
        for (int i = 0; i < n; ++i) {
            int j = a[i];
            say[j] = say[j] + 1.0;
            for (int t = 0; t < d; ++t) toplam[j * d + t] = toplam[j * d + t] + x[i * d + t];
        }
        for (int j = 0; j < k; ++j)
            if (say[j] > 0.0) for (int t = 0; t < d; ++t) c[j * d + t] = toplam[j * d + t] / say[j];
    }
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    double h = 0.0;
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) h = h + c[j * d + t] * (j + 1);
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), h, c[0], c[k * d - 1]);
}
