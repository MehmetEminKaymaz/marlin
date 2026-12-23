// Standart C++ (std::thread): her iplik kendi parçasındaki noktaları atar,
// sonra kendi ara toplamlarını tutar; ara toplamlar iplik sırasıyla birleştirilir.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>
int main() {
    const int n = 2000000, d = 4, k = 8;
    std::vector<double> x(n * d);
    int64_t s = 7;
    for (auto& v : x) { s = (s * 1103515245 + 12345) % 2147483648LL; v = s / 2147483648.0; }
    std::array<double, k * d> c{};
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) c[j * d + t] = x[(j * 1000) * d + t];
    const int w = (int)std::thread::hardware_concurrency();
    struct Ara { std::array<double, k * d> toplam; std::array<double, k> say; };
    std::vector<Ara> ara(w);
    std::vector<int> a(n);
    auto once = std::chrono::steady_clock::now();
    for (int tur = 0; tur < 20; ++tur) {
        std::vector<std::thread> iplikler;
        for (int p = 0; p < w; ++p)
            iplikler.emplace_back([&, p] {
                Ara& r = ara[p];
                r.toplam.fill(0.0); r.say.fill(0.0);
                int bas = (int)((int64_t)n * p / w), son = (int)((int64_t)n * (p + 1) / w);
                for (int i = bas; i < son; ++i) {          // 1. atama (diğer dillerdeki gibi ayrı geçiş)
                    double enIyi = 1.0e300; int secilen = 0;
                    for (int j = 0; j < k; ++j) {
                        double u = 0.0;
                        for (int t = 0; t < d; ++t) { double f = x[i * d + t] - c[j * d + t]; u = u + f * f; }
                        if (u < enIyi) { enIyi = u; secilen = j; }
                    }
                    a[i] = secilen;
                }
                for (int i = bas; i < son; ++i) {          // 2. ara toplamlar
                    int j = a[i];
                    r.say[j] += 1.0;
                    for (int t = 0; t < d; ++t) r.toplam[j * d + t] += x[i * d + t];
                }
            });
        for (auto& i : iplikler) i.join();
        for (int j = 0; j < k; ++j) {
            double say = 0.0, toplam[d] = {0};
            for (auto& r : ara) { say += r.say[j]; for (int t = 0; t < d; ++t) toplam[t] += r.toplam[j * d + t]; }
            if (say > 0.0) for (int t = 0; t < d; ++t) c[j * d + t] = toplam[t] / say;
        }
    }
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    double h = 0.0;
    for (int j = 0; j < k; ++j) for (int t = 0; t < d; ++t) h = h + c[j * d + t] * (j + 1);
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), h, c[0], c[k * d - 1]);
}
