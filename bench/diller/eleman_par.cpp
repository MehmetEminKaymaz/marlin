// Standart C++ (std::thread): dizi iplik sayısı kadar parçaya bölünür.
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
template <class F> static void paralel(long n, F f) {
    int w = (int)std::thread::hardware_concurrency();
    std::vector<std::thread> iplikler;
    for (int t = 0; t < w; ++t) iplikler.emplace_back([=] { f(n * t / w, n * (t + 1) / w, t); });
    for (auto& i : iplikler) i.join();
}
int main() {
    const long n = 16000000;
    std::vector<double> x(n), y(n);
    paralel(n, [&](long a, long b, int) { for (long i = a; i < b; ++i) { x[i] = (i % 1000) * 0.001; y[i] = (i % 7) * 0.5; } });
    auto once = std::chrono::steady_clock::now();
    for (int tur = 0; tur < 20; ++tur)
        paralel(n, [&](long a, long b, int) { for (long i = a; i < b; ++i) y[i] = x[i] * 1.5 + y[i] * 0.5 + 0.25; });
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::vector<double> parca(std::thread::hardware_concurrency(), 0.0);
    paralel(n, [&](long a, long b, int t) { double s = 0; for (long i = a; i < b; ++i) s += y[i]; parca[t] = s; });
    double t = 0.0;
    for (double v : parca) t += v;
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), t, y[0], y[n - 1]);
}
