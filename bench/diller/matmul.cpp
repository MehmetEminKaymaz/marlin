// Standart C++ (std::thread): satır blokları ipliklere bölünür, i-k-j sırası.
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
int main() {
    const int n = 1024;
    std::vector<double> a(n * n), b(n * n), c(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = ((i * 7 + j * 3) % 11) * 0.5 - 2.0;
            b[i * n + j] = ((i * 5 + j * 2) % 13) * 0.25 - 1.0;
        }
    auto once = std::chrono::steady_clock::now();
    int w = (int)std::thread::hardware_concurrency();
    std::vector<std::thread> iplikler;
    for (int t = 0; t < w; ++t)
        iplikler.emplace_back([&, t] {
            for (int i = n * t / w; i < n * (t + 1) / w; ++i)
                for (int k = 0; k < n; ++k) {
                    double aik = a[i * n + k];
                    for (int j = 0; j < n; ++j) c[i * n + j] += aik * b[k * n + j];
                }
        });
    for (auto& i : iplikler) i.join();
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    double t = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) t = t + c[i * n + j] * ((i + j) % 3);
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), t, c[0], c[n * n - 1]);
}
