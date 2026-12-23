// Standart C++ (std::thread): satırlar ortak bir sayaçtan dinamik olarak alınır.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>
int main() {
    const int n = 2000, tur = 200;
    auto once = std::chrono::steady_clock::now();
    unsigned w = std::thread::hardware_concurrency();
    std::atomic<int> sonraki{0};
    std::vector<int64_t> parca(w, 0);
    std::vector<std::thread> iplikler;
    for (unsigned t = 0; t < w; ++t)
        iplikler.emplace_back([&, t] {
            int64_t ic = 0;
            for (int py; (py = sonraki.fetch_add(1)) < n;)
                for (int px = 0; px < n; ++px) {
                    double cx = px * 3.0 / n - 2.0, cy = py * 2.0 / n - 1.0, x = 0.0, y = 0.0;
                    int k = 0;
                    while (k < tur && x * x + y * y <= 4.0) {
                        double xt = x * x - y * y + cx;
                        y = 2.0 * x * y + cy;
                        x = xt;
                        ++k;
                    }
                    if (k == tur) ++ic;
                }
            parca[t] = ic;
        });
    for (auto& i : iplikler) i.join();
    int64_t ic = 0;
    for (auto v : parca) ic += v;
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << ic << "\n";
}
