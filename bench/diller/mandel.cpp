#include <chrono>
#include <cstdint>
#include <iostream>
static int64_t mandel(int n, int tur) {
    int64_t ic = 0;
    for (int py = 0; py < n; ++py)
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
    return ic;
}
int main() {
    auto once = std::chrono::steady_clock::now();
    int64_t r = mandel(1000, 200);
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << r << "\n";
}
