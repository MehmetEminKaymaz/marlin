#include <chrono>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>
static void sirala(std::vector<int64_t>& a, int64_t lo, int64_t hi) {
    while (lo < hi) {
        int64_t pivot = a[(lo + hi) / 2], i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) ++i;
            while (a[j] > pivot) --j;
            if (i <= j) { std::swap(a[i], a[j]); ++i; --j; }
        }
        if (j - lo < hi - i) { sirala(a, lo, j); lo = i; }
        else { sirala(a, i, hi); hi = j; }
    }
}
int main() {
    int64_t n = 2000000, s = 12345;
    std::vector<int64_t> a;
    for (int64_t i = 0; i < n; ++i) { s = (s * 1103515245 + 12345) % 2147483648LL; a.push_back(s); }
    auto once = std::chrono::steady_clock::now();
    sirala(a, 0, n - 1);
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << a[0] << " " << a[n / 2] << " " << a[n - 1] << "\n";
}
