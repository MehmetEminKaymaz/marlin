#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
static int64_t elek(int64_t n) {
    std::vector<int> asal;
    for (int64_t i = 0; i <= n; ++i) asal.push_back(1);
    asal[0] = asal[1] = 0;
    for (int64_t i = 2; i * i <= n; ++i)
        if (asal[i] == 1)
            for (int64_t j = i * i; j <= n; j += i) asal[j] = 0;
    int64_t say = 0;
    for (int64_t k = 0; k <= n; ++k) say += asal[k];
    return say;
}
int main() {
    auto once = std::chrono::steady_clock::now();
    int64_t s = 0;
    for (int k = 0; k < 3; ++k) s += elek(20000000);
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << s << "\n";
}
