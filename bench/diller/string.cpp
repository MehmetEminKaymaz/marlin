#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
int main() {
    auto once = std::chrono::steady_clock::now();
    int64_t toplam = 0;
    for (int64_t i = 0; i < 3000000; ++i) {
        std::string s = "k" + std::to_string(i) + "-" + std::to_string(i % 97);
        toplam += (int64_t)s.size();
        if (s == "k500000-62") toplam += 1000000;
    }
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << toplam << "\n";
}
