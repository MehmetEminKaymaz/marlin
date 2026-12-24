#include <chrono>
#include <cstdint>
#include <iostream>
#include <unordered_map>
int main() {
    std::unordered_map<int64_t, int64_t> m;
    auto once = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < 10000000; ++i) {
        int64_t k = (i * 7919) % 100000;
        auto it = m.find(k);
        if (it != m.end()) it->second = it->second + 1;
        else m[k] = 1;
    }
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << m.size() << " " << m[0] << " " << m[99999] << "\n";
}
