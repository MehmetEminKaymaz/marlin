#include <chrono>
#include <cstdint>
#include <iostream>
static int64_t fib(int64_t n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main() {
    auto once = std::chrono::steady_clock::now();
    int64_t r = fib(40);
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::cout << "ms " << ms.count() << "\nsagla " << r << "\n";
}
