#include "zaman.h"
static long long fib(long long n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main(void) {
    double once = zaman();
    long long r = fib(35);
    double sure = zaman() - once;
    printf("fib_ms %f\nsagla %lld\n", sure * 1000.0, r);
    return 0;
}
