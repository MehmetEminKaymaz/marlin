#include "ortak.h"
static long long fib(long long n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
int main(void) {
    double once = zaman();
    long long r = fib(40);
    printf("ms %f\nsagla %lld\n", (zaman() - once) * 1000.0, r);
    return 0;
}
