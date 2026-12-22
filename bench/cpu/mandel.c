#include "zaman.h"
static long long mandel(int n, int tur) {
    long long ic = 0;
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
int main(void) {
    double once = zaman();
    long long r = mandel(1000, 200);
    double sure = zaman() - once;
    printf("mandel_ms %f\nsagla %lld\n", sure * 1000.0, r);
    return 0;
}
