#include "zaman.h"
typedef struct { double x, y, vx, vy; } Parcacik;
static void adim(Parcacik* p, long long n, double dt) {
    for (long long i = 0; i < n; ++i) {
        p[i].vy = p[i].vy - 9.81 * dt;
        p[i].x = p[i].x + p[i].vx * dt;
        p[i].y = p[i].y + p[i].vy * dt;
        if (p[i].y < 0.0) { p[i].y = 0.0 - p[i].y; p[i].vy = 0.0 - p[i].vy * 0.9; }
    }
}
int main(void) {
    long long n = 1000000;
    Parcacik* p = malloc(sizeof(Parcacik) * n);
    for (long long i = 0; i < n; ++i) p[i] = (Parcacik){0.0, (i % 100) * 1.0, (i % 7) * 0.5, 0.0};
    double once = zaman();
    for (int k = 0; k < 50; ++k) adim(p, n, 0.01);
    double sure = zaman() - once;
    printf("parcacik_ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, p[12345].x, p[12345].y, p[n - 1].vy);
    return 0;
}
