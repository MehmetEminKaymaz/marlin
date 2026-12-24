#include "ortak.h"
typedef struct { double x, y, z, vx, vy, vz, m; } Govde;
int main(void) {
    long long n = 3000, s = 42;
    Govde* g = malloc(sizeof(Govde) * n);
    for (long long i = 0; i < n; ++i) {
        double v[7];
        for (int t = 0; t < 7; ++t) { s = (s * 1103515245 + 12345) % 2147483648LL; v[t] = s / 2147483648.0; }
        g[i] = (Govde){v[0], v[1], v[2], v[3] * 0.01, v[4] * 0.01, v[5] * 0.01, v[6] + 0.5};
    }
    double* ax = calloc(n, 8); double* ay = calloc(n, 8); double* az = calloc(n, 8);
    double dt = 0.001;
    double once = zaman();
    for (int adim = 0; adim < 10; ++adim) {
        for (long long i = 0; i < n; ++i) {
            double fx = 0.0, fy = 0.0, fz = 0.0;
            for (long long j = 0; j < n; ++j) {
                if (j != i) {
                    double dx = g[j].x - g[i].x, dy = g[j].y - g[i].y, dz = g[j].z - g[i].z;
                    double d2 = dx * dx + dy * dy + dz * dz + 0.01;
                    double k = g[j].m / (d2 * sqrt(d2));
                    fx = fx + dx * k; fy = fy + dy * k; fz = fz + dz * k;
                }
            }
            ax[i] = fx; ay[i] = fy; az[i] = fz;
        }
        for (long long i = 0; i < n; ++i) {
            g[i].vx += ax[i] * dt; g[i].vy += ay[i] * dt; g[i].vz += az[i] * dt;
            g[i].x += g[i].vx * dt; g[i].y += g[i].vy * dt; g[i].z += g[i].vz * dt;
        }
    }
    double sure = zaman() - once;
    double t = 0.0;
    for (long long i = 0; i < n; ++i) t = t + g[i].x + g[i].vy;
    printf("ms %f\nsagla %.17g %.17g %.17g\n", sure * 1000.0, t, g[0].x, g[n - 1].vz);
    free(g); free(ax); free(ay); free(az);
    return 0;
}
