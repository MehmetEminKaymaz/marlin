#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Govde { double x, y, z, vx, vy, vz, m; };
int main() {
    int64_t n = 3000, s = 42;
    std::vector<Govde> g;
    for (int64_t i = 0; i < n; ++i) {
        double v[7];
        for (double& e : v) { s = (s * 1103515245 + 12345) % 2147483648LL; e = s / 2147483648.0; }
        g.push_back({v[0], v[1], v[2], v[3] * 0.01, v[4] * 0.01, v[5] * 0.01, v[6] + 0.5});
    }
    std::vector<double> ax(n), ay(n), az(n);
    double dt = 0.001;
    auto once = std::chrono::steady_clock::now();
    for (int adim = 0; adim < 10; ++adim) {
        for (int64_t i = 0; i < n; ++i) {
            double fx = 0.0, fy = 0.0, fz = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                if (j != i) {
                    double dx = g[j].x - g[i].x, dy = g[j].y - g[i].y, dz = g[j].z - g[i].z;
                    double d2 = dx * dx + dy * dy + dz * dz + 0.01;
                    double k = g[j].m / (d2 * std::sqrt(d2));
                    fx = fx + dx * k; fy = fy + dy * k; fz = fz + dz * k;
                }
            }
            ax[i] = fx; ay[i] = fy; az[i] = fz;
        }
        for (int64_t i = 0; i < n; ++i) {
            g[i].vx += ax[i] * dt; g[i].vy += ay[i] * dt; g[i].vz += az[i] * dt;
            g[i].x += g[i].vx * dt; g[i].y += g[i].vy * dt; g[i].z += g[i].vz * dt;
        }
    }
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    double t = 0.0;
    for (auto& b : g) t = t + b.x + b.vy;
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), t, g[0].x, g[n - 1].vz);
}
