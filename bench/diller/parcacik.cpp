#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Parcacik { double x, y, vx, vy; };
static void adim(std::vector<Parcacik>& p, double dt) {
    for (auto& q : p) {
        q.vy = q.vy - 9.81 * dt;
        q.x = q.x + q.vx * dt;
        q.y = q.y + q.vy * dt;
        if (q.y < 0.0) { q.y = 0.0 - q.y; q.vy = 0.0 - q.vy * 0.9; }
    }
}
int main() {
    int64_t n = 1000000;
    std::vector<Parcacik> p;
    for (int64_t i = 0; i < n; ++i) p.push_back({0.0, (i % 100) * 1.0, (i % 7) * 0.5, 0.0});
    auto once = std::chrono::steady_clock::now();
    for (int k = 0; k < 100; ++k) adim(p, 0.01);
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - once;
    std::printf("ms %f\nsagla %.17g %.17g %.17g\n", ms.count(), p[12345].x, p[12345].y, p[n - 1].vy);
}
