from std.time import perf_counter_ns
from std.math import sqrt

@fieldwise_init
struct Govde(Copyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var vx: Float64
    var vy: Float64
    var vz: Float64
    var m: Float64

def main():
    var n = 3000
    var s = 42
    var g = List[Govde]()
    for _ in range(n):
        var v = List[Float64](length=7, fill=0.0)
        for t in range(7):
            s = (s * 1103515245 + 12345) % 2147483648
            v[t] = Float64(s) / 2147483648.0
        g.append(Govde(v[0], v[1], v[2], v[3] * 0.01, v[4] * 0.01, v[5] * 0.01, v[6] + 0.5))
    var ax = List[Float64](length=n, fill=0.0)
    var ay = List[Float64](length=n, fill=0.0)
    var az = List[Float64](length=n, fill=0.0)
    var dt = 0.001
    var once = perf_counter_ns()
    for _ in range(10):
        for i in range(n):
            var fx = 0.0
            var fy = 0.0
            var fz = 0.0
            for j in range(n):
                if j != i:
                    var dx = g[j].x - g[i].x
                    var dy = g[j].y - g[i].y
                    var dz = g[j].z - g[i].z
                    var d2 = dx * dx + dy * dy + dz * dz + 0.01
                    var k = g[j].m / (d2 * sqrt(d2))
                    fx = fx + dx * k
                    fy = fy + dy * k
                    fz = fz + dz * k
            ax[i] = fx
            ay[i] = fy
            az[i] = fz
        for i in range(n):
            g[i].vx += ax[i] * dt
            g[i].vy += ay[i] * dt
            g[i].vz += az[i] * dt
            g[i].x += g[i].vx * dt
            g[i].y += g[i].vy * dt
            g[i].z += g[i].vz * dt
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var t = 0.0
    for i in range(n):
        t = t + g[i].x + g[i].vy
    print("ms", sure)
    print("sagla", t, g[0].x, g[n - 1].vz)
