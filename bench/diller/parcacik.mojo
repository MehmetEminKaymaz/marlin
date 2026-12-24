from std.time import perf_counter_ns

@fieldwise_init
struct Parcacik(Copyable, Movable):
    var x: Float64
    var y: Float64
    var vx: Float64
    var vy: Float64

def adim(mut p: List[Parcacik], dt: Float64):
    for i in range(len(p)):
        p[i].vy = p[i].vy - 9.81 * dt
        p[i].x = p[i].x + p[i].vx * dt
        p[i].y = p[i].y + p[i].vy * dt
        if p[i].y < 0.0:
            p[i].y = 0.0 - p[i].y
            p[i].vy = 0.0 - p[i].vy * 0.9

def main():
    var n = 1000000
    var p = List[Parcacik]()
    for i in range(n):
        p.append(Parcacik(0.0, Float64(i % 100), Float64(i % 7) * 0.5, 0.0))
    var once = perf_counter_ns()
    for _ in range(100):
        adim(p, 0.01)
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", p[12345].x, p[12345].y, p[n - 1].vy)
