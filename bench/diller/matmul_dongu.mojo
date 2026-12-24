from std.time import perf_counter_ns

def main():
    var n = 1024
    var a = List[Float64](length=n * n, fill=0.0)
    var b = List[Float64](length=n * n, fill=0.0)
    var c = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float64((i * 7 + j * 3) % 11) * 0.5 - 2.0
            b[i * n + j] = Float64((i * 5 + j * 2) % 13) * 0.25 - 1.0
    var once = perf_counter_ns()
    for i in range(n):
        for k in range(n):
            var aik = a[i * n + k]
            for j in range(n):
                c[i * n + j] = c[i * n + j] + aik * b[k * n + j]
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var t = 0.0
    for i in range(n):
        for j in range(n):
            t = t + c[i * n + j] * Float64((i + j) % 3)
    print("ms", sure)
    print("sagla", t, c[0], c[n * n - 1])
