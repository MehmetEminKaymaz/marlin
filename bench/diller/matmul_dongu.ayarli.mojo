# Mojo, ayarlı: aynı i-k-j döngüsü, iç döngü vectorize ile açıkça SIMD.
from std.time import perf_counter_ns
from std.algorithm.functional import vectorize
from std.sys import simd_width_of

comptime W = simd_width_of[DType.float64]() * 2

def main():
    var n = 1024
    var a = List[Float64](length=n * n, fill=0.0)
    var b = List[Float64](length=n * n, fill=0.0)
    var c = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float64((i * 7 + j * 3) % 11) * 0.5 - 2.0
            b[i * n + j] = Float64((i * 5 + j * 2) % 13) * 0.25 - 1.0
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pc = c.unsafe_ptr()
    var once = perf_counter_ns()
    for i in range(n):
        for k in range(n):
            var aik = pa[unsafe_offset=i * n + k]
            def adim[w: Int](j: Int) {var pb, pc, aik, i, k, n}:
                var cv = pc.unsafe_load[width=w](i * n + j)
                pc.unsafe_store(i * n + j, cv + aik * pb.unsafe_load[width=w](k * n + j))
            vectorize[W](n, adim)
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var t = 0.0
    for i in range(n):
        for j in range(n):
            t = t + c[i * n + j] * Float64((i + j) % 3)
    print("ms", sure)
    print("sagla", t, c[0], c[n * n - 1])
