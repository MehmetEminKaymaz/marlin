# Mojo, ayarlı: kmeans_par.mojo ile aynı düzen; boyut ve küme sayısı derleme
# anında sabit (comptime). Atama kmeans.ayarli.mojo'daki gibi: devrik merkezler,
# 8 uzaklık tek SIMD vektöründe, en yakın merkez dalsız seçilir.
from std.time import perf_counter_ns
from std.math import iota
from std.sys import num_logical_cores
from max.algorithm import parallelize

comptime D = 4
comptime K = 8

def main():
    var n = 2000000
    var x = List[Float64](length=n * D, fill=0.0)
    var s = 7
    for i in range(n * D):
        s = (s * 1103515245 + 12345) % 2147483648
        x[i] = Float64(s) / 2147483648.0
    var c = List[Float64](length=K * D, fill=0.0)
    for j in range(K):
        for t in range(D):
            c[j * D + t] = x[(j * 1000) * D + t]
    var w = num_logical_cores()
    var toplam = List[Float64](length=w * K * D, fill=0.0)
    var say = List[Float64](length=w * K, fill=0.0)
    var a = List[Int](length=n, fill=0)
    var px = x.unsafe_ptr()
    var pc = c.unsafe_ptr()
    var pa = a.unsafe_ptr()
    var pt = toplam.unsafe_ptr()
    var ps = say.unsafe_ptr()
    var ct = List[Float64](length=D * K, fill=0.0)   # merkezler devrik: ct[t * K + j]
    var pct = ct.unsafe_ptr()
    var once = perf_counter_ns()

    def parca(p: Int) {var px, pct, pa, pt, ps, n, w}:
        var bas = n * p // w
        var son = n * (p + 1) // w
        for j in range(K):
            pt.unsafe_store((p * K + j) * D, SIMD[DType.float64, D](0.0))
            ps[unsafe_offset=p * K + j] = 0.0
        for i in range(bas, son):              # 1. atama
            var u = SIMD[DType.float64, K](0.0)
            comptime for t in range(D):
                var f = px[unsafe_offset=i * D + t] - pct.unsafe_load[width=K](t * K)
                u = f.fma(f, u)
            var enKucuk = u.reduce_min()
            pa[unsafe_offset=i] = Int(u.eq(enKucuk).select(iota[DType.int64, K](), SIMD[DType.int64, K](K)).reduce_min())
        for i in range(bas, son):              # 2. ara toplamlar
            var j = pa[unsafe_offset=i]
            ps[unsafe_offset=p * K + j] = ps[unsafe_offset=p * K + j] + 1.0
            var e = (p * K + j) * D
            pt.unsafe_store(e, pt.unsafe_load[width=D](e) + px.unsafe_load[width=D](i * D))

    for _ in range(20):
        for j in range(K):
            for t in range(D):
                ct[t * K + j] = c[j * D + t]
        parallelize(parca, w)
        for j in range(K):
            var sy = 0.0
            var tp = SIMD[DType.float64, D](0.0)
            for p in range(w):
                sy += say[p * K + j]
                tp += pt.unsafe_load[width=D]((p * K + j) * D)
            if sy > 0.0:
                pc.unsafe_store(j * D, tp / sy)
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var h = 0.0
    for j in range(K):
        for t in range(D):
            h = h + c[j * D + t] * Float64(j + 1)
    print("ms", sure)
    print("sagla", h, c[0], c[K * D - 1])
