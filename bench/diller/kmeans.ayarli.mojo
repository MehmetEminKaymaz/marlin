# Mojo, ayarlı: boyut ve küme sayısı derleme anında sabit (comptime). Merkezler
# devrik tutulur; bir noktanın 8 merkeze uzaklığı tek SIMD[float64, 8] vektöründe
# hesaplanır ve en yakını dalsız seçilir (eşitlikte en küçük indis, düz sürümle aynı).
# Düz 'if u < enIyi' sürümü rastgele veride dal tahmini yüzünden 3 kat yavaştı.
from std.time import perf_counter_ns
from std.math import iota

comptime D = 4
comptime K = 8

def main():
    var n = 1000000
    var x = List[Float64](length=n * D, fill=0.0)
    var s = 7
    for i in range(n * D):
        s = (s * 1103515245 + 12345) % 2147483648
        x[i] = Float64(s) / 2147483648.0
    var c = List[Float64](length=K * D, fill=0.0)
    var toplam = List[Float64](length=K * D, fill=0.0)
    var say = List[Float64](length=K, fill=0.0)
    for j in range(K):
        for t in range(D):
            c[j * D + t] = x[(j * 1000) * D + t]
    var a = List[Int](length=n, fill=0)
    var px = x.unsafe_ptr()
    var pc = c.unsafe_ptr()
    var pt = toplam.unsafe_ptr()
    var ct = List[Float64](length=D * K, fill=0.0)   # merkezler devrik: ct[t * K + j]
    var pct = ct.unsafe_ptr()
    var pa = a.unsafe_ptr()
    var ps = say.unsafe_ptr()
    var once = perf_counter_ns()
    for _ in range(20):
        for j in range(K):
            for t in range(D):
                ct[t * K + j] = c[j * D + t]
        for i in range(n):
            var u = SIMD[DType.float64, K](0.0)
            comptime for t in range(D):
                var f = px[unsafe_offset=i * D + t] - pct.unsafe_load[width=K](t * K)
                u = f.fma(f, u)
            var enKucuk = u.reduce_min()
            var secilen = Int(u.eq(enKucuk).select(iota[DType.int64, K](), SIMD[DType.int64, K](K)).reduce_min())
            pa[unsafe_offset=i] = secilen
        for j in range(K):
            say[j] = 0.0
            pt.unsafe_store(j * D, SIMD[DType.float64, D](0.0))
        for i in range(n):
            var j = pa[unsafe_offset=i]
            ps[unsafe_offset=j] = ps[unsafe_offset=j] + 1.0
            pt.unsafe_store(j * D, pt.unsafe_load[width=D](j * D) + px.unsafe_load[width=D](i * D))
        for j in range(K):
            if say[j] > 0.0:
                pc.unsafe_store(j * D, pt.unsafe_load[width=D](j * D) / say[j])
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var h = 0.0
    for j in range(K):
        for t in range(D):
            h = h + c[j * D + t] * Float64(j + 1)
    print("ms", sure)
    print("sagla", h, c[0], c[K * D - 1])
