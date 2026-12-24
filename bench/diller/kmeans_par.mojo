# Mojo (max.algorithm.parallelize): C++ sürümüyle aynı düzen. Her iplik kendi
# parçasındaki noktaları atar, sonra kendi ara toplamlarını tutar; ara
# toplamlar iplik sırasıyla birleştirilir.
from std.time import perf_counter_ns
from std.sys import num_logical_cores
from max.algorithm import parallelize

def main():
    var n = 2000000
    var d = 4
    var k = 8
    var x = List[Float64](length=n * d, fill=0.0)
    var s = 7
    for i in range(n * d):
        s = (s * 1103515245 + 12345) % 2147483648
        x[i] = Float64(s) / 2147483648.0
    var c = List[Float64](length=k * d, fill=0.0)
    for j in range(k):
        for t in range(d):
            c[j * d + t] = x[(j * 1000) * d + t]
    var w = num_logical_cores()
    var toplam = List[Float64](length=w * k * d, fill=0.0)
    var say = List[Float64](length=w * k, fill=0.0)
    var a = List[Int](length=n, fill=0)
    var px = x.unsafe_ptr()
    var pc = c.unsafe_ptr()
    var pa = a.unsafe_ptr()
    var pt = toplam.unsafe_ptr()
    var ps = say.unsafe_ptr()
    var once = perf_counter_ns()

    def parca(p: Int) {var px, pc, pa, pt, ps, n, d, k, w}:
        var bas = n * p // w
        var son = n * (p + 1) // w
        for e in range(k * d):
            pt[unsafe_offset=p * k * d + e] = 0.0
        for j in range(k):
            ps[unsafe_offset=p * k + j] = 0.0
        for i in range(bas, son):              # 1. atama
            var enIyi = 1.0e300
            var secilen = 0
            for j in range(k):
                var u = 0.0
                for t in range(d):
                    var f = px[unsafe_offset=i * d + t] - pc[unsafe_offset=j * d + t]
                    u = u + f * f
                if u < enIyi:
                    enIyi = u
                    secilen = j
            pa[unsafe_offset=i] = secilen
        for i in range(bas, son):              # 2. ara toplamlar
            var j = pa[unsafe_offset=i]
            ps[unsafe_offset=p * k + j] = ps[unsafe_offset=p * k + j] + 1.0
            for t in range(d):
                pt[unsafe_offset=(p * k + j) * d + t] = pt[unsafe_offset=(p * k + j) * d + t] + px[unsafe_offset=i * d + t]

    for _ in range(20):
        parallelize(parca, w)
        for j in range(k):
            var sy = 0.0
            for p in range(w):
                sy += say[p * k + j]
            if sy > 0.0:
                for t in range(d):
                    var tp = 0.0
                    for p in range(w):
                        tp += toplam[(p * k + j) * d + t]
                    c[j * d + t] = tp / sy
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var h = 0.0
    for j in range(k):
        for t in range(d):
            h = h + c[j * d + t] * Float64(j + 1)
    print("ms", sure)
    print("sagla", h, c[0], c[k * d - 1])
