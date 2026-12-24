# Mojo (max.algorithm.parallelize): dizi çekirdek sayısı kadar parçaya bölünür.
from std.time import perf_counter_ns
from std.sys import num_logical_cores
from max.algorithm import parallelize

def main():
    var n = 16000000
    var x = List[Float64](length=n, fill=0.0)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):
        x[i] = Float64(i % 1000) * 0.001
        y[i] = Float64(i % 7) * 0.5
    var px = x.unsafe_ptr()
    var py = y.unsafe_ptr()
    var w = num_logical_cores()
    var once = perf_counter_ns()

    def parca(p: Int) {var px, py, n, w}:
        var bas = n * p // w
        var son = n * (p + 1) // w
        for i in range(bas, son):
            py[unsafe_offset=i] = px[unsafe_offset=i] * 1.5 + py[unsafe_offset=i] * 0.5 + 0.25

    for _ in range(20):
        parallelize(parca, w)
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var t = 0.0
    for i in range(n):
        t += y[i]
    print("ms", sure)
    print("sagla", t, y[0], y[n - 1])
