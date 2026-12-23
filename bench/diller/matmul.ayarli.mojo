# Mojo, ayarlı: MAX çekirdek kütüphanesinin matmul'u (linalg), Marlin'in yerleşik
# matmul'unun karşılığı. Kütüphane kendi iş parçacıklarını ve SIMD döşemesini kullanır.
from std.time import perf_counter_ns
from layout import TileTensor, row_major
from linalg.matmul import matmul

def main() raises:
    var n = 1024
    var a = List[Float64](length=n * n, fill=0.0)
    var b = List[Float64](length=n * n, fill=0.0)
    var c = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float64((i * 7 + j * 3) % 11) * 0.5 - 2.0
            b[i * n + j] = Float64((i * 5 + j * 2) % 13) * 0.25 - 1.0
    var ta = TileTensor(a, row_major(n, n))
    var tb = TileTensor(b, row_major(n, n))
    var tc = TileTensor(c, row_major(n, n))
    var once = perf_counter_ns()
    matmul(tc, ta, tb)
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var t = 0.0
    for i in range(n):
        for j in range(n):
            t = t + c[i * n + j] * Float64((i + j) % 3)
    print("ms", sure)
    print("sagla", t, c[0], c[n * n - 1])
