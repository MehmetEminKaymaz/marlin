# Mojo (max.algorithm.parallelize): her satır ayrı bir iş; Mojo'nun çalışma
# zamanı işleri iplik havuzuna dağıtır. Satır sayaçları sonra toplanır.
from std.time import perf_counter_ns
from max.algorithm import parallelize

def main():
    var n = 2000
    var tur = 200
    var satir = List[Int](length=n, fill=0)
    var p = satir.unsafe_ptr()
    var once = perf_counter_ns()

    def isle(py: Int) {var p, n, tur}:
        var ic = 0
        for px in range(n):
            var cx = Float64(px) * 3.0 / Float64(n) - 2.0
            var cy = Float64(py) * 2.0 / Float64(n) - 1.0
            var x = 0.0
            var y = 0.0
            var k = 0
            while k < tur and x * x + y * y <= 4.0:
                var xt = x * x - y * y + cx
                y = 2.0 * x * y + cy
                x = xt
                k += 1
            if k == tur:
                ic += 1
        p[unsafe_offset=py] = ic

    parallelize(isle, n)
    var ic = 0
    for i in range(n):
        ic += satir[i]
    var sure = Float64(perf_counter_ns() - once) / 1e6
    print("ms", sure)
    print("sagla", ic)
