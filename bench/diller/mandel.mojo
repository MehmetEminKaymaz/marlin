from std.time import perf_counter_ns

def mandel(n: Int, tur: Int) -> Int:
    var ic = 0
    for py in range(n):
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
    return ic

def main():
    var once = perf_counter_ns()
    var r = mandel(1000, 200)
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", r)
