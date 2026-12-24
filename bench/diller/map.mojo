from std.time import perf_counter_ns

def main() raises:
    var m = Dict[Int, Int]()
    var once = perf_counter_ns()
    for i in range(10000000):
        var k = (i * 7919) % 100000
        if k in m:
            m[k] = m[k] + 1
        else:
            m[k] = 1
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", len(m), m[0], m[99999])
