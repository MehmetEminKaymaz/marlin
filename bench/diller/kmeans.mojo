from std.time import perf_counter_ns

def main():
    var n = 1000000
    var d = 4
    var k = 8
    var x = List[Float64](length=n * d, fill=0.0)
    var s = 7
    for i in range(n * d):
        s = (s * 1103515245 + 12345) % 2147483648
        x[i] = Float64(s) / 2147483648.0
    var c = List[Float64](length=k * d, fill=0.0)
    var toplam = List[Float64](length=k * d, fill=0.0)
    var say = List[Float64](length=k, fill=0.0)
    for j in range(k):
        for t in range(d):
            c[j * d + t] = x[(j * 1000) * d + t]
    var a = List[Int](length=n, fill=0)
    var once = perf_counter_ns()
    for _ in range(20):
        for i in range(n):
            var enIyi = 1.0e300
            var secilen = 0
            for j in range(k):
                var u = 0.0
                for t in range(d):
                    var f = x[i * d + t] - c[j * d + t]
                    u = u + f * f
                if u < enIyi:
                    enIyi = u
                    secilen = j
            a[i] = secilen
        for j in range(k):
            say[j] = 0.0
            for t in range(d):
                toplam[j * d + t] = 0.0
        for i in range(n):
            var j = a[i]
            say[j] = say[j] + 1.0
            for t in range(d):
                toplam[j * d + t] = toplam[j * d + t] + x[i * d + t]
        for j in range(k):
            if say[j] > 0.0:
                for t in range(d):
                    c[j * d + t] = toplam[j * d + t] / say[j]
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var h = 0.0
    for j in range(k):
        for t in range(d):
            h = h + c[j * d + t] * Float64(j + 1)
    print("ms", sure)
    print("sagla", h, c[0], c[k * d - 1])
