from std.time import perf_counter_ns

def sirala(mut a: List[Int], lo_: Int, hi_: Int):
    var lo = lo_
    var hi = hi_
    while lo < hi:
        var pivot = a[(lo + hi) // 2]
        var i = lo
        var j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                var t = a[i]
                a[i] = a[j]
                a[j] = t
                i += 1
                j -= 1
        if j - lo < hi - i:
            sirala(a, lo, j)
            lo = i
        else:
            sirala(a, i, hi)
            hi = j

def main():
    var n = 2000000
    var a = List[Int]()
    var s = 12345
    for _ in range(n):
        s = (s * 1103515245 + 12345) % 2147483648
        a.append(s)
    var once = perf_counter_ns()
    sirala(a, 0, n - 1)
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", a[0], a[n // 2], a[n - 1])
