from std.time import perf_counter_ns

def elek(n: Int) -> Int:
    var asal = List[Int32]()
    for _ in range(n + 1):
        asal.append(1)
    asal[0] = 0
    asal[1] = 0
    var i = 2
    while i * i <= n:
        if asal[i] == 1:
            var j = i * i
            while j <= n:
                asal[j] = 0
                j += i
        i += 1
    var say = 0
    for k in range(n + 1):
        say += Int(asal[k])
    return say

def main():
    var once = perf_counter_ns()
    var s = 0
    for _ in range(3):
        s += elek(20000000)
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", s)
