from std.time import perf_counter_ns

def main():
    var once = perf_counter_ns()
    var toplam = 0
    for i in range(3000000):
        var s = "k" + String(i) + "-" + String(i % 97)
        toplam += s.byte_length()
        if s == "k500000-62":
            toplam += 1000000
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", toplam)
