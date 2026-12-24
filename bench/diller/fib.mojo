from std.time import perf_counter_ns

def fib(n: Int) -> Int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def main():
    var once = perf_counter_ns()
    var r = fib(40)
    print("ms", Float64(perf_counter_ns() - once) / 1e6)
    print("sagla", r)
