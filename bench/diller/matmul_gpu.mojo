# Mojo GPU (max.gpu): CUDA C sürümüyle aynı ders kitabı döşemeli çekirdek
# (32x32 paylaşımlı bellek döşemesi), kopyalama dahil.
from std.time import perf_counter_ns
from std.memory import stack_allocation
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace

comptime T = 32

def carp(a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin],
         c: Pointer[Float32, MutAnyOrigin], n32: Int32):
    var n = Int(n32)
    var as_ = stack_allocation[T * T, Float32, address_space=AddressSpace.shared]()
    var bs = stack_allocation[T * T, Float32, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var r = Int(block_idx.y) * T + ty
    var s = Int(block_idx.x) * T + tx
    var acc: Float32 = 0.0
    var k0 = 0
    while k0 < n:
        as_[unsafe_offset=ty * T + tx] = a[unsafe_offset=r * n + k0 + tx] if (r < n and k0 + tx < n) else 0.0
        bs[unsafe_offset=ty * T + tx] = b[unsafe_offset=(k0 + ty) * n + s] if (s < n and k0 + ty < n) else 0.0
        barrier()
        for k in range(T):
            acc += as_[unsafe_offset=ty * T + k] * bs[unsafe_offset=k * T + tx]
        barrier()
        k0 += T
    if r < n and s < n:
        c[unsafe_offset=r * n + s] = acc

def calistir(ctx: DeviceContext, mut ha: List[Float32], mut hb: List[Float32], mut hc: List[Float32], n: Int) raises:
    var a = ctx.enqueue_create_buffer[DType.float32](n * n)
    var b = ctx.enqueue_create_buffer[DType.float32](n * n)
    var c = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(a, ha.unsafe_ptr())
    ctx.enqueue_copy(b, hb.unsafe_ptr())
    var g = (n + T - 1) // T
    ctx.enqueue_function[carp](a.unsafe_ptr(), b.unsafe_ptr(), c.unsafe_ptr(), Int32(n),
                               grid_dim=(g, g), block_dim=(T, T))
    ctx.enqueue_copy(hc.unsafe_ptr(), c)
    ctx.synchronize()

def main() raises:
    var n = 2048
    var a = List[Float32](length=n * n, fill=0.0)
    var b = List[Float32](length=n * n, fill=0.0)
    var c = List[Float32](length=n * n, fill=0.0)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = Float32((i * 7 + j * 3) % 11) * 0.5 - 2.0
            b[i * n + j] = Float32((i * 5 + j * 2) % 13) * 0.25 - 1.0
    var ctx = DeviceContext()
    calistir(ctx, a, b, c, n)                     # ısınma
    var once = perf_counter_ns()
    for _ in range(5):
        calistir(ctx, a, b, c, n)
    var sure = Float64(perf_counter_ns() - once) / 1e6 / 5.0
    var t = 0.0
    for i in range(n):
        for j in range(n):
            t = t + Float64(c[i * n + j]) * Float64((i + j) % 3)
    print("ms", sure)
    print("sagla", t, Float64(c[0]), Float64(c[n * n - 1]))
