# Mojo GPU (max.gpu): CUDA C sürümüyle aynı üç çekirdek. Atama; toplamlar önce
# blok içinde paylaşımlı bellekte (atomik), sonra blok başına bir kez genel
# bellekte toplanır; bölme. Süre: kopyalama dahil bütün kmeans çağrısı.
# Atomik toplamalar CUDA'daki atomicAdd gibi sıralamasız (relaxed) istenir:
# Mojo'nun varsayılanı (seq_cst, sistem kapsamı) her toplamaya bir fence
# ekler ve bu çekirdeği dört kat yavaşlatır.
from std.time import perf_counter_ns
from std.memory import stack_allocation
from std.atomic import Atomic, Ordering
from max.gpu import thread_idx, block_idx, block_dim, grid_dim, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace

comptime D = 4
comptime K = 8
comptime B = 256

def ata(x: Pointer[Float64, MutAnyOrigin], c: Pointer[Float64, MutAnyOrigin],
        a: Pointer[Int32, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n):
        return
    var enIyi = 1.0e300
    var secilen = 0
    for j in range(K):
        var u = 0.0
        for t in range(D):
            var f = x[unsafe_offset=i * D + t] - c[unsafe_offset=j * D + t]
            u = u + f * f
        if u < enIyi:
            enIyi = u
            secilen = j
    a[unsafe_offset=i] = Int32(secilen)

def topla(x: Pointer[Float64, MutAnyOrigin], a: Pointer[Int32, MutAnyOrigin],
          toplam: Pointer[Float64, MutAnyOrigin], say: Pointer[Float64, MutAnyOrigin], n: Int32):
    var st = stack_allocation[K * D, Float64, address_space=AddressSpace.shared]()
    var ss = stack_allocation[K, Float64, address_space=AddressSpace.shared]()
    var tx = Int(thread_idx.x)
    if tx < K * D:
        st[unsafe_offset=tx] = 0.0
    if tx < K:
        ss[unsafe_offset=tx] = 0.0
    barrier()
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var adim = Int(grid_dim.x * block_dim.x)
    while i < Int(n):
        var j = Int(a[unsafe_offset=i])
        _ = Atomic.fetch_add[ordering=Ordering.relaxed](ss.unsafe_offset(j), 1.0)
        for t in range(D):
            _ = Atomic.fetch_add[ordering=Ordering.relaxed](st.unsafe_offset(j * D + t), x[unsafe_offset=i * D + t])
        i += adim
    barrier()
    if tx < K * D:
        _ = Atomic.fetch_add[ordering=Ordering.relaxed](toplam.unsafe_offset(tx), st[unsafe_offset=tx])
    if tx < K:
        _ = Atomic.fetch_add[ordering=Ordering.relaxed](say.unsafe_offset(tx), ss[unsafe_offset=tx])

def bol(c: Pointer[Float64, MutAnyOrigin], toplam: Pointer[Float64, MutAnyOrigin],
        say: Pointer[Float64, MutAnyOrigin]):
    var e = Int(thread_idx.x)
    if e < K * D and say[unsafe_offset=e // D] > 0.0:
        c[unsafe_offset=e] = toplam[unsafe_offset=e] / say[unsafe_offset=e // D]

def kmeans(ctx: DeviceContext, mut hx: List[Float64], mut hc0: List[Float64],
           mut hc: List[Float64], n: Int, turlar: Int) raises:
    var x = ctx.enqueue_create_buffer[DType.float64](n * D)
    var c = ctx.enqueue_create_buffer[DType.float64](K * D)
    var toplam = ctx.enqueue_create_buffer[DType.float64](K * D)
    var say = ctx.enqueue_create_buffer[DType.float64](K)
    var a = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(x, hx.unsafe_ptr())
    ctx.enqueue_copy(c, hc0.unsafe_ptr())
    for _ in range(turlar):
        ctx.enqueue_function[ata](x.unsafe_ptr(), c.unsafe_ptr(), a.unsafe_ptr(), Int32(n),
                                  grid_dim=(n + B - 1) // B, block_dim=B)
        ctx.enqueue_memset(toplam, 0.0)
        ctx.enqueue_memset(say, 0.0)
        ctx.enqueue_function[topla](x.unsafe_ptr(), a.unsafe_ptr(), toplam.unsafe_ptr(), say.unsafe_ptr(),
                                    Int32(n), grid_dim=512, block_dim=B)
        ctx.enqueue_function[bol](c.unsafe_ptr(), toplam.unsafe_ptr(), say.unsafe_ptr(),
                                  grid_dim=1, block_dim=32)
    ctx.enqueue_copy(hc.unsafe_ptr(), c)
    ctx.synchronize()

def main() raises:
    var n = 2000000
    var x = List[Float64](length=n * D, fill=0.0)
    var s = 7
    for i in range(n * D):
        s = (s * 1103515245 + 12345) % 2147483648
        x[i] = Float64(s) / 2147483648.0
    var c0 = List[Float64](length=K * D, fill=0.0)
    var c = List[Float64](length=K * D, fill=0.0)
    for j in range(K):
        for t in range(D):
            c0[j * D + t] = x[(j * 1000) * D + t]
    var ctx = DeviceContext()
    kmeans(ctx, x, c0, c, n, 1)                   # ısınma
    var once = perf_counter_ns()
    kmeans(ctx, x, c0, c, n, 20)
    var sure = Float64(perf_counter_ns() - once) / 1e6
    var h = 0.0
    for j in range(K):
        for t in range(D):
            h = h + c[j * D + t] * Float64(j + 1)
    print("ms", sure)
    print("sagla", h, c[0], c[K * D - 1])
