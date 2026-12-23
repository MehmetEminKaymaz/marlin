# Mojo GPU, ayarlı: MAX çekirdek kütüphanesinin matmul'u (linalg), kopyalama dahil.
# Bu GPU'da (sm_89) yalnızca TF32 tensör çekirdekli yol var (use_tf32=False yalnızca
# SM100'de). Girdiler 0,25'in katları olduğundan TF32'de tam gösterilir; sonuç aynı.
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from linalg.matmul import matmul

def calistir(ctx: DeviceContext, mut ha: List[Float32], mut hb: List[Float32], mut hc: List[Float32], n: Int) raises:
    var a = ctx.enqueue_create_buffer[DType.float32](n * n)
    var b = ctx.enqueue_create_buffer[DType.float32](n * n)
    var c = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_copy(a, ha.unsafe_ptr())
    ctx.enqueue_copy(b, hb.unsafe_ptr())
    var ta = TileTensor(a, row_major(n, n))
    var tb = TileTensor(b, row_major(n, n))
    var tc = TileTensor(c, row_major(n, n))
    matmul(tc, ta, tb, ctx)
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
    calistir(ctx, a, b, c, n)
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
