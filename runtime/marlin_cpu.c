// İşlemcinin hangi komut kümelerini desteklediği (bkz. LLVMBackend/CpuDispatch.h).
//
// Derleyici, döngülü fonksiyonların ikinci bir kopyasını x86-64-v3 için
// (AVX2, FMA, BMI1/2 ...) üretir; program açılırken bu fonksiyon bir kez
// çağrılır ve hangi kopyanın çalışacağı seçilir. Denetim derleyiciye bağlı
// olmasın diye (gcc, clang, MSVC; __builtin_cpu_supports her sürümde aynı
// adları tanımaz) doğrudan cpuid ile yapılır.
//
// x86-64-v3 = v2 (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF)
//           + AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE ve işletim
//             sisteminin AVX yazmaçlarını (YMM) kaydedip geri yüklemesi
//             (OSXSAVE + XCR0'da XMM ve YMM bitleri).
//
// MARLIN_CPU=generic ortam değişkeni işlemci ne olursa olsun generic kopyayı
// seçtirir (iki kopyanın aynı sonucu verdiğini sınamak ya da karşılaştırmalı
// ölçmek için).

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int forced_generic(void) {
    const char* value = getenv("MARLIN_CPU");
    return value && strcmp(value, "generic") == 0;
}

#if defined(__x86_64__) || defined(_M_X64)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static void cpuid(uint32_t leaf, uint32_t subleaf, uint32_t r[4]) {
    int out[4];
    __cpuidex(out, (int)leaf, (int)subleaf);
    for (int i = 0; i < 4; ++i) r[i] = (uint32_t)out[i];
}
static uint64_t xgetbv0(void) { return _xgetbv(0); }
#else
static void cpuid(uint32_t leaf, uint32_t subleaf, uint32_t r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(subleaf));
}
static uint64_t xgetbv0(void) {
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif

static int has(uint32_t value, int bit) { return (value >> bit) & 1; }

int32_t marlin_cpu_x86_64_v3(void) {
    if (forced_generic()) return 0;
    uint32_t r[4];
    cpuid(0, 0, r);
    const uint32_t maxLeaf = r[0];
    if (maxLeaf < 7) return 0;

    cpuid(1, 0, r);
    const uint32_t ecx1 = r[2];
    if (!(has(ecx1, 0) && has(ecx1, 9) && has(ecx1, 12) && has(ecx1, 13) && has(ecx1, 19) &&
          has(ecx1, 20) && has(ecx1, 22) && has(ecx1, 23) && has(ecx1, 27) && has(ecx1, 28) &&
          has(ecx1, 29)))
        return 0; // SSE3 SSSE3 FMA CX16 SSE4.1 SSE4.2 MOVBE POPCNT OSXSAVE AVX F16C
    if ((xgetbv0() & 0x6) != 0x6) return 0; // işletim sistemi XMM ve YMM'yi saklıyor mu

    cpuid(7, 0, r);
    const uint32_t ebx7 = r[1];
    if (!(has(ebx7, 3) && has(ebx7, 5) && has(ebx7, 8))) return 0; // BMI1 AVX2 BMI2

    cpuid(0x80000000u, 0, r);
    if (r[0] < 0x80000001u) return 0;
    cpuid(0x80000001u, 0, r);
    const uint32_t ecxExt = r[2];
    return has(ecxExt, 0) && has(ecxExt, 5); // LAHF/SAHF, LZCNT
}

#else

int32_t marlin_cpu_x86_64_v3(void) {
    (void)forced_generic;
    return 0;
}

#endif
