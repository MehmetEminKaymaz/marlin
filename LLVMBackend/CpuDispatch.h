#ifndef MARLIN_CPUDISPATCH_H
#define MARLIN_CPUDISPATCH_H

namespace llvm {
class Module;
}

namespace marlin {

// ---------------------------------------------------------------------------
// İşlemciye göre fonksiyon seçimi (x86-64)
//
// Varsayılan hedef (generic) her x86-64 işlemcide çalışır: yalnızca SSE2,
// 128 bitlik vektörler. Günümüz işlemcilerinin çoğu (~2015 sonrası) AVX2'yi
// (256 bit), FMA'yı ve BMI'ı da destekler (x86-64-v3); --cpu ile v3 seçilirse
// program eski işlemcilerde çalışmaz. Bu adım ikisini birleştirir: döngülü
// her fonksiyonun iki kopyası üretilir, program açılırken işlemciye bakılır
// ve uygun kopya çalışır.
//
//   F.generic        özgün gövde, hedef işlemci generic
//   F.x86_64_v3      aynı gövde, hedef işlemci x86-64-v3 (vektörleştirici
//                    256 bitlik vektörler kullanabilir)
//   F                dağıtıcı:  if (marlin.cpu.x86_64_v3) F.x86_64_v3(...)
//                               else F.generic(...)
//
// Kopyalar birbirini doğrudan çağırır (F.x86_64_v3 içindeki G çağrısı
// G.x86_64_v3'e gider): dağıtıcı sıcak döngülere girmez ve LLVM aynı
// sürümdeki fonksiyonları birbirinin içine alabilir. F'nin adı ve adresi
// değişmez (fonksiyon değerleri, dışa açık semboller dağıtıcıyı gösterir).
// Bayrak program açılırken bir kez yazılır (llvm.global_ctors →
// runtime/marlin_cpu.c, cpuid).
//
// Sonuçlar iki kopyada aynıdır: --fast-math olmadan LLVM ondalıklı
// işlemlerin sırasını değiştirmez (toplama döngüleri vektörleşmez, çarpma ile
// toplama FMA'da birleşmez), vektör genişliği yalnızca aynı işlemleri daha
// geniş yazmaçlarda yapar. --fast-math ile vektörleşen toplamaların sırası
// vektör genişliğine bağlıdır; sonuçlar işlemciye göre son basamaklarda
// değişebilir.
//
// Uygulanmadığı fonksiyonlar: döngüsüzler (hızlanacak bir şey yok, çağrı
// bedeli eklenmez), coroutine'ler (görevler ve paralel döngülerin parçaları:
// coroutine dönüşümü fonksiyonu böler; döngüleri içlerinden çağrılan sıradan
// fonksiyonlardadır), `main` (C giriş noktası), çalışma zamanının IR
// parçaları ve değişken argümanlı fonksiyonlar.
// ---------------------------------------------------------------------------

// Modüldeki uygun fonksiyonları iki sürüme ayırır. NativeCodegen::configure
// hedef işlemciyi fonksiyonlara yazdıktan sonra, optimizasyondan önce
// çağrılır. Uygun fonksiyon yoksa modüle dokunmaz.
void dispatchOnCpu(llvm::Module& module);

} // namespace marlin

#endif // MARLIN_CPUDISPATCH_H
