#ifndef MARLIN_REPRODUCIBLESUM_H
#define MARLIN_REPRODUCIBLESUM_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// CPU'da sum(): paralel, vektörlü ve her zaman aynı sonuçlu toplam
//
// Ondalıklı sayılarda toplama birleşmeli değildir: (a + b) + c ile
// a + (b + c) son basamaklarda farklı çıkabilir. Bu yüzden toplamı
// çekirdeklere ya da vektör kanallarına bölmek, işin nasıl bölündüğüne göre
// değişen sonuç verir (OpenMP'nin `reduction`'ı gibi). Marlin'de sum()'ın
// toplama sırası dilin parçasıdır ve iş parçacığı sayısından, işlemciden,
// SIMD genişliğinden bağımsızdır:
//
//   * Elemanlar (satır satır sırayla, tek boyutlu düşünülerek) 4096'lık
//     bloklara bölünür; son blok kısa olabilir.
//   * Bir blokta 8 kısmi toplam vardır: k numaralı kısmi toplam, blok
//     içindeki konumu 8'e bölündüğünde k kalanını veren elemanları sırayla
//     toplar (yalnızca tam 8'li gruplar). Sekiz kısmi toplam sabit bir ağaçla
//     birleşir: ((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7)). Bloğun
//     8'li gruba sığmayan son elemanları buna sırayla eklenir.
//   * Blok toplamları blok sırasıyla, soldan sağa toplanır.
//
// Bloklar birbirinden bağımsızdır ve scf.parallel ile hesaplanır (sonraki
// adım: async-parallel-for). Sekiz kısmi toplam tek bir vector<8xT>'dir:
// k numaralı kanal k numaralı kısmi toplamdır. Vektör genişliği işlemciye
// göre değişse de (SSE2'de 2, AVX2'de 4, AVX-512'de 8 float64) kanalların
// anlamı değişmez; LLVM 8 kanallı vektörü yazmaçlara böler. Gövde vektör
// işlemleriyle hesaplanamıyorsa (ör. tamsayı bölmesinin sıfır denetimi)
// sekiz skaler kısmi toplam kullanılır; sıra aynıdır.
// Tamsayılarda sıra sonucu zaten değiştirmez; aynı yol kullanılır.
//
// Soldan sağa toplamaya göre yuvarlama hatası azalır: n elemanda soldan sağa
// toplamanın hata sınırı n ile, burada yaklaşık 4096 / 8 + n / 4096 ile
// büyür.
//
// Tek bloklu (4096 elemandan küçük) matrislerde görev ve ara dizi kullanılmaz.
// Kullanıcının `parallel for` gövdesindeki toplamlarda bloklar sıralı
// hesaplanır; sıra (ve sonuç) aynıdır. `marlin.gpu` işaretli fonksiyonlara
// dokunulmaz (GPU'daki toplam için bkz. MLIRMatrixManager::sumOnDevice).
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createReproducibleSumPass();

} // namespace marlin

#endif // MARLIN_REPRODUCIBLESUM_H
