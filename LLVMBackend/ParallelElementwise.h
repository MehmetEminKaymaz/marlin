#ifndef MARLIN_PARALLELELEMENTWISE_H
#define MARLIN_PARALLELELEMENTWISE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// CPU'da eleman eleman matris işlemlerini çekirdeklere dağıtma
//
// `x * 0.5 + b`, `fill(...)`, kopya gibi işlemler linalg.generic /
// linalg.fill olarak üretilir. Sıradan indirmede (convert-linalg-to-loops)
// boyut sayısı kadar iç içe sıralı döngü olurlar ve tek çekirdekte çalışırlar.
// Bu pass, CPU fonksiyonlarındaki bu işlemleri şöyle açar:
//
//   %duz_i = memref.collapse_shape %girdi_i      (her matris tek boyutlu görünür)
//   if (%n >= 2^20)
//     scf.parallel (%p) = (0) to (%n) step (65536) {      görev: bir parça
//       scf.for %i = %p to min(%p + 65536, %n) {          sıralı, vektörleşir
//         çıktı[%i] = gövde(girdi_0[%i], girdi_1[%i], ...)
//       }
//     }
//   else
//     scf.for %i = 0 to %n { aynı gövde }               küçük iş: görev açılmaz
//
// Sonraki adım (async-parallel-for) parçaları `parallel for` ile aynı yoldan
// iş parçacıklarına dağıtır. Görev açmak onlarca mikrosaniye sürdüğü için
// 2^20 elemandan (1024x1024) küçük işler bölünmez (ölçüm için bkz.
// ParallelElementwise.cpp, kMinParallel). Paralel döngünün içinden
// çalışırken de sıralı çalışırlar (bkz. NestedParallel.h).
//
// Neden doğru: bütün indeks eşlemeleri özdeş ve bütün boyutlar "parallel"dir;
// her eleman yalnızca girdilerin aynı konumdaki elemanlarından hesaplanır.
// Parçalar ayrık olduğu için hangi sırayla, hangi çekirdekte hesaplandıkları
// sonucu değiştirmez (çıktı girdilerden biri olsa bile: bkz.
// MLIRMatrixManager::elementwiseInto). Matrisler satır satır bitişik
// olduğundan tek boyutlu görünüm aynı elemanları aynı sırayla gezer.
//
// Uygulanmadığı işlemler (sıradan indirmeye kalır): indirgemeler (sum),
// özdeş olmayan eşlemeler (transpose), bitişik olmayan bellek, eleman
// indeksine bakan gövdeler, kullanıcının `parallel for` gövdesindekiler ve
// `marlin.gpu` işaretli fonksiyonlar (onları GpuOffload GPU'ya çevirir).
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createParallelElementwisePass();

} // namespace marlin

#endif // MARLIN_PARALLELELEMENTWISE_H
