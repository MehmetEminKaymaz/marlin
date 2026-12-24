#ifndef MARLIN_VECTORTOLLVM_H
#define MARLIN_VECTORTOLLVM_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// vector → llvm dönüşümü, blok birleştirmeden
//
// MLIR'in convert-vector-to-llvm pass'inin aynısıdır (LLVM 19, varsayılan
// seçenekler: aynı desenler, aynı dönüşüm hedefi); tek farkı ilk adımdaki
// desen yeniden yazıcısının "özdeş blokları birleştir" sadeleştirmesini
// yapmamasıdır.
//
// Neden: bu pass scf → cf dönüşümünden sonra çalışır. Upstream sürüm, modülde
// hiç vektör işlemi olmasa bile bütün fonksiyonlarda özdeş görünen blokları
// birleştirir. `if c { lo = i } else { hi = j }` gibi bir dalın iki kolu
// ("bir yuvadan oku, başka bir yuvaya yaz") tek bloğa iner; yuvalar blok
// argümanı, LLVM'de de seçilmiş işaretçi (phi) olur. LLVM yerel değişkenleri
// yazmaca alırken (SROA) seçilmiş işaretçiden yazılan yuvayı alamaz; bu
// değişkenlere her erişim belleğe gider (sirala ölçümünde sıcak döngünün
// yanındaki `lo`/`hi`).
//
// Bloklar birleştirilmeyince LLVM aynı kararı kendisi verebilir: SimplifyCFG
// ortak kodu ancak yuvalar yazmaca alındıktan sonra birleştirir.
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createVectorToLLVMPass();

} // namespace marlin

#endif // MARLIN_VECTORTOLLVM_H
