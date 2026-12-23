#ifndef MARLIN_PARALLELACCUMULATE_H
#define MARLIN_PARALLELACCUMULATE_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// Paralel döngüde birikim — CPU
//
// Kod üretimi `parallel for` içindeki birikimleri (x = x + e, a[j] = a[j] + e,
// min, max; bkz. AST/SemaParallel.cpp) döngünün dışındaki belleğe yapılan
// atomik işlemler olarak üretir (memref.atomic_rmw). Bu her yerde doğrudur,
// ama CPU'da iki sorunu vardır:
//
//   * Hız: bütün çekirdekler aynı birkaç adrese (toplam, k küme merkezi)
//     yazınca önbellek satırı çekirdekler arasında gidip gelir; döngü sıralı
//     koddan da yavaş çalışır.
//   * Tekrarlanabilirlik: ondalıklı sayıların toplama sırası iş
//     parçacıklarının zamanlamasına bağlı olur; sonuç her çalıştırmada son
//     basamaklarda değişebilir.
//
// Bu pass birikimli her paralel döngüyü parçalara böler; her parça kendi
// özel kopyasında biriktirir, kopyalar döngüden sonra sabit sırayla birleşir:
//
//   scf.parallel (%i) = (%lb) to (%ub) step (%s) {
//     ... memref.atomic_rmw addf %e, %T[%j] ...
//   }
//
//   →  %n = yineleme sayısı, %S = hedeflerin toplam eleman sayısı
//      %parca = min(256, %n, max(1, %n / %S))     parça sayısı
//      %P = alloc(%parca * |T|')                   her parçaya T'nin bir kopyası
//                                                  (|T'|: |T| 64 baytın katına
//                                                  tamamlanmış, %P 64 bayt hizalı)
//      scf.parallel (%c) = (0) to (%parca) {
//        %P[c] = birim eleman (0, +sonsuz ...)
//        scf.for %k in c. parçanın yinelemeleri {
//          %i = %lb + %k * %s
//          ... %P[c, %j] = %P[c, %j] + %e ...      atomik değil: parça özel
//        }
//      }
//      her eleman için: T[j] = T[j] ⊕ P[0, j] ⊕ P[1, j] ⊕ ...   (parça sırasıyla)
//
// Parça sayısı ve sınırları yalnızca yineleme sayısına ve hedeflerin
// boyutuna bağlıdır, çekirdek sayısına bağlı değildir: aynı program her
// makinede aynı sonucu verir (sum gibi; bkz. ReproducibleSum.h). Parça sayısı
// kopyaların maliyetini sınırlar: her parçada en az |T| kadar yineleme vardır,
// kopyaları sıfırlamak ve birleştirmek döngünün kendisinden pahalı olmaz.
// Hedef döngüden büyükse (ör. yineleme sayısından çok kutulu histogram) tek
// parça kalır ve döngü sıralı çalışır.
//
// Kopyalar ayrı önbellek satırlarındadır: komşu parçalar aynı anda farklı
// iş parçacıklarında çalışabilir (bloklar dinamik dağıtılır, bkz.
// DynamicParallelFor.h); aynı satıra yazsalar satır çekirdekler arasında
// gidip gelirdi (false sharing).
//
// Birleştirme, hedef büyükse (16384 elemandan çok) elemanlar üzerinde paralel
// döngüdür (her eleman yine parça sırasıyla birleşir).
//
// Döngünün içindeki iç içe bir paralel döngüdeki birikimler özel kopyada da
// atomik kalır (iç döngü ayrıca dağıtılabilir).
//
// `marlin.gpu` işaretli fonksiyonlara dokunulmaz: onların döngüleri GPU'ya
// ayrılmıştır ve birikim orada atomik işlemdir (bkz. GpuOffload.h). Pass,
// linalg döngülere açıldıktan sonra ve async-parallel-for'dan önce çalışır.
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createParallelAccumulatePass();

} // namespace marlin

#endif // MARLIN_PARALLELACCUMULATE_H
