#ifndef MARLIN_DYNAMICPARALLELFOR_H
#define MARLIN_DYNAMICPARALLELFOR_H

#include <cstdint>
#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// Paralel döngülerin dinamik dağıtımı
//
// MLIR'in async-parallel-for pass'inin değiştirilmiş bir kopyası. Özgünü
// döngüyü çalışmadan önce eşit bloklara böler ve her bloğu ayrı bir görev
// (async.execute: coroutine + iş parçacığı havuzu kuyruğu) olarak açar. Blok
// sayısı iş parçacığı sayısına bağlıdır; 17-32 iş parçacığında iş parçacığı
// başına tek blok düşer. Turların maliyeti eşit değilse (Mandelbrot'un orta
// satırları ağır) en ağır bloğu alan iş parçacığı herkesi bekletir, işini
// bitiren iş parçacığına verilecek blok kalmaz. Blok sayısını artırmak da
// çözüm değil: her blok bir görev olduğu için blok başına ~6 µs eklenir,
// kısa paralel döngüler 2.5 kat yavaşlar.
//
// Bu pass ikisini ayırır:
//
//   * Blok sayısı iş parçacığı x 16 (en çok tur sayısı kadar).
//   * Görev sayısı iş parçacığı sayısı kadar. i. görev i. bloktan başlar,
//     sonraki bloğu ortak bir sayaçtan atomik toplamayla alır (OpenMP'nin
//     schedule(dynamic)'i gibi). Blok başına maliyet tek bir atomik işlemdir.
//
// Sonuçlar değişmez: ParallelAccumulate'in parça sınırları yalnızca tur
// sayısına bağlıdır; dağıtım yalnızca hangi bloğu hangi iş parçacığının
// yaptığını değiştirir. Paralel birikimler yine her çalıştırmada bit bit
// aynıdır.
//
// numWorkerThreads < 0 ise iş parçacığı sayısı çalışırken öğrenilir.
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createDynamicParallelForPass(int32_t numWorkerThreads,
                                                         int32_t minTaskSize);

} // namespace marlin

#endif // MARLIN_DYNAMICPARALLELFOR_H
