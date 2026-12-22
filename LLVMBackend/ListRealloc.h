#ifndef MARLIN_LISTREALLOC_H
#define MARLIN_LISTREALLOC_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// Liste büyütmeyi C'nin realloc'u ile yapma
//
// `push` liste dolunca belleği memref.realloc ile iki katına çıkarır (bkz.
// MLIRListManager::push). MLIR'in standart açılımı (expand-realloc) bunu her
// zaman "yeni yer ayır (malloc), elemanları kopyala, eskiyi bırak (free)"
// yapar. C'nin realloc'u ise bloğu çoğu zaman yerinde büyütür; büyük
// blokları (glibc'de 128 KB üstü, mmap ile ayrılanlar) kopyalamadan, sayfa
// tablosunu değiştirerek (mremap) taşır. Ölçüm: 3 x 20M push, ikiye
// katlayarak büyüyen int listesi: malloc+kopya+free ~100 ms, realloc ~46 ms.
//
// Bu pass, uygun memref.realloc işlemlerini doğrudan şuna açar:
//
//   %d = memref tanımlayıcısı (%eski)          (ayrılan adres, hizalı adres, ...)
//   %p = realloc(%d.ayrilan, %yeni_uzunluk * eleman_boyu)
//   %yeni = { %p, %p, 0, [%yeni_uzunluk], [1] }
//
// Neden doğru: listenin verisi her zaman memref.alloc (malloc) ile ayrılır
// ve memref.dealloc (free) ile bırakılır; realloc'a geçilen adres malloc'un
// döndürdüğü adrestir. Eleman tipi tamsayı/ondalık/index olduğunda ve
// hizalama istenmediğinde MLIR adresi elle hizalamaz (ayrılan adres = hizalı
// adres), realloc'un döndürdüğü adres de malloc'unki kadar hizalıdır. Eski
// elemanları realloc korur; yeni kısım tanımsızdır (expand-realloc'ta da
// öyledir, push hemen ardından yazar).
//
// Uygulanmadığı işlemler (expand-realloc'a kalır): çok boyutlu ya da özdeş
// olmayan yerleşimli memref'ler, hizalama isteyenler, eleman tipi skaler
// olmayanlar (MLIR onların adresini elle hizalar) ve `marlin.gpu` işaretli
// fonksiyonlardakiler.
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createListReallocPass();

} // namespace marlin

#endif // MARLIN_LISTREALLOC_H
