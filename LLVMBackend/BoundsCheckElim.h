#ifndef MARLIN_BOUNDSCHECKELIM_H
#define MARLIN_BOUNDSCHECKELIM_H

#include <memory>

namespace mlir {
class Pass;
}

namespace marlin {

// ---------------------------------------------------------------------------
// Döngü sınırından belli olan indeks denetimlerini kaldırma
//
// Matris erişimi her boyutta `indeks >= uzunluk` denetimi üretir (işaretsiz
// karşılaştırma, bkz. MLIRMatrixManager::checkIndex). Döngünün sınırı
// matrisin boyutuysa bu denetim hiçbir zaman doğru olamaz:
//
//   int n = rows(x);
//   for i in 0 .. n { ... x[i, t] ... }      // i < n = rows(x): denetim gereksiz
//
// Bu pass `arith.cmpi uge, %indeks, %uzunluk` işlemlerinden şu koşulları
// sağlayanları sabit `false` ile değiştirir; ardından denetimin `scf.if`'i
// ve `ori` zinciri sadeleşir:
//
//   1. %indeks, bir scf.for / scf.parallel döngü değişkeninden yalnızca değer
//      koruyan dönüşümlerle türer (işaret genişletme; döngü değişkeni o
//      genişliğe sığdığı için kayıpsız olan daraltma).
//   2. Döngünün alt sınırı sabit ve >= 0, adımı sabit ve > 0.
//   3. Döngünün üst sınırı %uzunluk'tan yalnızca işaret genişletme ve
//      daraltma (trunci, extsi, index_cast) zinciriyle türer. %uzunluk >= 0
//      ise böyle bir zincirin sonucu ya negatiftir (döngü hiç dönmez) ya da
//      %uzunluk'tan büyük değildir; %uzunluk negatifse işaretsiz
//      karşılaştırmada her indeksten büyüktür. İki durumda da
//      indeks < uzunluk.
//
// Değerler eşitlenirken:
//   * Tek bir kez yazılan, adresi başka yere verilmeyen sıfır boyutlu bir
//     yerel değişkenden (memref.alloca) okunan değer, yazılan değerin
//     kendisidir: yazma okumayı baskılıyorsa (dominate) arada başka yazma
//     olamaz. (Marlin'in yerel değişkenleri MLIR'de alloca'dadır; LLVM'in
//     mem2reg'i onları çok sonra yazmaçlara taşır.)
//   * memref.dim, aynı matrisin aynı boyutunu soruyorsa eşittir; matris
//     memref.alloc ile ayrılmışsa boyutu ayırırken verilen değerdir
//     (zeros(n) ile ayrılan a için dim(a, 0) = n).
//
// Kalanlar olduğu gibi denetlenir: döngü sınırı başka bir matrisin boyutu
// olan erişimler (t < cols(x) iken c[j, t]), indeksi hesaplanan ya da
// veriden gelen erişimler (a[i + 1], say[a[i]]), sınırı hesapla bulunan
// döngüler. Hata mesajları ve sırası değişmez: kaldırılan denetim hiçbir
// girdide tetiklenemeyen denetimdir.
//
// Asıl kazanç paralel döngülerdedir: sıralı döngülerdeki bu denetimlerin
// çoğunu LLVM de kaldırır, ama paralel döngünün gövdesi ayrı bir fonksiyona
// taşındığında döngü sınırını göremez (kmeans_par'da atama adımı ~%30 hızlı).
//
// Döngü sürümleme denendi ve bırakıldı: c[j, t] için "d <= cols(c) ise
// denetimsiz kopya" yapıldığında LLVM denetimsiz iç döngüyü 8'li açıyor;
// d = 4 olan k-means'te atama adımı %20 yavaşladı. Denetim varken LLVM onu
// döngünün çıkış koşuluna çevirip döngüyü açmıyor.
// ---------------------------------------------------------------------------
std::unique_ptr<mlir::Pass> createBoundsCheckElimPass();

} // namespace marlin

#endif // MARLIN_BOUNDSCHECKELIM_H
