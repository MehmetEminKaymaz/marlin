// Sema — sayaçsız okuma ve yerinde ekleme
//
// Stringler başvuru sayılır (bkz. MLIRBackend/MLIRGeneratorString.cpp). Sayacı
// değiştirmek atomik bir işlemdir; paralel döngüde bütün çekirdekler aynı
// stringin sayacını değiştirirse aynı önbellek satırı için yarışırlar (bench/cpu,
// paralel_string: C'den 40 kat yavaş). Burada sayacın gereksiz olduğu iki
// durum bulunur.
//
// 1. ELEMANDAN OKUMA
//
// Liste, map ya da dizi elemanından okunan string, deyim bitene kadar geçerli
// kalsın diye sayacı artırılarak okunur: deyimin geri kalanı elemanı
// listeden çıkarabilir (`f(l[0], pop(l))`), değer yine de yaşamalı. Ama
// deyimde ELEMAN BIRAKABİLEN hiçbir işlem yoksa eleman deyim boyunca listede
// durur, liste de onu tutar; okunan değer ödünç alınabilir (değişkenden
// okumada olduğu gibi). Eleman bırakabilen işlemler:
//
//   * kullanıcı fonksiyonu çağrısı (doğrudan, dolaylı, std fonksiyonları;
//     çağrılan fonksiyon global listeleri ya da argüman olarak verilen
//     listeyi değiştirebilir), görev başlatma (marl), await
//   * listeyi ya da map'i değiştiren yerleşikler: push, pop, free, remove
//   * scan, to_json, from_json (çalışma zamanına liste verir)
//
// Deyimin kendi ataması (`l[i] = l[j]`) sayılmaz: atama deyimin son işidir,
// yeni değer eskisi bırakılmadan önce sahiplenilir (sayacı artırılır).
//
// Birim deyimdir: bir bloğun her deyimi ayrı bir birimdir. if/while/for'un
// koşulu ve aralığı kendi deyiminin birimindedir, gövdedeki deyimler
// kendi birimlerinde (koşulun değeri gövde çalışmadan önce kullanılıp biter).
// Lambdanın gövdesi ayrı bir fonksiyondur, ayrı birimlerdir. Hiçbir deyime
// ait olmayan okumalar (global başlangıç değerleri) her zamanki gibi sayılır.
//
// Paralel döngünün yinelemeleri aynı anda çalışır; ama bir yinelemenin
// okuduğu elemana başka bir yineleme yazamaz (SemaParallel.cpp), okuma ödünç
// alınabilir.
//
// 2. YERİNDE EKLEME: s = s + a
//
// Döngüde string biriktirmek (`s = s + parca`) her seferinde yeni bir string
// ayırıp eskisini kopyalar: uzunluğun karesiyle büyüyen iş (string_biriktir:
// C'den 40 kat yavaş). s'nin başvurusu eklemeye devredilirse
// (marlin_str_append) ve stringi başka tutan yoksa (sayaç 1) eklenen baytlar
// s'nin belleğinin sonuna yazılır; bellek gerekirse iki katına büyür.
// Başkası da tutuyorsa (t = s; s = s + "x") her zamanki gibi kopyalanır;
// t değişmez.
//
// Koşullar: s yerel bir string değişkeni ya da parametresi (global değil);
// sağ taraf, en solunda s olan bir `+` zinciri; s sağ tarafın geri kalanında
// geçmiyor (`s = s + s` değil: ilk ekleme s'nin belleğini taşıyabilir).
// Yerel değişkene başka hiçbir fonksiyon erişemez; çağrılar engel değildir.
//
// 3. ATOMİK OLMAYAN SAYAÇ
//
// Sayaç atomiktir, çünkü iki iş parçacığı aynı stringin sayacını aynı anda
// değiştirebilir. Atomik işlem yalnızca kendisi pahalı değildir: LLVM
// atomik işlemleri silemez; sıradan bir artırıp azaltmayı ise (bir
// fonksiyona string verip geri almak gibi) tümüyle kaldırır (bench:
// string parametreli çağrı döngüsü 17 kat). Derlenmiş Marlin kodu başka bir
// iş parçacığında yalnızca iki yolla çalışır:
//
//   * paralel döngü: yinelemeler havuzdaki iş parçacıklarında çalışır. Bu
//     sırada döngüyü başlatan kod döngünün bitmesini bekler; döngüye giriş
//     ve çıkış iş parçacıklarını eşzamanlar. Yani döngünün gövdesi ve oradan
//     çağrılan fonksiyonlar dışında hiçbir kod başka bir iş parçacığıyla aynı
//     anda çalışmaz.
//   * görev (marl): görev, başlatan kodla AYNI ANDA çalışır ve argümanlarını
//     (kopyalanan listelerin stringleri dahil), global stringleri ve sonucunu
//     onunla paylaşır.
//
// Program hiç görev başlatmıyorsa, paralel döngülerden (doğrudan ya da çağrı
// zinciriyle) ulaşılmayan fonksiyonlar ve bütün lambdalar (paralel döngüden
// dolaylı çağrı yapılamaz) sayacı atomik olmayan işlemlerle değiştirir
// (FunctionDecl::atomicRefcount, LambdaExpr::atomicRefcount; çağrılar
// marlin_str_retain_local / marlin_str_release_local). Bu fonksiyonların
// içindeki paralel döngünün gövdesi yine atomiktir (MLIRGenerator,
// emitParallelFor). Görev başlatan programlarda her şey atomik kalır:
// orada stringin hangi iş parçacıklarınca tutulduğunu çalışırken izlemek
// gerekir (ör. "biased reference counting"); henüz yapılmadı.

#include "Sema.h"

#include <unordered_set>

void Sema::markSequentialFunctions() {
    if (!taskStarts.empty()) return;
    std::unordered_set<std::string> concurrent;
    std::vector<std::string> work;
    for (const ParallelCall& call : parallelCalls) work.push_back(call.callee);
    while (!work.empty()) {
        std::string name = std::move(work.back());
        work.pop_back();
        if (!concurrent.insert(name).second) continue;
        auto found = effects.find(name);
        if (found == effects.end()) continue;
        for (const std::string& callee : found->second.callees) work.push_back(callee);
    }
    for (auto& [name, decl] : functionDecls)
        if (!decl->isExtern && !decl->isAsync && !concurrent.count(name)) decl->atomicRefcount = false;
    for (LambdaExpr* lambda : lambdas) lambda->atomicRefcount = false;
}

void Sema::beginRefcountUnit() { refcountUnits.emplace_back(); }

void Sema::endRefcountUnit() {
    RefcountUnit unit = std::move(refcountUnits.back());
    refcountUnits.pop_back();
    if (!unit.releases)
        for (ArrayAccessExpr* read : unit.reads) read->borrowed = true;
    if (unit.append) {
        // Hedef ve en soldaki işlenen: tam iki kez.
        auto* target = static_cast<Identifier*>(unit.append->target.get());
        if (unit.names[target->name] == 2) unit.append->appendInPlace = true;
    }
}

void Sema::noteElementRead(ArrayAccessExpr* access) {
    if (!refcountUnits.empty()) refcountUnits.back().reads.push_back(access);
}

void Sema::noteName(const std::string& name) {
    if (!refcountUnits.empty()) ++refcountUnits.back().names[name];
}

void Sema::noteMayRelease() {
    if (!refcountUnits.empty()) refcountUnits.back().releases = true;
}

void Sema::noteAppendCandidate(AssignmentStmt* node) {
    if (refcountUnits.empty()) return;
    auto* target = dynamic_cast<Identifier*>(node->target.get());
    if (!target || target->ref != Identifier::Ref::Local || !target->type.isString()) return;
    Expression* leftmost = node->value.get();
    while (auto* add = dynamic_cast<BinaryExpr*>(leftmost)) {
        if (add->op != BinaryExpr::Add || !add->type.isString() || !add->right->type.isString()) return;
        leftmost = add->left.get();
    }
    if (leftmost == node->value.get()) return; // sağ taraf bir + değil
    auto* source = dynamic_cast<Identifier*>(leftmost);
    if (!source || source->ref != Identifier::Ref::Local || source->name != target->name) return;
    refcountUnits.back().append = node;
}
