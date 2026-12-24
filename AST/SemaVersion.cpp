// Sema — döngü sürümleme (kurallar: Sema.h, "Döngü sürümleme")
//
// Listenin her elemanına erişim sınır denetimlidir. Denetim döngüde kaldıkça
// LLVM döngüyü vektörleştiremez; listenin hücresini (veri adresi, uzunluk) de
// her turda yeniden okumak zorunda kalabilir:
//
//   for i in 0 .. len(y) { y[i] = a * x[i] + y[i]; }      // x[i] her turda denetlenir
//
// Döngü boyunca hiçbir listenin uzunluğu değişmiyorsa (push, pop, free yok)
// i'nin alacağı bütün değerler [başlangıç, bitiş) aralığındadır ve denetim
// döngüye girerken bir kez yapılabilir. Döngü iki sürüm olarak üretilir:
//
//   x.veri, y.veri = ...                                   // bir kez okunur
//   if başlangıç >= bitiş || (başlangıç >= 0 && bitiş <= len(x) && bitiş <= len(y))
//       for i ... { y.veri[i] = a * x.veri[i] + y.veri[i]; } // denetimsiz
//   else
//       for i ... { ...bugünkü gibi, denetimli... }          // hata aynı turda, aynı mesajla
//
// Program her iki sürümde aynı şeyi yapar; hızlı sürüm yalnızca bütün
// erişimlerin sınır içinde kalacağı zaten bilindiğinde seçilir.
//
// KURALLAR
//
// Sürümlenen döngü:
//   1. `for i in a .. b` aralık döngüsüdür; paralel değildir, @GPU fonksiyonda
//      değildir, gövdesinde başka döngü yoktur (yalnızca en içteki döngüler),
//      break ya da return yoktur (gövde yapısal üretilir; continue olabilir).
//   2. Gövdesi bir listenin uzunluğunu ya da verisinin yerini değiştiremez:
//      push / pop / free / remove yok, liste ya da struct değişkenine atama
//      (yeniden bağlama) yok, marl / await yok, dolaylı çağrı yok, çağırdığı
//      fonksiyonların hiçbiri (çağrı zinciri boyunca) bunları yapmaz
//      (FunctionEffects::resizeReason). Elemanlara yazmak serbesttir.
// Sürümlenen erişim:
//   3. l[i] biçimindedir: l bu fonksiyonun döngü dışında tanımlı bir yerel
//      değişkeni ya da parametresidir (struct listesi de olur; globaller
//      olmaz), indeks döngü değişkeninin kendisidir.
//
// Takma adlar sorun değildir: aynı listeyi gösteren iki değişken aynı hücreyi
// paylaşır ve kural 2 hücrenin döngüde değişmediğini garanti eder. Görevler
// listelerin kopyasını alır, paralel döngüler push yapamaz: başka bir iş
// parçacığı da hücreyi değiştiremez.

#include "Sema.h"

#include <algorithm>
#include <set>

void Sema::beginVersionLoop(ForRangeStmt* loop) {
    VersionLoop candidate{loop, static_cast<int>(scopes.size()) - 1};
    // Paralel döngünün gövdesi ayrı iş parçacıklarında, @GPU fonksiyonunki
    // GPU'da çalışır; ikisi de burada ele alınmaz.
    candidate.blocked = loop->isParallel || gpuFunction;
    versionLoops.push_back(std::move(candidate));
}

void Sema::endVersionLoop() {
    VersionLoop loop = std::move(versionLoops.back());
    versionLoops.pop_back();
    // break / return: gövde cf blokları olarak üretilir (kural 1).
    if (loop.loop->needsCFG) loop.blocked = true;
    if (!loop.blocked && !loop.accesses.empty()) finishedVersionLoops.push_back(std::move(loop));
}

void Sema::blockVersioning() {
    for (VersionLoop& loop : versionLoops) loop.blocked = true;
}

void Sema::noteResize(const std::string& reason) {
    if (currentEffects && currentEffects->resizeReason.empty()) currentEffects->resizeReason = reason;
    blockVersioning();
}

// l[i] (kural 3). Erişim yalnızca en içteki aday döngüye aittir; dıştakiler
// zaten iç döngü yüzünden engellenmiştir.
void Sema::noteVersionAccess(ArrayAccessExpr* access) {
    if (versionLoops.empty()) return;
    VersionLoop& loop = versionLoops.back();
    if (loop.blocked || access->indices.size() != 1) return;

    auto* list = dynamic_cast<Identifier*>(access->target.get());
    auto* index = dynamic_cast<Identifier*>(access->indices[0].get());
    if (!list || !index || index->name != loop.loop->iteratorName) return;

    Symbol* iterator = lookup(index);
    if (!iterator || iterator->kind != Symbol::Iterator || iterator->scopeDepth != loop.bodyDepth) return;
    Symbol* sym = lookup(list);
    if (!sym || sym->kind != Symbol::Variable || sym->funcDepth != funcDepth ||
        sym->scopeDepth >= loop.bodyDepth || !sym->type.isList())
        return;
    loop.accesses.push_back(access);
}

// Program sonu: fonksiyonların etkileri çağrı zinciri boyunca yayılır, sonra
// her aday döngünün çağrıları denetlenir (kural 2).
void Sema::finishLoopVersioning() {
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& [name, fn] : effects) {
            if (!fn.resizeReason.empty()) continue;
            for (const std::string& callee : fn.callees) {
                auto found = effects.find(callee);
                if (found == effects.end() || found->second.resizeReason.empty()) continue;
                fn.resizeReason = "'" + callee + "' fonksiyonunu cagiriyor; o da " +
                                  found->second.resizeReason;
                changed = true;
                break;
            }
        }
    }

    for (VersionLoop& loop : finishedVersionLoops) {
        const bool callsResizer = std::any_of(loop.callees.begin(), loop.callees.end(),
            [&](const std::string& callee) {
                auto found = effects.find(callee);
                // Bekleyen fonksiyon da sayılır: askıdayken başka kod çalışır.
                return found != effects.end() &&
                       (!found->second.resizeReason.empty() || !found->second.awaitReason.empty());
            });
        if (callsResizer) continue;

        std::set<std::string> seen;
        for (ArrayAccessExpr* access : loop.accesses) {
            access->versioned = true;
            auto* list = static_cast<Identifier*>(access->target.get());
            if (seen.insert(list->name).second) loop.loop->versionedLists.push_back(list);
        }
    }
    finishedVersionLoops.clear();
}
