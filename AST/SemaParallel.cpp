// Sema — paralel döngü güvenliği (kurallar: Sema.h)

#include "Sema.h"

#include <map>

bool Sema::isOutside(const Symbol& sym, const ParallelLoop& loop) {
    return sym.kind == Symbol::Global || sym.scopeDepth < loop.bodyDepth;
}

// İndekslerden hangileri tam olarak bu döngünün değişkeni? (i + 1 ya da aynı
// adlı başka bir değişken sayılmaz.)
unsigned Sema::iteratorMask(const ArrayAccessExpr* access, const ParallelLoop& loop) {
    unsigned mask = 0;
    for (size_t i = 0; i < access->indices.size(); ++i) {
        auto* ident = dynamic_cast<Identifier*>(access->indices[i].get());
        if (!ident || ident->name != loop.iterator) continue;
        Symbol* sym = lookup(ident);
        if (sym && sym->kind == Symbol::Iterator && sym->scopeDepth == loop.bodyDepth)
            mask |= 1u << i;
    }
    return mask;
}

void Sema::noteUnsafe(const std::string& reason) {
    if (currentEffects && currentEffects->unsafeReason.empty())
        currentEffects->unsafeReason = reason;
}

// Dışarıdaki bir dizi/liste/matrisin bütün olarak kullanılması (fonksiyona
// verilmesi, sum(a), for x in a ...): hangi elemanlarının okunacağı bilinmez.
void Sema::noteWholeRead(Identifier* ident, const Symbol& sym) {
    if (!inParallel()) return;
    if (sym.kind != Symbol::Variable && sym.kind != Symbol::Global) return;
    if (accumulationNodes.count(ident)) return;
    // Struct'ın bütün olarak kullanılması, dizi/liste/matris alanlarının her
    // birinin bütün olarak kullanılmasıdır.
    if (sym.type.isStruct()) {
        for (const SemLeaf& leaf : leavesOf(sym.type, ident->name)) {
            if (!leaf.type.isArray() && !leaf.type.isList() && !leaf.type.isMatrix()) continue;
            for (auto& loop : parallelLoops)
                if (isOutside(sym, loop)) loop.reads.push_back({leaf.path, ident, 0});
        }
        return;
    }
    // Dışarıdaki sayı değişkenini okumak serbesttir (yazılamaz); döngüde
    // biriktiriliyorsa okunamaz (bkz. finishParallelLoop).
    if (!sym.type.isArray() && !sym.type.isList() && !sym.type.isMatrix()) {
        if (sym.kind != Symbol::Variable || !sym.type.isNumeric()) return;
    }

    for (auto& loop : parallelLoops)
        if (isOutside(sym, loop))
            loop.reads.push_back({ident->name, ident, 0});
}

// degisken = ...
void Sema::noteWholeWrite(Identifier* ident, const Symbol& sym) {
    if (sym.kind == Symbol::Global) {
        noteUnsafe("global degisken '" + ident->name + "' uzerine yaziyor");
        noteGlobalWrite(ident->name);
    }

    for (auto& loop : parallelLoops) {
        if (!isOutside(sym, loop)) continue;
        std::string hint = sym.kind == Symbol::Global
                               ? "(global degiskene birikim de yapilamaz: yerel bir degiskende "
                                 "biriktirip donguden sonra atayin)"
                               : "ya da birikim yapilabilir (" + ident->name + " = " + ident->name +
                                     " + ..., min, max)";
        error(ident, "paralel dongude dongu disinda tanimli '" + ident->name +
                     "' degiskenine atama yapilamaz (yinelemeler ayni anda calisir); yalnizca '" +
                     loop.iterator + "' ile indekslenen elemanlara yazilabilir " + hint);
        return;
    }
}

// a[...]  (okuma)  ya da  a[...] = ...  (yazma)
void Sema::noteElementAccess(ArrayAccessExpr* access, bool isWrite) {
    auto* root = dynamic_cast<Identifier*>(access->target.get());
    if (!root) return;
    Symbol* sym = lookup(root);
    if (!sym || (sym->kind != Symbol::Variable && sym->kind != Symbol::Global)) return;
    if (accumulationNodes.count(access)) return;

    if (isWrite) {
        if (sym->kind == Symbol::Global) {
            noteUnsafe("global '" + root->name + "' uzerine yaziyor");
            noteGlobalWrite(root->name);
        }
        else if (sym->type.isList())
            noteUnsafe("'" + root->name + "' listesini degistiriyor");
        else if (sym->isParam && sym->type.isArray())
            noteUnsafe("parametre olarak aldigi '" + root->name + "' dizisini degistiriyor");
    }

    for (auto& loop : parallelLoops) {
        if (!isOutside(*sym, loop)) continue;
        const unsigned mask = iteratorMask(access, loop);
        if (isWrite && mask == 0) {
            error(access, "paralel dongude '" + root->name + "' elemanina yalnizca dongu degiskeni '" +
                          loop.iterator + "' ile indekslenerek yazilabilir (or. " + root->name + "[" +
                          loop.iterator + "] = ...); aksi halde iki yineleme ayni elemana yazabilir." +
                          (sym->kind == Symbol::Global
                               ? std::string()
                               : " Elemanlarda toplama icin birikim yazilabilir (" + root->name + "[j] = " +
                                     root->name + "[j] + ...)"));
            return;
        }
        (isWrite ? loop.writes : loop.reads).push_back({root->name, access, mask});
    }
}

// l[i].x = ...,  l[i].dizi[j] = ...,  f()[i] = ...  — hedefi bir değişkenin
// doğrudan elemanı olmayan yazma. Kökteki değişkenin indekslendiği erişim
// (l[i]) bulunur ve yazma o elemana yapılmış sayılır: her yineleme farklı bir
// elemanın içine yazıyorsa yarış yoktur.
void Sema::noteNestedWrite(Expression* target) {
    ArrayAccessExpr* rootAccess = nullptr;
    int listLevels = 0;
    Expression* expr = target;
    while (true) {
        if (auto* member = dynamic_cast<MemberExpr*>(expr)) {
            expr = member->base.get();
            continue;
        }
        auto* access = dynamic_cast<ArrayAccessExpr*>(expr);
        if (!access) break;
        if (access->target->type.isList()) ++listLevels;
        rootAccess = access;
        expr = access->target.get();
    }
    if (!rootAccess) return;

    auto* root = dynamic_cast<Identifier*>(expr);
    Symbol* sym = root ? lookup(root) : nullptr;
    if (!sym || (sym->kind != Symbol::Variable && sym->kind != Symbol::Global)) {
        // Kök bir değişken değil (ör. fonksiyonun döndürdüğü liste): neye
        // yazıldığı bilinmez.
        noteUnsafe("bir ifadenin dondurdugu listeyi degistiriyor");
        if (inParallel())
            error(target, "paralel dongude yalnizca bir degiskenin elemanina yazilabilir");
        return;
    }

    // Elemanın içindeki liste bir başvurudur: iki eleman aynı listeyi
    // gösterebilir, bu yüzden farklı yinelemeler aynı belleğe yazabilir.
    if (listLevels > 1) {
        for (auto& loop : parallelLoops) {
            if (!isOutside(*sym, loop)) continue;
            error(target, "paralel dongude '" + root->name + "' elemanlarinin icindeki listelere "
                          "yazilamaz (iki eleman ayni listeyi paylasiyor olabilir)");
            return;
        }
    }
    noteElementAccess(rootAccess, /*isWrite=*/true);
}

// m[k] = ...,  m[k].x = ... — map'e yazma anahtar ekleyebilir (tablo ve
// listeler büyür); iki yineleme aynı anda yapamaz. Map paralel döngüde
// yalnızca okunur.
void Sema::noteMapWrite(const ASTNode* at) {
    noteUnsafe("bir map'i degistiriyor");
    if (inParallel())
        error(at, "paralel dongude map degistirilemez (yalnizca okunabilir)");
}

void Sema::noteMutatingBuiltin(const ASTNode* at, const std::string& name) {
    noteUnsafe("'" + name + "' ile bir listeyi degistiriyor");
    noteResize("'" + name + "' kullaniyor");
    if (inParallel())
        error(at, "paralel dongude '" + name + "' kullanilamaz");
}

void Sema::noteCall(FunctionCallExpr* call) {
    auto* ident = dynamic_cast<Identifier*>(call->target.get());
    const bool direct = ident && ident->ref == Identifier::Ref::Function;

    // marl f(...): f bu fonksiyonun içinde çağrılmaz, ayrı bir görevde çalışır;
    // etkileri bu fonksiyona geçmez (bkz. SemaTask.cpp).
    if (call == startingTask) {
        taskStarts.push_back({direct ? ident->name : "", call->target->type, call, currentFunction});
        blockVersioning();
        return;
    }

    if (!direct) {
        noteResize("degisken uzerinden (dolayli) fonksiyon cagiriyor");
        if (currentEffects) currentEffects->indirectCalls.push_back({call->target->type, call});
        // Hangi fonksiyonun çağrılacağı derlerken bilinmiyor.
        noteUnsafe("degisken uzerinden (dolayli) fonksiyon cagiriyor");
        if (inParallel())
            error(call, "paralel dongude yalnizca adiyla tanimli fonksiyonlar cagrilabilir "
                        "(lambda ve fonksiyon degiskeni cagrilamaz)");
        return;
    }
    if (currentEffects) currentEffects->callees.push_back(ident->name);
    for (VersionLoop& loop : versionLoops) loop.callees.push_back(ident->name);
    if (inParallel()) parallelCalls.push_back({ident->name, call});
}

// ---------------------------------------------------------------------------
// Birikim (kural 6)
//
//   parallel for i in 0 .. n {
//       toplam = toplam + l[i];              // dışarıdaki sayı değişkeni
//       en_kucuk = min(en_kucuk, l[i]);
//       say[etiket[i]] = say[etiket[i]] + 1; // dışarıdaki dizinin herhangi bir elemanı
//   }
//
// Deyim biçimden tanınır: hedef (x ya da a[...]) sağ tarafta aynen bir kez
// geçer ve
//   * bir + / - zincirinin en solundadır: x + a, x - a, x + a * b - c ...
//     (katkı, x yerine 0 konmuş ifadedir: 0 + a * b - c), ya da
//   * en üstteki toplamanın sağ işlenenidir: e + x, ya da
//   * min / max'ın bir argümanıdır: min(x, e), max(e, x).
// Katkı hedefin değişkenini içermez. Hedefin indeksleri yan etkisiz olmalıdır
// (çağrı içermez): bir kez hesaplanırlar.
//
// Anlamı: yinelemelerin katkıları (e) hedefin döngüden önceki değerine
// birleştirilir. Hangi sırayla birleştirildikleri belirsizdir; tamsayılarda
// sonuç sıradan bağımsızdır. Döngü bitmeden hedefin ara değeri görülemez:
// hedef döngüde başka biçimde okunamaz ve yazılamaz.
//
// Kod üretimi deyimi bir memref.atomic_rmw'ye çevirir. CPU'da her parça kendi
// kopyasında biriktirir, kopyalar döngüden sonra sabit sırayla birleşir:
// sonuç çekirdek sayısından bağımsızdır (bkz. LLVMBackend/ParallelAccumulate.h).
// GPU'da birikim atomik işlemdir.
// ---------------------------------------------------------------------------

namespace {

// İki ifade aynı yeri mi gösteriyor? Yalnızca yan etkisiz biçimler
// karşılaştırılır (isim, tamsayı sabiti, aritmetik, eleman ve alan erişimi).
bool sameExpr(const Expression* a, const Expression* b) {
    if (auto* x = dynamic_cast<const Identifier*>(a)) {
        auto* y = dynamic_cast<const Identifier*>(b);
        return y && x->name == y->name;
    }
    if (auto* x = dynamic_cast<const IntegerLiteral*>(a)) {
        auto* y = dynamic_cast<const IntegerLiteral*>(b);
        return y && x->value == y->value && !x->tooLarge && !y->tooLarge;
    }
    if (auto* x = dynamic_cast<const BinaryExpr*>(a)) {
        auto* y = dynamic_cast<const BinaryExpr*>(b);
        return y && x->op == y->op && sameExpr(x->left.get(), y->left.get()) &&
               sameExpr(x->right.get(), y->right.get());
    }
    if (auto* x = dynamic_cast<const UnaryExpr*>(a)) {
        auto* y = dynamic_cast<const UnaryExpr*>(b);
        return y && x->op == y->op && sameExpr(x->operand.get(), y->operand.get());
    }
    if (auto* x = dynamic_cast<const ArrayAccessExpr*>(a)) {
        auto* y = dynamic_cast<const ArrayAccessExpr*>(b);
        if (!y || x->indices.size() != y->indices.size() || !sameExpr(x->target.get(), y->target.get()))
            return false;
        for (size_t i = 0; i < x->indices.size(); ++i)
            if (!sameExpr(x->indices[i].get(), y->indices[i].get())) return false;
        return true;
    }
    if (auto* x = dynamic_cast<const MemberExpr*>(a)) {
        auto* y = dynamic_cast<const MemberExpr*>(b);
        return y && x->field == y->field && sameExpr(x->base.get(), y->base.get());
    }
    return false;
}

// İfade `name` değişkenini (ya da bilinmeyen bir biçimde herhangi bir şeyi)
// kullanıyor mu? Emin olunamayan düğümlerde evet denir.
bool mentions(const Expression* e, const std::string& name) {
    if (!e) return false;
    if (auto* x = dynamic_cast<const Identifier*>(e)) return x->name == name;
    if (dynamic_cast<const IntegerLiteral*>(e) || dynamic_cast<const FloatLiteral*>(e) ||
        dynamic_cast<const BooleanLiteral*>(e) || dynamic_cast<const CharLiteral*>(e) ||
        dynamic_cast<const StringLiteral*>(e))
        return false;
    if (auto* x = dynamic_cast<const BinaryExpr*>(e))
        return mentions(x->left.get(), name) || mentions(x->right.get(), name);
    if (auto* x = dynamic_cast<const UnaryExpr*>(e)) return mentions(x->operand.get(), name);
    if (auto* x = dynamic_cast<const CastExpr*>(e)) return mentions(x->operand.get(), name);
    if (auto* x = dynamic_cast<const MemberExpr*>(e)) return mentions(x->base.get(), name);
    if (auto* x = dynamic_cast<const ArrayAccessExpr*>(e)) {
        if (mentions(x->target.get(), name)) return true;
        for (auto& index : x->indices)
            if (mentions(index.get(), name)) return true;
        return false;
    }
    if (auto* x = dynamic_cast<const FunctionCallExpr*>(e)) {
        if (mentions(x->target.get(), name)) return true;
        for (auto& argument : x->arguments)
            if (mentions(argument.get(), name)) return true;
        return false;
    }
    return true;
}

} // namespace

bool Sema::checkAccumulation(AssignmentStmt* node) {
    using Kind = AssignmentStmt::Accumulate;
    if (!inParallel()) return false;

    // Hedef: x ya da a[...] (a bir değişken).
    Expression* target = node->target.get();
    auto* targetAccess = dynamic_cast<ArrayAccessExpr*>(target);
    auto* root = targetAccess ? dynamic_cast<Identifier*>(targetAccess->target.get())
                              : dynamic_cast<Identifier*>(target);
    if (!root) return false;
    if (targetAccess)
        for (auto& index : targetAccess->indices)
            if (!sameExpr(index.get(), index.get())) return false; // yan etkili indeks
    Symbol* sym = lookup(root);
    if (!sym || sym->kind != Symbol::Variable || !isOutside(*sym, parallelLoops.back())) return false;

    // Sağ taraf: hedef ⊕ e
    Kind kind = Kind::None;
    ExprPtr* copy = nullptr;  // sağ taraftaki hedef
    ExprPtr* value = nullptr; // e
    bool chain = false;       // + / - zinciri: hedef 0 ile değiştirilir
    auto isAddSub = [](Expression* e) {
        auto* binary = dynamic_cast<BinaryExpr*>(e);
        return binary && (binary->op == BinaryExpr::Add || binary->op == BinaryExpr::Sub);
    };
    if (isAddSub(node->value.get())) {
        // Zincirin en solu: (((x ± a) ± b) ± c)
        ExprPtr* leaf = &node->value;
        bool clean = true;
        while (isAddSub(leaf->get())) {
            auto* binary = static_cast<BinaryExpr*>(leaf->get());
            if (mentions(binary->right.get(), root->name)) clean = false;
            leaf = &binary->left;
        }
        auto* top = static_cast<BinaryExpr*>(node->value.get());
        if (clean && sameExpr(leaf->get(), target)) {
            kind = Kind::Add;
            chain = true;
            copy = leaf, value = &node->value;
        } else if (top->op == BinaryExpr::Add && sameExpr(top->right.get(), target) &&
                   !mentions(top->left.get(), root->name)) {
            kind = Kind::Add;
            copy = &top->right, value = &top->left;
        }
    } else if (auto* call = dynamic_cast<FunctionCallExpr*>(node->value.get())) {
        auto* callee = dynamic_cast<Identifier*>(call->target.get());
        const Builtin builtin = callee && !lookup(callee) ? lookupBuiltin(callee->name) : Builtin::None;
        if ((builtin == Builtin::Min || builtin == Builtin::Max) && call->arguments.size() == 2) {
            kind = builtin == Builtin::Min ? Kind::Min : Kind::Max;
            if (sameExpr(call->arguments[0].get(), target))
                copy = &call->arguments[0], value = &call->arguments[1];
            else if (sameExpr(call->arguments[1].get(), target))
                copy = &call->arguments[1], value = &call->arguments[0];
        }
    }
    if (!copy || (!chain && mentions(value->get(), root->name))) return false;

    // Hedefin iki geçişi olağan okuma / yazma sayılmaz.
    accumulationNodes = {root, targetAccess};
    if (!targetAccess) skipWholeRead = true;
    SemType targetType = check(node->target);
    skipWholeRead = false;
    if (targetType.isError() || !targetType.isNumeric()) {
        accumulationNodes.clear();
        if (!targetType.isError())
            error(target, "birikim (" + root->name + " = " + root->name + " + ...) yalnizca sayilarla "
                          "yapilabilir (bulunan: " + targetType.str() + ")");
        return true;
    }

    // Zincirde hedefin sağdaki geçişi 0 olur; katkı bütün sağ taraftır.
    if (chain) {
        auto zero = std::make_unique<IntegerLiteral>(0);
        zero->line = (*copy)->line;
        zero->column = (*copy)->column;
        zero->module = (*copy)->module;
        *copy = std::move(zero);
    } else {
        auto* copyAccess = dynamic_cast<ArrayAccessExpr*>(copy->get());
        accumulationNodes.insert({copyAccess ? copyAccess->target.get() : copy->get(), copyAccess});
    }
    SemType valueType = checkExpecting(node->value, targetType);
    accumulationNodes.clear();
    if (valueType.isError()) return true;

    const SemType& added = (*value)->type;
    if (targetType.isInt() && added.isFloat()) {
        error(value->get(), "tamsayi birikime ondalikli deger eklenemez (bulunan: " + added.str() +
                            "); degeri once bir tamsayi degiskene atayin");
        return true;
    }
    if (sym->readOnly) {
        error(root, "matris parametresi '" + root->name + "' degistirilemez; yerel bir kopya "
                    "kullanin (or. matrix<float> m = " + root->name + ";)");
        return true;
    }
    if (sym->type.isList()) noteUnsafe("'" + root->name + "' listesini degistiriyor");
    else if (sym->isParam && sym->type.isArray())
        noteUnsafe("parametre olarak aldigi '" + root->name + "' dizisini degistiriyor");

    coerce(*value, targetType);
    node->accumulate = kind;
    node->accumulateValue = value->get();
    for (auto& loop : parallelLoops)
        if (isOutside(*sym, loop)) loop.accumulations.push_back({root->name, node, kind});
    return true;
}

// Döngü bitti: yazılan her dizi için okumaları denetle (kural 3).
void Sema::finishParallelLoop(ParallelLoop& loop) {
    // Birikim hedefleri (kural 6): hep aynı işlem; döngüde başka kullanım yok.
    using Kind = AssignmentStmt::Accumulate;
    auto family = [](Kind kind) { return kind == Kind::Sub ? Kind::Add : kind; };
    std::map<std::string, Kind> accumulated;
    for (auto& acc : loop.accumulations) {
        auto [it, inserted] = accumulated.emplace(acc.name, family(acc.kind));
        if (!inserted && it->second != family(acc.kind))
            error(acc.at, "'" + acc.name + "' ayni paralel dongude farkli islemlerle biriktirilemez "
                          "(+/- , min ve max'tan yalnizca biri)");
    }
    auto checkUse = [&](const ParallelAccess& use) {
        if (!accumulated.count(use.name)) return true;
        error(use.at, "'" + use.name + "' bu paralel dongude biriktiriliyor (" + use.name + " = " +
                      use.name + " + ... gibi); dongu bitene kadar baska bicimde okunamaz ya da "
                      "yazilamaz. Degerini donguden sonra kullanin");
        return false;
    };
    for (auto& write : loop.writes) checkUse(write);
    for (auto& read : loop.reads) checkUse(read);

    // Bir diziye birden çok yerden yazılıyorsa hepsinde döngü değişkeni aynı
    // konumda durmalı: a[i, 0] ve a[0, i] farklı yinelemelerde çakışabilir.
    std::map<std::string, unsigned> writeMasks;
    for (auto& write : loop.writes) {
        auto [it, inserted] = writeMasks.emplace(write.name, write.iteratorMask);
        if (inserted) continue;
        it->second &= write.iteratorMask;
        if (it->second == 0) {
            error(write.at, "paralel dongude '" + write.name + "' elemanlarina yazarken '" +
                            loop.iterator + "' hep ayni konumda indeks olmali");
            it->second = write.iteratorMask;
        }
    }

    for (auto& read : loop.reads) {
        auto written = writeMasks.find(read.name);
        if (written == writeMasks.end() || (read.iteratorMask & written->second)) continue;
        error(read.at, "'" + read.name + "' bu paralel dongude yaziliyor; ayni dongude yalnizca '" +
                       loop.iterator + "' ile (yazildigi konumda) indekslenerek okunabilir. "
                       "Baska bir yinelemenin yazdigi eleman okunamaz");
    }
}

// Program bitti: bütün fonksiyonların etkileri biliniyor. Güvensizlik çağrı
// zinciri boyunca yayılır (f, g'yi çağırıyorsa ve g güvensizse f de güvensizdir).
void Sema::checkParallelCalls() {
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& [name, fn] : effects) {
            if (!fn.unsafeReason.empty()) continue;
            for (auto& callee : fn.callees) {
                auto found = effects.find(callee);
                if (found == effects.end() || found->second.unsafeReason.empty()) continue;
                fn.unsafeReason = "'" + callee + "' fonksiyonunu cagiriyor; o da " +
                                  found->second.unsafeReason;
                changed = true;
                break;
            }
        }
    }

    // GPU'ya is vermek de ayni sekilde yayilir (bkz. @GPU kurallari, kural 5).
    changed = true;
    while (changed) {
        changed = false;
        for (auto& [name, fn] : effects) {
            if (!fn.gpuWorkReason.empty()) continue;
            for (auto& callee : fn.callees) {
                auto found = effects.find(callee);
                if (found == effects.end() || found->second.gpuWorkReason.empty()) continue;
                fn.gpuWorkReason = "'" + callee + "' fonksiyonunu cagiriyor; o da " +
                                   found->second.gpuWorkReason;
                changed = true;
                break;
            }
        }
    }

    for (auto& call : parallelCalls) {
        auto found = effects.find(call.callee);
        if (found == effects.end()) continue;
        if (!found->second.unsafeReason.empty())
            error(call.at, "paralel dongude '" + call.callee + "' cagrilamaz: " +
                           found->second.unsafeReason);
        else if (!found->second.gpuWorkReason.empty())
            error(call.at, "paralel dongude '" + call.callee + "' cagrilamaz: " +
                           found->second.gpuWorkReason +
                           " (paralel dongunun icinden GPU'ya yeni is verilemez)");
    }
}
