// MLIRGenerator — liste elemanları ve struct listeleri
//
// list<Nokta> tek bir liste değildir: elemanın her yaprağı için ayrı bir
// liste ("sütun") tutulur (bkz. SemType.h, leavesOf). Buradaki her işlem,
// sütunlara tek tek uygulanan sıradan liste işlemidir:
//
//   push(l, p)     her sütuna p'nin o yaprağı eklenir
//   l[i]           her sütunun i. elemanı okunur  → struct değeri
//   l[i].x         yalnızca x sütunundan okunur
//   l[i].x = v     yalnızca x sütununa yazılır
//
// Sütunlar hep birlikte büyüyüp küçüldüğü için uzunlukları eşittir; indeks
// yalnızca ilk sütunda denetlenir.
//
// ELEMAN OLARAK MATRİS, DİZİ VE LİSTE
//
// Struct'ın alanı sayı ya da string değilse sütunun elemanı bir bellektir:
//
//   matris  elemanın KENDİ belleği (matris değerdir). Listeye yazılırken
//           sahiplenilir (yeni hesaplandıysa devralınır, bir değişkense
//           kopyalanır); üzerine yazılınca ve free(l) ile bırakılır. Okunan
//           değer ödünçtür; bir değişkene yazılırsa kopyalanır.
//   dizi    elemana ait, yığın belleğinde ayrı bir dizi (değişkenlerin dizisi
//           yığıtta yaşar, listeden kısa ömürlüdür). Yazılırken kopyalanır,
//           free(l) ile bırakılır.
//   liste   başvuru: sütunda yalnızca listenin hücresi durur. İki eleman aynı
//           listeyi paylaşabilir; free(l) onu bırakmaz (stringler gibi).
//
// Aynı kod sıradan list<T> için de çalışır: tek sütunu vardır.

#include "MLIRGenerator.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

// ===========================================================================
// Elemanın saklanan hali
// ===========================================================================

mlir::Value MLIRGenerator::adoptElement(mlir::Value value, const SemType& type, int line,
                                        mlir::Location loc) {
    if (type.isMatrix()) return takeMatrixOwnership(value, line, loc);
    if (isHandle(type)) return ownHandle(value, type, loc);
    if (type.isArray()) {
        auto memRefType = mlir::cast<mlir::MemRefType>(typeManager.convert(type));
        mlir::Value copy = ctx.builder.create<mlir::memref::AllocOp>(loc, memRefType);
        copyArray(value, copy, type, /*releaseOld=*/false, loc);
        return copy;
    }
    return value;
}

mlir::Value MLIRGenerator::borrowElement(mlir::Value stored, const SemType& type,
                                         mlir::Location loc, bool borrowed) {
    // Matris, ifade içinde tensor olarak görülür (salt okunur: bellek listenindir).
    if (type.isMatrix()) return matrixManager.toTensor(stored, /*writable=*/false, loc);
    // String / task: okunan değer bu deyimin başvurusu olur (bkz. MLIRGeneratorString.cpp);
    // deyimde eleman bırakılamıyorsa ödünç alınır (bkz. AST/SemaRefcount.cpp).
    if (isHandle(type) && !borrowed) {
        retainHandle(stored, type, loc);
        handleResult(stored, type);
    }
    return stored;
}

void MLIRGenerator::releaseElement(mlir::Value stored, const SemType& type, mlir::Location loc) {
    if (type.isMatrix()) {
        matrixManager.freeBuffer(stored, loc);
    } else if (isHandle(type)) {
        releaseHandle(stored, type, loc);
    } else if (type.isArray()) {
        if (holdsStrings(type)) releaseStringArray(stored, type, loc);
        ctx.builder.create<mlir::memref::DeallocOp>(loc, stored);
    }
}

// ===========================================================================
// Okuma
// ===========================================================================

MLIRGenerator::Values MLIRGenerator::emitElement(ArrayAccessExpr* node, size_t begin, size_t count) {
    auto loc = locOf(node);
    Expression* list = node->target.get();
    const std::vector<SemLeaf> columns = leavesOf(list->type);

    // Sürümlenen döngünün hızlı gövdesi: veri döngüden önce okundu, indeks
    // döngüye girerken denetlendi.
    const Values* fast = versionedColumns(node);
    Values cells = fast ? Values{} : emitLeaves(list, begin, count);
    mlir::Value index = toIndex(emitExpr(node->indices[0].get()), node->indices[0]->type, loc);

    Values values;
    for (size_t i = 0; i < count; ++i) {
        mlir::Value stored = fast
            ? listManager.loadAt((*fast)[begin + i], index, loc)
            : listManager.loadElement(cells[i], index, node->line, loc, /*checked=*/i == 0);
        values.push_back(borrowElement(stored, columns[begin + i].type.elementType(), loc, node->borrowed));
    }
    return values;
}

// [Nokta(1, 2), Nokta(3, 4)]  ya da  []
MLIRGenerator::Values MLIRGenerator::emitStructListLiteral(ListLiteral* node) {
    auto loc = locOf(node);
    const std::vector<SemLeaf> columns = leavesOf(node->type);

    std::vector<Values> stored(columns.size());
    for (auto& elem : node->elements) {
        Values values = emitLeaves(elem.get());
        for (size_t i = 0; i < columns.size(); ++i)
            stored[i].push_back(
                adoptElement(values[i], columns[i].type.elementType(), node->line, loc));
    }

    Values cells;
    for (size_t i = 0; i < columns.size(); ++i)
        cells.push_back(listManager.create(
            typeManager.convert(columns[i].type.elementType()), stored[i], loc));
    return cells;
}

// ===========================================================================
// push / pop / free
// ===========================================================================

void MLIRGenerator::emitListPush(FunctionCallExpr* node) {
    auto loc = locOf(node);
    Expression* list = node->arguments[0].get();
    const std::vector<SemLeaf> columns = leavesOf(list->type);

    Values cells = emitLeaves(list);
    Values values = emitLeaves(node->arguments[1].get());
    for (size_t i = 0; i < columns.size(); ++i)
        values[i] = adoptElement(values[i], columns[i].type.elementType(), node->line, loc);
    for (size_t i = 0; i < columns.size(); ++i)
        listManager.push(cells[i], values[i], loc);
}

// Çıkarılan eleman artık listeye ait değildir: matrisi bu deyimin geçicisi
// olur (sahiplenilmezse deyim sonunda bırakılır), dizisi yığıta kopyalanır.
MLIRGenerator::Values MLIRGenerator::emitListPop(FunctionCallExpr* node) {
    auto loc = locOf(node);
    Expression* list = node->arguments[0].get();
    const std::vector<SemLeaf> columns = leavesOf(list->type);

    Values cells = emitLeaves(list);
    Values values;
    for (size_t i = 0; i < columns.size(); ++i) {
        const SemType& type = columns[i].type.elementType();
        mlir::Value stored = listManager.pop(cells[i], node->line, loc);
        if (type.isMatrix()) {
            setMatrixResult({matrixManager.toTensor(stored, /*writable=*/false, loc), stored});
            values.push_back(lastValue);
        } else if (type.isArray()) {
            mlir::Value copy = createStorage(type, loc);
            ctx.builder.create<mlir::memref::CopyOp>(loc, stored, copy);
            ctx.builder.create<mlir::memref::DeallocOp>(loc, stored);
            // (Elemanların başvuruları kopyayla birlikte taşındı.)
            if (holdsStrings(type)) temporaries.push_back({copy, type});
            values.push_back(copy);
        } else {
            if (isHandle(type)) handleResult(stored, type); // listenin başvurusu deyime geçer
            values.push_back(stored);
        }
    }
    return values;
}

void MLIRGenerator::emitListFree(FunctionCallExpr* node) {
    auto loc = locOf(node);
    Expression* list = node->arguments[0].get();
    const std::vector<SemLeaf> columns = leavesOf(list->type);

    Values cells = emitLeaves(list);
    for (size_t i = 0; i < columns.size(); ++i) freeListValue(cells[i], columns[i].type, loc);
}

void MLIRGenerator::ownTemporaryList(Expression* arg, const Values& cells) {
    const std::vector<SemLeaf> columns = leavesOf(arg->type);
    for (size_t i = 0; i < columns.size(); ++i) temporaries.push_back({cells[i], columns[i].type});
}

// Tek bir listeyi (struct listesinde bir sütunu) bırakır. Elemanların kendi
// bellekleri (matris, dizi) ve tuttukları stringler / görevler önce bırakılır.
void MLIRGenerator::freeListValue(mlir::Value cell, const SemType& listType, mlir::Location loc) {
    const SemType& type = listType.elementType();
    if (type.isMatrix() || type.isArray() || isHandle(type)) {
        mlir::Value zero = ctx.builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
        mlir::Value one = ctx.builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
        mlir::Value length = listManager.length(cell, loc);
        ctx.builder.create<mlir::scf::ForOp>(
            loc, zero, length, one, mlir::ValueRange(),
            [&](mlir::OpBuilder& b, mlir::Location l, mlir::Value index, mlir::ValueRange) {
                mlir::Value stored = listManager.loadElement(cell, index, 0, l, /*checked=*/false);
                releaseElement(stored, type, l);
                b.create<mlir::scf::YieldOp>(l);
            });
    }
    listManager.free(cell, loc);
}

// ===========================================================================
// Yazma:  liste[i] = deger;   liste[i].alan = deger;   liste[i].a.b = deger;
// ===========================================================================

void MLIRGenerator::assignElement(AssignmentStmt* node) {
    auto loc = locOf(node);

    // Hedef, elemanın hangi yapraklarına düşüyor?
    size_t begin = 0;
    const size_t count = leavesOf(node->target->type).size();
    Expression* target = node->target.get();
    while (auto* member = dynamic_cast<MemberExpr*>(target)) {
        begin += leafOffset(member);
        target = member->base.get();
    }
    auto* access = static_cast<ArrayAccessExpr*>(target); // Sema doğruladı
    Expression* list = access->target.get();
    const std::vector<SemLeaf> columns = leavesOf(list->type);

    const Values* fast = versionedColumns(access);
    Values cells = fast ? Values(fast->begin() + begin, fast->begin() + begin + count)
                        : emitLeaves(list, begin, count);
    mlir::Value index = toIndex(emitExpr(access->indices[0].get()), access->indices[0]->type, loc);
    Values values = emitLeaves(node->value.get());

    std::vector<SemType> types;
    for (size_t i = 0; i < count; ++i) types.push_back(columns[begin + i].type.elementType());
    adoptOwnedValues(values, types, node->line, loc);
    writeElement(cells, types, index, values, node->line, loc, /*checked=*/!fast,
                 /*cellsAreData=*/fast != nullptr);
    flushTemporaries(loc);
}

// Sağ taraf elemanın eski değerini kullanmış olabilir (l[i] = f(l[i])).
// Önce bütün yeni değerler (matris bellekleri, stringler) sahiplenilir, eskiler
// ancak ondan sonra (writeElement) bırakılır.
void MLIRGenerator::adoptOwnedValues(Values& values, llvm::ArrayRef<SemType> types, int line,
                                     mlir::Location loc) {
    for (size_t i = 0; i < values.size(); ++i)
        if (types[i].isMatrix() || isHandle(types[i]))
            values[i] = adoptElement(values[i], types[i], line, loc);
}

// Sütunların `index`teki elemanlarının yerine `values` yazılır (matris ve
// handle değerleri adoptOwnedValues ile sahiplenilmiş olmalı). `checked`: indeks
// ilk sütunda denetlenir.
void MLIRGenerator::writeElement(const Values& cells, llvm::ArrayRef<SemType> types,
                                 mlir::Value index, const Values& values, int line,
                                 mlir::Location loc, bool checked, bool cellsAreData) {
    for (size_t i = 0; i < cells.size(); ++i) {
        const SemType& type = types[i];
        const bool check = checked && i == 0;
        auto load = [&](bool withCheck) {
            return cellsAreData ? listManager.loadAt(cells[i], index, loc)
                                : listManager.loadElement(cells[i], index, line, loc, withCheck);
        };
        auto store = [&](bool withCheck) {
            if (cellsAreData) listManager.storeAt(cells[i], index, values[i], loc);
            else listManager.storeElement(cells[i], index, values[i], line, loc, withCheck);
        };
        if (type.isArray()) {
            // Elemanın dizisi yerinde kalır; içeriği değişir.
            mlir::Value stored = load(check);
            copyArray(values[i], stored, type, /*releaseOld=*/true, loc);
        } else if (type.isMatrix() || isHandle(type)) {
            mlir::Value old = load(check);
            store(/*withCheck=*/false);
            releaseElement(old, type, loc);
        } else {
            store(check);
        }
    }
}

const MLIRGenerator::Values* MLIRGenerator::versionedColumns(ArrayAccessExpr* access) {
    if (!access->versioned) return nullptr;
    auto found = versionedData.find(static_cast<Identifier*>(access->target.get())->name);
    return found == versionedData.end() ? nullptr : &found->second;
}

// ===========================================================================
// for p in liste
//
// Döngü değişkeni "p.x", "p.y" adlı yapraklardır; her yinelemede listeden
// okunurlar. Matris ve dizi yaprakları listedeki elemanın belleğine doğrudan
// bağlanır (kopyalanmaz; Sema değiştirilmelerine izin vermez).
// ===========================================================================

void MLIRGenerator::emitStructListLoop(ForCollectionStmt* node) {
    auto loc = locOf(node);
    const SemType& collectionType = node->collection->type;
    const std::vector<SemLeaf> fields = leavesOf(node->iterType, node->iteratorName);

    // for k in m: map'in anahtar listesi üzerinde (eklenme sırasıyla).
    std::vector<SemLeaf> columns;
    Values cells;
    if (collectionType.isMap()) {
        Values parts = emitLeaves(node->collection.get());
        cells.push_back(parts[kMapKeysLeafPos]);
        columns.push_back({"", SemType::List(collectionType.keyType())});
    } else {
        columns = leavesOf(collectionType);
        cells = emitLeaves(node->collection.get());
    }
    flushTemporaries(loc);

    // Uzunluk döngüye girerken bir kez okunur; eleman her yinelemede sınır
    // denetimiyle okunur (gövde listeyi kısaltabilir).
    mlir::Type indexType = ctx.builder.getIndexType();
    mlir::Value zero = arithManager.buildIntConstant(0, indexType, loc);
    mlir::Value size = listManager.length(cells[0], loc);
    mlir::Value one = arithManager.buildIntConstant(1, indexType, loc);

    cfManager.buildCountedLoop(loc, zero, size, one, /*isSigned=*/true,
        /*structured=*/!node->needsCFG, node->hasContinue,
        [&](mlir::Value index) {
            scopeManager.pushScope();
            llvm::SmallVector<Owned, 4> iterators;
            for (size_t i = 0; i < columns.size(); ++i) {
                const SemType& type = fields[i].type;
                mlir::Value stored = listManager.loadElement(cells[i], index, node->line, loc,
                                                             /*checked=*/i == 0);
                // Liste yaprağı bir yuvada tutulur (değişkenlerdeki gibi);
                // diğerleri doğrudan bağlanır.
                if (type.isList() || isHandle(type)) {
                    mlir::Value storage = createStorage(type, loc);
                    storeTo(stored, storage, type, loc);
                    // String / task yineleme boyunca kendi başvurusunu tutar
                    // (gövde elemanı listeden çıkarsa da değer geçerli kalır).
                    if (isHandle(type)) {
                        retainHandle(stored, type, loc);
                        iterators.push_back({storage, type});
                    }
                    stored = storage;
                }
                scopeManager.declareVariable(fields[i].path, stored);
            }
            emitLoopBody(node->body.get(), iterators);
            scopeManager.popScope();
        });
}
