#include "MLIRListManager.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <algorithm>

using namespace mlir;

static const int64_t kMinCapacity = 4;

// ===========================================================================
// Yardımcılar
// ===========================================================================

Value MLIRListManager::loadData(Value list, Location loc) {
    return ctx.builder.create<memref::LoadOp>(loc, list);
}

Value MLIRListManager::loadAt(Value data, Value index, Location loc) {
    return ctx.builder.create<memref::LoadOp>(loc, data, ValueRange(index));
}

void MLIRListManager::storeAt(Value data, Value index, Value value, Location loc) {
    ctx.builder.create<memref::StoreOp>(loc, value, data, ValueRange(index));
}

Value MLIRListManager::resized(Value data, Value newLength, Location loc) {
    OpBuilder& b = ctx.builder;
    OpFoldResult sizes[] = {newLength};
    OpFoldResult strides[] = {b.getIndexAttr(1)};
    return b.create<memref::ReinterpretCastOp>(
        loc, cast<MemRefType>(data.getType()), data,
        /*offset=*/OpFoldResult(b.getIndexAttr(0)), sizes, strides);
}

void MLIRListManager::emitIf(Value cond, Location loc, llvm::function_ref<void()> body) {
    OpBuilder& b = ctx.builder;
    auto ifOp = b.create<scf::IfOp>(loc, TypeRange(), cond,
                                    /*addThenBlock=*/true, /*addElseBlock=*/false);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(&ifOp.getThenRegion().front());
    body();
    b.create<scf::YieldOp>(loc);
}

Value MLIRListManager::toI64(Value index, Location loc) {
    return ctx.builder.create<arith::IndexCastOp>(loc, ctx.builder.getI64Type(), index);
}

// İndeks işaretsiz karşılaştırılır: negatif bir indeks çok büyük bir sayı
// olarak görünür ve o da yakalanır.
void MLIRListManager::checkIndex(Value index, Value length, int line, Location loc) {
    OpBuilder& b = ctx.builder;
    Value outOfBounds = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, index, length);
    emitIf(outOfBounds, loc, [&] {
        Value lineValue = b.create<arith::ConstantIntOp>(loc, line, 32);
        runtime.call("marlin_panic_index", {toI64(index, loc), toI64(length, loc), lineValue}, loc);
    });
}

// ===========================================================================
// Oluşturma ve sorgulama
// ===========================================================================

// Kapasite (bkz. başlık): n <= 4 ise 4, değilse n'den küçük olmayan ilk 2'nin
// kuvveti = 1 << (64 - clz(n - 1)).
Value MLIRListManager::createWithLength(mlir::Type elementType, Value length, Location loc) {
    OpBuilder& b = ctx.builder;
    MemRefType dataType = MemRefType::get({ShapedType::kDynamic}, elementType);
    MemRefType cellType = MemRefType::get({}, dataType);
    mlir::Type i64 = b.getI64Type();
    Value n = b.create<arith::IndexCastOp>(loc, i64, length);
    Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
    Value minimum = b.create<arith::ConstantIntOp>(loc, kMinCapacity, 64);
    Value bits = b.create<arith::SubIOp>(
        loc, b.create<arith::ConstantIntOp>(loc, 64, 64),
        b.create<math::CountLeadingZerosOp>(loc, b.create<arith::SubIOp>(loc, n, one)));
    Value power = b.create<arith::ShLIOp>(loc, one, bits);
    Value small = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, n, minimum);
    Value capacity = b.create<arith::SelectOp>(loc, small, minimum, power);

    Value cell = b.create<memref::AllocOp>(loc, cellType, b.getI64IntegerAttr(1));
    Value buffer = b.create<memref::AllocOp>(
        loc, dataType, ValueRange(b.create<arith::IndexCastOp>(loc, b.getIndexType(), capacity).getResult()));
    b.create<memref::StoreOp>(loc, resized(buffer, length, loc), cell);
    return cell;
}

Value MLIRListManager::create(mlir::Type elementType, llvm::ArrayRef<Value> elements,
                              Location loc) {
    OpBuilder& b = ctx.builder;
    MemRefType dataType = MemRefType::get({ShapedType::kDynamic}, elementType);
    MemRefType cellType = MemRefType::get({}, dataType);

    const int64_t count = static_cast<int64_t>(elements.size());
    const int64_t capacity =
        std::max<int64_t>(kMinCapacity, static_cast<int64_t>(llvm::PowerOf2Ceil(count)));

    // Hücrenin hizalaması açıkça 1 verilir. Verilmezse MLIR, eleman tipi
    // skaler olmadığı için (memref tanımlayıcısı, 40 bayt) hizalamayı 40 alır
    // ve adresi elle hizalar: malloc(80), ardından ptrtoint / urem / inttoptr.
    // inttoptr ile üretilen adresin nereden geldiğini LLVM izleyemez; hücre
    // "her şeyi gösterebilir" sayılır ve `push` döngüsünde hücreye her turda
    // yazılan uzunluk döngü dışına çıkarılamaz. Hizalama 1 iken bu ifadeler
    // inttoptr(ptrtoint(p)) olur ve LLVM onu p'ye katlar; malloc'un döndürdüğü
    // adres zaten 16 bayt hizalıdır.
    Value cell = b.create<memref::AllocOp>(loc, cellType, b.getI64IntegerAttr(1));
    Value capacityValue = b.create<arith::ConstantIndexOp>(loc, capacity);
    Value buffer = b.create<memref::AllocOp>(loc, dataType, ValueRange(capacityValue));
    Value data = resized(buffer, b.create<arith::ConstantIndexOp>(loc, count), loc);

    for (int64_t i = 0; i < count; ++i) {
        Value index = b.create<arith::ConstantIndexOp>(loc, i);
        b.create<memref::StoreOp>(loc, elements[i], data, ValueRange(index));
    }
    b.create<memref::StoreOp>(loc, data, cell);
    return cell;
}

Value MLIRListManager::length(Value list, Location loc) {
    return ctx.builder.create<memref::DimOp>(loc, loadData(list, loc), 0);
}

Value MLIRListManager::loadElement(Value list, Value index, int line, Location loc,
                                    bool checked) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    if (checked) checkIndex(index, b.create<memref::DimOp>(loc, data, 0), line, loc);
    return b.create<memref::LoadOp>(loc, data, ValueRange(index));
}

void MLIRListManager::storeElement(Value list, Value index, Value value, int line,
                                   Location loc, bool checked) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    if (checked) checkIndex(index, b.create<memref::DimOp>(loc, data, 0), line, loc);
    b.create<memref::StoreOp>(loc, value, data, ValueRange(index));
}

void MLIRListManager::accumulateElement(Value list, Value index, Value value,
                                        arith::AtomicRMWKind kind, int line, Location loc) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    checkIndex(index, b.create<memref::DimOp>(loc, data, 0), line, loc);
    b.create<memref::AtomicRMWOp>(loc, kind, value, data, ValueRange(index));
}

// ===========================================================================
// push / pop / free
// ===========================================================================

void MLIRListManager::push(Value list, Value value, Location loc) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    Value length = b.create<memref::DimOp>(loc, data, 0);

    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value minCapacity = b.create<arith::ConstantIndexOp>(loc, kMinCapacity);

    // Dolu mu?  uzunluk >= 4  ve  uzunluk ikinin kuvveti.
    // İkinin kuvveti denetimi (n ^ (n-1)) > n-1 biçiminde yazılır: n ^ (n-1)
    // n'nin en düşük bitinin iki katı eksi birdir; bu yalnızca en düşük bit
    // n'nin kendisiyken n-1'i aşar (n = 0'da da yanlış verir). Olağan biçim
    // (n & (n-1)) == 0, LLVM'de ctpop(n) < 2'ye çevrilir; popcnt komutu
    // olmayan genel x86-64 hedefinde de koşul dallara bölününce ~20 komutluk
    // yazılımsal bit sayımına açılır ve her push'ta çalışır.
    Value lengthMinusOne = b.create<arith::SubIOp>(loc, length, one);
    Value spread = b.create<arith::XOrIOp>(loc, length, lengthMinusOne);
    Value isPowerOfTwo =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, spread, lengthMinusOne);
    Value atLeastMin = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, length, minCapacity);
    Value isFull = b.create<arith::AndIOp>(loc, isPowerOfTwo, atLeastMin);

    // Doluysa belleği iki katına çıkar. realloc eski elemanları taşır ve eski
    // belleği bırakır; yeni veri hücreye yazıldığı için listeyi gösteren
    // herkes onu görür.
    emitIf(isFull, loc, [&] {
        Value two = b.create<arith::ConstantIndexOp>(loc, 2);
        Value newCapacity = b.create<arith::MulIOp>(loc, length, two);
        Value grown = b.create<memref::ReallocOp>(
            loc, cast<MemRefType>(data.getType()), data, newCapacity);
        b.create<memref::StoreOp>(loc, grown, list);
    });

    // Uzunluğu bir artır ve yeni elemanı sona yaz.
    Value current = loadData(list, loc);
    Value newLength = b.create<arith::AddIOp>(loc, length, one);
    Value extended = resized(current, newLength, loc);
    b.create<memref::StoreOp>(loc, value, extended, ValueRange(length));
    b.create<memref::StoreOp>(loc, extended, list);
}

Value MLIRListManager::pop(Value list, int line, Location loc) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    Value length = b.create<memref::DimOp>(loc, data, 0);

    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value isEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, length, zero);
    emitIf(isEmpty, loc, [&] {
        Value lineValue = b.create<arith::ConstantIntOp>(loc, line, 32);
        runtime.call("marlin_panic_pop", {lineValue}, loc);
    });

    // Bellek küçültülmez; yalnızca uzunluk bir azalır.
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value last = b.create<arith::SubIOp>(loc, length, one);
    Value value = b.create<memref::LoadOp>(loc, data, ValueRange(last));
    b.create<memref::StoreOp>(loc, resized(data, last, loc), list);
    return value;
}

void MLIRListManager::removeAt(Value list, Value index, Location loc) {
    OpBuilder& b = ctx.builder;
    Value data = loadData(list, loc);
    Value length = b.create<memref::DimOp>(loc, data, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value last = b.create<arith::SubIOp>(loc, length, one);

    // data[j] = data[j + 1],  j = index .. last - 1
    b.create<scf::ForOp>(loc, index, last, one, ValueRange(),
        [&](OpBuilder& nb, Location l, Value j, ValueRange) {
            Value next = nb.create<arith::AddIOp>(l, j, one);
            Value moved = nb.create<memref::LoadOp>(l, data, ValueRange(next));
            nb.create<memref::StoreOp>(l, moved, data, ValueRange(j));
            nb.create<scf::YieldOp>(l);
        });
    // Bellek küçültülmez; yalnızca uzunluk bir azalır (pop gibi).
    b.create<memref::StoreOp>(loc, resized(data, last, loc), list);
}

void MLIRListManager::free(Value list, Location loc) {
    OpBuilder& b = ctx.builder;
    b.create<memref::DeallocOp>(loc, loadData(list, loc));
    b.create<memref::DeallocOp>(loc, list);
}
