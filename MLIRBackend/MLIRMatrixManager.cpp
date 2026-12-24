#include "MLIRMatrixManager.h"

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineMap.h"

using namespace mlir;

// Boyut sayısı `rank`, bütün boyutları çalışırken belli olan şekil.
static llvm::SmallVector<int64_t, 4> dynamicShape(unsigned rank) {
    return llvm::SmallVector<int64_t, 4>(rank, ShapedType::kDynamic);
}

static MemRefType bufferTypeOf(mlir::Type elementType, unsigned rank) {
    return MemRefType::get(dynamicShape(rank), elementType);
}

static RankedTensorType tensorTypeOf(mlir::Type elementType, unsigned rank) {
    return RankedTensorType::get(dynamicShape(rank), elementType);
}

static mlir::Type elementTypeOf(Value matrix) {
    return cast<ShapedType>(matrix.getType()).getElementType();
}

static unsigned rankOf(Value matrix) {
    return static_cast<unsigned>(cast<ShapedType>(matrix.getType()).getRank());
}

// ===========================================================================
// Köprüler ve yardımcılar
// ===========================================================================

// `restrict`: bu tensor başka hiçbir tensor ile aynı belleği göstermez.
// Matrisler değer olduğu için bu her zaman doğrudur ve bufferization'ın
// analiz yapabilmesi için gereklidir. `writable` yalnızca yeni ayrılmış sonuç
// belleklerinde verilir; değişkenlerden okunan matrisler salt okunurdur.
Value MLIRMatrixManager::toTensor(Value buffer, bool writable, Location loc) {
    return ctx.builder.create<bufferization::ToTensorOp>(
        loc, tensorTypeOf(elementTypeOf(buffer), rankOf(buffer)), buffer,
        /*restrict=*/true, writable);
}

// `read_only`: dönen bellek bu noktada yalnızca okunacak (ya da sahibi
// değişecek); bufferization korumak için kopya çıkarmasın.
Value MLIRMatrixManager::toBuffer(Value tensor, Location loc) {
    return ctx.builder.create<bufferization::ToMemrefOp>(
        loc, bufferTypeOf(elementTypeOf(tensor), rankOf(tensor)), tensor, /*read_only=*/true);
}

Value MLIRMatrixManager::dim(Value tensor, unsigned dimension, Location loc) {
    return ctx.builder.create<tensor::DimOp>(loc, tensor, static_cast<int64_t>(dimension));
}

llvm::SmallVector<Value, 4> MLIRMatrixManager::shapeOf(Value tensor, Location loc) {
    llvm::SmallVector<Value, 4> sizes;
    for (unsigned d = 0; d < rankOf(tensor); ++d)
        sizes.push_back(dim(tensor, d, loc));
    return sizes;
}

Value MLIRMatrixManager::zeroOf(mlir::Type elementType, Location loc) {
    return ctx.builder.create<arith::ConstantOp>(
        loc, cast<TypedAttr>(ctx.builder.getZeroAttr(elementType)));
}

// ===========================================================================
// Bellek
//
// Matris belleği iki yerde yaşayabilir: CPU'da (yığın belleği, memref.alloc)
// ya da GPU'da (gpu.alloc). İkisi de aynı tiptedir (memref); hangisinde
// olduğunu fonksiyonun hedefi belirler: @GPU fonksiyonun bütün matrisleri
// GPU'dadır. İkisi arasında veri yalnızca gpu.memcpy ile taşınır.
// ===========================================================================

Value MLIRMatrixManager::allocateIn(llvm::ArrayRef<Value> sizes, mlir::Type elementType,
                                    bool onDevice, Location loc) {
    MemRefType type = bufferTypeOf(elementType, static_cast<unsigned>(sizes.size()));
    if (onDevice)
        return ctx.builder.create<gpu::AllocOp>(loc, type, /*asyncToken=*/mlir::Type(),
                                                /*asyncDependencies=*/ValueRange(),
                                                ValueRange(sizes), /*symbolOperands=*/ValueRange())
            .getMemref();
    return ctx.builder.create<memref::AllocOp>(loc, type, ValueRange(sizes));
}

void MLIRMatrixManager::free(Value buffer, bool onDevice, Location loc) {
    if (onDevice)
        ctx.builder.create<gpu::DeallocOp>(loc, /*asyncToken=*/mlir::Type(), ValueRange(), buffer);
    else
        ctx.builder.create<memref::DeallocOp>(loc, buffer);
}

Value MLIRMatrixManager::allocateBuffer(llvm::ArrayRef<Value> sizes, mlir::Type elementType,
                                        Location loc) {
    return allocateIn(sizes, elementType, ctx.onDevice, loc);
}

void MLIRMatrixManager::freeBuffer(Value buffer, Location loc) {
    free(buffer, ctx.onDevice, loc);
}

Value MLIRMatrixManager::allocateLike(Value buffer, bool onDevice, Location loc) {
    llvm::SmallVector<Value, 4> sizes;
    for (unsigned d = 0; d < rankOf(buffer); ++d)
        sizes.push_back(ctx.builder.create<memref::DimOp>(loc, buffer, static_cast<int64_t>(d)));
    return allocateIn(sizes, elementTypeOf(buffer), onDevice, loc);
}

Value MLIRMatrixManager::upload(Value hostBuffer, Location loc) {
    Value deviceBuffer = allocateLike(hostBuffer, /*onDevice=*/true, loc);
    ctx.builder.create<gpu::MemcpyOp>(loc, /*asyncToken=*/mlir::Type(), ValueRange(),
                                      deviceBuffer, hostBuffer);
    return deviceBuffer;
}

Value MLIRMatrixManager::download(Value deviceBuffer, Location loc) {
    Value hostBuffer = allocateLike(deviceBuffer, /*onDevice=*/false, loc);
    ctx.builder.create<gpu::MemcpyOp>(loc, /*asyncToken=*/mlir::Type(), ValueRange(),
                                      hostBuffer, deviceBuffer);
    return hostBuffer;
}

MLIRMatrixManager::Result MLIRMatrixManager::allocate(llvm::ArrayRef<Value> sizes,
                                                      mlir::Type elementType, Location loc) {
    Value buffer = allocateBuffer(sizes, elementType, loc);
    return {toTensor(buffer, /*writable=*/true, loc), buffer};
}

// Boyut sayısı değişken olduğu için hata mesajındaki sayılar (şekiller,
// indeksler) çalışma zamanına tek tek bildirilir; ardından çağrılan hata
// fonksiyonu onları biçimlendirip yazar.
void MLIRMatrixManager::report(int slot, llvm::ArrayRef<Value> indexValues, Location loc) {
    OpBuilder& b = ctx.builder;
    Value slotValue = b.create<arith::ConstantIntOp>(loc, slot, 64);
    for (Value value : indexValues) {
        Value asI64 = b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
        runtime.call("marlin_report_push", {slotValue, asI64}, loc);
    }
}

// Girdilerden en çok boyutlu olanı (yayınlama: bkz. Sema::checkMatrixBinary).
static Value widestOf(llvm::ArrayRef<Value> inputs) {
    Value widest = inputs[0];
    for (Value input : inputs)
        if (rankOf(input) > rankOf(widest)) widest = input;
    return widest;
}

// Girdinin eleman eşlemesi: sonucun son `rank` boyutu (yayınlanan girdi
// baştaki boyutlar boyunca tekrarlanır); aynı boyut sayısında özdeşlik.
static AffineMap broadcastMap(OpBuilder& b, unsigned resultRank, unsigned rank) {
    llvm::SmallVector<AffineExpr, 4> results;
    for (unsigned d = resultRank - rank; d < resultRank; ++d) results.push_back(b.getAffineDimExpr(d));
    return AffineMap::get(resultRank, 0, results, b.getContext());
}

// Bütün girdiler en çok boyutlu girdiyle aynı şekilde olmalı: az boyutlu
// girdinin boyutları onun SON boyutlarıyla aynı uzunlukta olmalı.
void MLIRMatrixManager::checkSameShape(llvm::ArrayRef<Value> inputs, int line, Location loc) {
    OpBuilder& b = ctx.builder;
    if (inputs.size() < 2) return;

    Value widest = widestOf(inputs);
    auto shape = shapeOf(widest, loc);
    for (Value other : inputs) {
        if (other == widest) continue;
        auto otherShape = shapeOf(other, loc);
        const size_t offset = shape.size() - otherShape.size();

        Value mismatch;
        for (size_t d = 0; d < otherShape.size(); ++d) {
            Value differs = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                                    shape[offset + d], otherShape[d]);
            mismatch = mismatch ? b.create<arith::OrIOp>(loc, mismatch, differs).getResult()
                                : differs;
        }
        runtime.ifThen(mismatch, loc, [&] {
            report(0, shape, loc);
            report(1, otherShape, loc);
            runtime.call("marlin_panic_shape", {b.create<arith::ConstantIntOp>(loc, line, 32)}, loc);
        });
    }
}

// ===========================================================================
// Oluşturma
// ===========================================================================

MLIRMatrixManager::Result MLIRMatrixManager::filled(llvm::ArrayRef<Value> sizes, Value value,
                                                    Location loc) {
    OpBuilder& b = ctx.builder;
    Result out = allocate(sizes, value.getType(), loc);

    mlir::Type resultTypes[] = {out.tensor.getType()};
    auto fill = b.create<linalg::FillOp>(loc, TypeRange(resultTypes), ValueRange(value),
                                         ValueRange(out.tensor));
    return {fill->getResult(0), out.buffer};
}

// ===========================================================================
// Eleman eleman işlemler
// ===========================================================================

//   %r = linalg.generic  ins(%a, %b, ... : tensor) outs(%yeni : tensor) {
//          ^(%ea, %eb, ..., %cikti):  yield body(%ea, %eb, ...)
//        }
//
// Bütün indeks eşlemeleri özdeşliktir ve bütün boyutlar "parallel"dir: her
// elemanın hesabı diğerlerinden bağımsızdır. Bu bilgi IR'de açıkça durduğu
// için işlem ileride paralel döngüye ya da GPU çekirdeğine çevrilebilir.
MLIRMatrixManager::Result MLIRMatrixManager::elementwise(llvm::ArrayRef<Value> inputs,
                                                         mlir::Type resultElementType, int line,
                                                         ElementFn body, Location loc) {
    OpBuilder& b = ctx.builder;
    const unsigned rank = rankOf(widestOf(inputs));
    checkSameShape(inputs, line, loc);

    Result out = allocate(shapeOf(widestOf(inputs), loc), resultElementType, loc);

    llvm::SmallVector<AffineMap, 4> maps;
    for (Value input : inputs) maps.push_back(broadcastMap(b, rank, rankOf(input)));
    maps.push_back(b.getMultiDimIdentityMap(rank));
    llvm::SmallVector<utils::IteratorType, 4> iterators(rank, utils::IteratorType::parallel);
    mlir::Type resultTypes[] = {out.tensor.getType()};

    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange(resultTypes), ValueRange(inputs), ValueRange(out.tensor), maps, iterators,
        [&](OpBuilder& nested, Location nestedLoc, ValueRange args) {
            // Son argüman çıktının eski değeridir; kullanılmaz.
            nested.create<linalg::YieldOp>(nestedLoc, body(args.drop_back()));
        });
    return {generic.getResult(0), out.buffer};
}

// `x = x * 0.5 + b` ya da `y = x * 0.5 + b` (y'nin eski değeri artık
// gerekmez): sonuç, değişkenin kendi belleğine yazılır. Her deyimde yeni bir
// matris ayırıp eskisini bırakmak, büyük matrislerde işlemin kendisinden
// pahalıdır: ayrılan her bellek sayfası ilk dokunuşta işletim sisteminden
// istenir (sayfa hatası) ve sıfırlanır.
//
//   %ayni = (target'ın şekli == sonucun şekli)
//   %out  = scf.if %ayni { target } else { yeni bellek }
//   linalg.generic ins(girdiler: memref) outs(%out: memref)
//   scf.if !%ayni { target'ı bırak }
//
// Neden doğru: her eleman yalnızca girdilerin AYNI konumdaki elemanlarından
// hesaplanır (bütün indeks eşlemeleri özdeş). Girdilerden biri target'ın
// kendisi olsa bile (x = x * 0.5 + b), bir elemana yazılmadan önce o konum
// okunmuştur ve başka hiçbir eleman o konumu okumaz. Eleman eleman olmayan
// alt ifadeler (matmul, transpose, çağrılar) planlanırken önceden ayrı
// belleklere hesaplanmıştır; skalerler (x[0, 0] dahil) de öyle.
//
// Bu işlem tensor değil bellek (memref) üzerinde kurulur: aynı belleği hem
// okuyan hem yazan bir tensor işlemi, bufferization'ın `restrict`
// varsayımını bozardı.
Value MLIRMatrixManager::elementwiseInto(llvm::ArrayRef<Value> inputs, Value target, int line,
                                         ElementFn body, Location loc) {
    OpBuilder& b = ctx.builder;
    const unsigned rank = rankOf(widestOf(inputs));
    checkSameShape(inputs, line, loc);
    auto sizes = shapeOf(widestOf(inputs), loc);

    Value same;
    for (unsigned d = 0; d < rank; ++d) {
        Value targetSize = b.create<memref::DimOp>(loc, target, static_cast<int64_t>(d));
        Value equal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, targetSize, sizes[d]);
        same = same ? b.create<arith::AndIOp>(loc, same, equal).getResult() : equal;
    }

    auto choose = b.create<scf::IfOp>(loc, TypeRange{target.getType()}, same,
                                      /*addThenBlock=*/true, /*addElseBlock=*/true);
    {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(choose.thenBlock());
        b.create<scf::YieldOp>(loc, target);
        b.setInsertionPointToStart(choose.elseBlock());
        b.create<scf::YieldOp>(loc, allocateBuffer(sizes, elementTypeOf(target), loc));
    }
    Value out = choose.getResult(0);

    llvm::SmallVector<Value, 4> buffers;
    for (Value input : inputs) buffers.push_back(toBuffer(input, loc));
    llvm::SmallVector<AffineMap, 4> maps;
    for (Value input : inputs) maps.push_back(broadcastMap(b, rank, rankOf(input)));
    maps.push_back(b.getMultiDimIdentityMap(rank));
    llvm::SmallVector<utils::IteratorType, 4> iterators(rank, utils::IteratorType::parallel);
    b.create<linalg::GenericOp>(
        loc, TypeRange(), ValueRange(buffers), ValueRange(out), maps, iterators,
        [&](OpBuilder& nested, Location nestedLoc, ValueRange args) {
            nested.create<linalg::YieldOp>(nestedLoc, body(args.drop_back()));
        });

    Value one = b.create<arith::ConstantIntOp>(loc, 1, 1);
    Value differs = b.create<arith::XOrIOp>(loc, same, one);
    auto release = b.create<scf::IfOp>(loc, differs, /*withElseRegion=*/false);
    {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(release.thenBlock());
        freeBuffer(target, loc);
    }
    return out;
}

// Toplam: çıktı sıfır boyutlu bir tensor'dur (tek değer) ve bütün boyutlar
// "reduction"dır. Biriktirici yığıtta durur; ara matris ayrılmaz.
Value MLIRMatrixManager::sum(llvm::ArrayRef<Value> inputs, mlir::Type elementType, int line,
                             ElementFn body, Location loc) {
    OpBuilder& b = ctx.builder;
    const unsigned rank = rankOf(inputs[0]);
    checkSameShape(inputs, line, loc);
    if (ctx.onDevice) return sumOnDevice(inputs, elementType, body, loc);

    Value accumulator = ctx.createEntryAlloca(loc, MemRefType::get({}, elementType));
    b.create<memref::StoreOp>(loc, zeroOf(elementType, loc), accumulator);
    Value accumulatorTensor = b.create<bufferization::ToTensorOp>(
        loc, RankedTensorType::get({}, elementType), accumulator,
        /*restrict=*/true, /*writable=*/true);

    llvm::SmallVector<AffineMap, 4> maps(inputs.size(), b.getMultiDimIdentityMap(rank));
    maps.push_back(AffineMap::get(/*dimCount=*/rank, /*symbolCount=*/0, &ctx.context)); // (...) -> ()
    llvm::SmallVector<utils::IteratorType, 4> iterators(rank, utils::IteratorType::reduction);
    mlir::Type resultTypes[] = {accumulatorTensor.getType()};

    const bool isFloat = isa<FloatType>(elementType);
    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange(resultTypes), ValueRange(inputs), ValueRange(accumulatorTensor), maps,
        iterators,
        [&](OpBuilder& nested, Location nestedLoc, ValueRange args) {
            Value element = body(args.drop_back());
            Value total = isFloat
                ? nested.create<arith::AddFOp>(nestedLoc, args.back(), element).getResult()
                : nested.create<arith::AddIOp>(nestedLoc, args.back(), element).getResult();
            nested.create<linalg::YieldOp>(nestedLoc, total);
        });
    return b.create<tensor::ExtractOp>(loc, generic.getResult(0), ValueRange());
}

// GPU'da toplam. Sonucu tek bir sayıya indirgemek kendiliğinden paralel
// değildir; bu yüzden iş ağaç biçiminde kademelere bölünür:
//
//   1. GPU: en çok kFirstStage iş parçacığı elemanları aralarında paylaşır
//      (t numaralı iş parçacığı t, t + W, t + 2W ... sıralı elemanları
//      toplar: komşu iş parçacıkları komşu elemanları okur) ve kendi ara
//      toplamını `partial[t]`ye yazar.
//   2. GPU: aynı yolla en çok kSecondStage iş parçacığı ara toplamları
//      toplar.
//   3. CPU: kalan en çok kSecondStage ara toplam kopyalanır ve toplanır.
//
// İlk kademenin iş parçacığı sayısı GPU'yu doldurmaya yetmeli: az iş
// parçacığı bellekten okumanın gecikmesini gizleyemez (RTX 4060'ta 8192 ile
// ~96 GB/s, 65536 ile bant genişliği sınırına yakın). İkinci kademe CPU'ya
// kopyalanan ve orada toplanan sayıyı küçük tutar.
//
// Elemanların toplanma sırası CPU'dakinden farklıdır; kayan noktalı sayılarda
// sonuç son basamaklarda farklı çıkabilir.
static constexpr int64_t kFirstStage = 65536;
static constexpr int64_t kSecondStage = 256;

Value MLIRMatrixManager::sumOnDevice(llvm::ArrayRef<Value> inputs, mlir::Type elementType,
                                     ElementFn body, Location loc) {
    OpBuilder& b = ctx.builder;
    const unsigned rank = rankOf(inputs[0]);
    const bool isFloat = isa<FloatType>(elementType);
    auto add = [&](Value lhs, Value rhs) -> Value {
        if (isFloat) return b.create<arith::AddFOp>(loc, lhs, rhs);
        return b.create<arith::AddIOp>(loc, lhs, rhs);
    };
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);

    // Bir kademe: `count` eleman en çok `limit` iş parçacığına paylaştırılır;
    // ara toplamlar GPU'da yeni bir tampona yazılır (boyutu `workers`).
    auto stage = [&](llvm::ArrayRef<Value> buffers, Value count, int64_t limit, ElementFn element,
                     Value& workers) -> Value {
        workers = b.create<arith::MinSIOp>(loc, count, b.create<arith::ConstantIndexOp>(loc, limit));
        workers = b.create<arith::MaxSIOp>(loc, workers, one); // boş matriste de bir ara toplam (0)
        Value sizes[] = {workers};
        Value partial = allocateIn(sizes, elementType, /*onDevice=*/true, loc);
        b.create<scf::ParallelOp>(
            loc, ValueRange(zero), ValueRange(workers), ValueRange(one),
            [&](OpBuilder&, Location, ValueRange workerIds) {
                Value worker = workerIds[0];
                auto loop = b.create<scf::ForOp>(
                    loc, worker, count, workers, ValueRange(zeroOf(elementType, loc)),
                    [&](OpBuilder&, Location, Value index, ValueRange total) {
                        llvm::SmallVector<Value, 4> elements;
                        for (Value buffer : buffers)
                            elements.push_back(b.create<memref::LoadOp>(loc, buffer, ValueRange(index)));
                        b.create<scf::YieldOp>(loc, add(total[0], element(elements)));
                    });
                b.create<memref::StoreOp>(loc, loop.getResult(0), partial, ValueRange(worker));
            });
        return partial;
    };

    // Toplamda elemanın konumu önemsizdir: girdiler tek boyutlu görülür.
    llvm::SmallVector<Value, 4> flat;
    for (Value input : inputs) {
        Value buffer = toBuffer(input, loc);
        if (rank > 1) {
            ReassociationIndices allDimensions;
            for (unsigned d = 0; d < rank; ++d) allDimensions.push_back(d);
            buffer = b.create<memref::CollapseShapeOp>(
                loc, buffer, llvm::ArrayRef<ReassociationIndices>(allDimensions));
        }
        flat.push_back(buffer);
    }

    Value count = b.create<memref::DimOp>(loc, flat[0], zero);
    Value firstWorkers, workers;
    Value first = stage(flat, count, kFirstStage, body, firstWorkers);
    auto identity = [](ValueRange elements) -> Value { return elements[0]; };
    Value partial = stage({first}, firstWorkers, kSecondStage, identity, workers);
    free(first, /*onDevice=*/true, loc);

    Value hostPartial = download(partial, loc);
    free(partial, /*onDevice=*/true, loc);
    auto total = b.create<scf::ForOp>(
        loc, zero, workers, one, ValueRange(zeroOf(elementType, loc)),
        [&](OpBuilder&, Location, Value index, ValueRange sum) {
            Value part = b.create<memref::LoadOp>(loc, hostPartial, ValueRange(index));
            b.create<scf::YieldOp>(loc, add(sum[0], part));
        });
    free(hostPartial, /*onDevice=*/false, loc);
    return total.getResult(0);
}

// ===========================================================================
// Matris çarpımı ve devrik (iki boyut)
// ===========================================================================

// linalg.matmul sonucu çıktının üzerine EKLER; bu yüzden çıktı önce
// sıfırlanır. İşlemin "matris çarpımı" olduğu IR'de adıyla durur.
MLIRMatrixManager::Result MLIRMatrixManager::matmul(Value lhs, Value rhs, int line, Location loc) {
    OpBuilder& b = ctx.builder;

    // (r x k) * (k x c): soldakinin sütun sayısı sağdakinin satır sayısına eşit olmalı.
    auto lhsShape = shapeOf(lhs, loc);
    auto rhsShape = shapeOf(rhs, loc);
    Value mismatch = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                             lhsShape[1], rhsShape[0]);
    runtime.ifThen(mismatch, loc, [&] {
        report(0, lhsShape, loc);
        report(1, rhsShape, loc);
        runtime.call("marlin_panic_matmul", {b.create<arith::ConstantIntOp>(loc, line, 32)}, loc);
    });

    mlir::Type elementType = elementTypeOf(lhs);
    Value sizes[] = {lhsShape[0], rhsShape[1]};
    Result out = filled(sizes, zeroOf(elementType, loc), loc);

    Value inputs[] = {lhs, rhs};
    mlir::Type resultTypes[] = {out.tensor.getType()};
    auto product = b.create<linalg::MatmulOp>(loc, TypeRange(resultTypes), ValueRange(inputs),
                                              ValueRange(out.tensor));
    return {product->getResult(0), out.buffer};
}

//   çıktı[i, j] = girdi[j, i]
MLIRMatrixManager::Result MLIRMatrixManager::transpose(Value input, Location loc) {
    OpBuilder& b = ctx.builder;
    Value sizes[] = {dim(input, 1, loc), dim(input, 0, loc)};
    Result out = allocate(sizes, elementTypeOf(input), loc);

    const unsigned swapped[] = {1, 0};
    AffineMap maps[] = {AffineMap::getPermutationMap(llvm::ArrayRef<unsigned>(swapped), &ctx.context),
                        b.getMultiDimIdentityMap(2)};
    llvm::SmallVector<utils::IteratorType, 2> iterators(2, utils::IteratorType::parallel);
    mlir::Type resultTypes[] = {out.tensor.getType()};

    auto generic = b.create<linalg::GenericOp>(
        loc, TypeRange(resultTypes), ValueRange(input), ValueRange(out.tensor), maps, iterators,
        [](OpBuilder& nested, Location nestedLoc, ValueRange args) {
            nested.create<linalg::YieldOp>(nestedLoc, args[0]);
        });
    return {generic.getResult(0), out.buffer};
}

// ===========================================================================
// Eleman erişimi
// ===========================================================================

// Her boyutta indeks < uzunluk olmalı. İşaretsiz karşılaştırılır; negatif
// indeks de böylece yakalanır.
void MLIRMatrixManager::checkIndex(Value buffer, llvm::ArrayRef<Value> indices, int line,
                                   Location loc) {
    OpBuilder& b = ctx.builder;
    // GPU'da çalışan kod hata mesajı yazıp programı durduramaz; orada indeks
    // denetlenmez.
    if (ctx.inKernel) return;

    llvm::SmallVector<Value, 4> sizes;
    Value outOfBounds;
    for (size_t d = 0; d < indices.size(); ++d) {
        sizes.push_back(b.create<memref::DimOp>(loc, buffer, static_cast<int64_t>(d)));
        Value out = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, indices[d], sizes[d]);
        outOfBounds = outOfBounds ? b.create<arith::OrIOp>(loc, outOfBounds, out).getResult() : out;
    }
    runtime.ifThen(outOfBounds, loc, [&] {
        report(0, indices, loc);
        report(1, sizes, loc);
        runtime.call("marlin_panic_matrix_index",
                     {b.create<arith::ConstantIntOp>(loc, line, 32)}, loc);
    });
}

Value MLIRMatrixManager::loadElement(Value buffer, llvm::ArrayRef<Value> indices, int line,
                                     Location loc) {
    checkIndex(buffer, indices, line, loc);
    return ctx.builder.create<memref::LoadOp>(loc, buffer, ValueRange(indices));
}

void MLIRMatrixManager::storeElement(Value buffer, llvm::ArrayRef<Value> indices, Value value,
                                     int line, Location loc) {
    checkIndex(buffer, indices, line, loc);
    ctx.builder.create<memref::StoreOp>(loc, value, buffer, ValueRange(indices));
}

void MLIRMatrixManager::accumulateElement(Value buffer, llvm::ArrayRef<Value> indices, Value value,
                                          arith::AtomicRMWKind kind, int line, Location loc) {
    checkIndex(buffer, indices, line, loc);
    ctx.builder.create<memref::AtomicRMWOp>(loc, kind, value, buffer, ValueRange(indices));
}

// ===========================================================================
// İndirgemeler (sum / min / max / mean / argmin / argmax)
//
// Girdi tek boyutlu görülür ve [dış, L, iç] olarak indekslenir: L indirgenen
// boyutun uzunluğu, dış ondan önceki, iç sonraki boyutların çarpımı (bütün
// elemanların indirgemesinde dış = iç = 1). Çıktının p = (o, i) elemanı
// girdi[o, 0..L, i] elemanlarının birleşimidir. İki adımda hesaplanır:
//
//   1. scf.parallel (c, p):  ara[c, p] = birleşim(girdi[o, l, i]), l: c. parça
//                            (C: parça sayısı)
//   2. scf.parallel (p):     çıktı[p] = birleşim(ara[0, p], ..., ara[C-1, p])
//
// C yalnızca şekle bağlıdır: çıktı az elemanlıysa (1M x 4 matriste sütun
// toplamları, bütün elemanların toplamı) indirgenen boyut parçalara bölünür ve
// iş yine bütün çekirdeklere / GPU iş parçacıklarına yayılır; çıktı çok
// elemanlıysa C = 1 ve her çıktı elemanı tek bir iş parçacığında hesaplanır.
// GPU'da c. parça aralıklı elemanlardır (l = c, c + C, ...): bir warp'taki
// komşu iş parçacıkları komşu adresleri okur, bellek okumaları birleşir. CPU'da
// bitişik bir aralıktır (l = c * P .. (c + 1) * P): aralıklı okumada her
// önbellek satırını birçok görev ayrı ayrı çekerdi (1M x 4 matriste 12 kat
// yavaş).
//
// Atomik işlem yoktur: birleşme sırası sabittir ve sonuç her çalıştırmada
// aynıdır (GPU'da da); Vulkan'da da çalışır. argmin / argmax eşitlikte en
// küçük indeksi verir; boş boyutta -1. Boş boyutun toplamı 0, en küçüğü
// +sonsuz (tamsayıda tipin en büyük değeri), en büyüğü -sonsuz (en küçük
// değer), ortalaması NaN'dır.
// ===========================================================================

static constexpr int64_t kReduceWorkersCpu = 1024;
static constexpr int64_t kReduceWorkersGpu = 65536;

static Value collapseToVector(OpBuilder& b, Location loc, Value buffer) {
    const unsigned rank = rankOf(buffer);
    if (rank == 1) return buffer;
    ReassociationIndices all;
    for (unsigned d = 0; d < rank; ++d) all.push_back(d);
    return b.create<memref::CollapseShapeOp>(loc, buffer, llvm::ArrayRef<ReassociationIndices>(all));
}

void MLIRMatrixManager::reduceFlat(Value flat, Value outer, Value length, Value inner, Value out,
                                   Reduction kind, bool isUnsigned, Location loc) {
    OpBuilder& b = ctx.builder;
    const bool isArg = kind == Reduction::ArgMin || kind == Reduction::ArgMax;
    mlir::Type inType = elementTypeOf(flat);
    mlir::Type accType = isArg ? inType : elementTypeOf(out);
    const bool inFloat = isa<FloatType>(inType);
    const bool accFloat = isa<FloatType>(accType);

    arith::AtomicRMWKind rmw = arith::AtomicRMWKind::addi;
    switch (kind) {
        case Reduction::Sum: case Reduction::Mean:
            rmw = accFloat ? arith::AtomicRMWKind::addf : arith::AtomicRMWKind::addi;
            break;
        case Reduction::Min: case Reduction::ArgMin:
            rmw = accFloat ? arith::AtomicRMWKind::minimumf
                           : isUnsigned ? arith::AtomicRMWKind::minu : arith::AtomicRMWKind::mins;
            break;
        case Reduction::Max: case Reduction::ArgMax:
            rmw = accFloat ? arith::AtomicRMWKind::maximumf
                           : isUnsigned ? arith::AtomicRMWKind::maxu : arith::AtomicRMWKind::maxs;
            break;
    }
    // Girdi elemanı biriktiricinin tipine (yalnızca mean: tamsayı → ondalıklı).
    auto convert = [&](Value v) -> Value {
        if (inType == accType) return v;
        if (!inFloat) return isUnsigned ? b.create<arith::UIToFPOp>(loc, accType, v).getResult()
                                        : b.create<arith::SIToFPOp>(loc, accType, v).getResult();
        return b.create<arith::ExtFOp>(loc, accType, v);
    };
    // argmin: v < en iyi, argmax: v > en iyi.
    auto better = [&](Value v, Value best) -> Value {
        const bool less = kind == Reduction::ArgMin;
        if (inFloat)
            return b.create<arith::CmpFOp>(loc, less ? arith::CmpFPredicate::OLT : arith::CmpFPredicate::OGT,
                                           v, best);
        arith::CmpIPredicate predicate =
            less ? (isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt)
                 : (isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt);
        return b.create<arith::CmpIOp>(loc, predicate, v, best);
    };

    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    mlir::Type i64 = b.getI64Type();
    Value minusOne = b.create<arith::ConstantIntOp>(loc, -1, 64);
    Value count = b.create<arith::MulIOp>(loc, outer, inner);
    Value workers = b.create<arith::ConstantIndexOp>(loc, ctx.onDevice ? kReduceWorkersGpu : kReduceWorkersCpu);
    Value chunks = b.create<arith::DivUIOp>(loc, workers, b.create<arith::MaxUIOp>(loc, count, one));
    chunks = b.create<arith::MinUIOp>(loc, chunks, length);
    chunks = b.create<arith::MaxUIOp>(loc, chunks, one);
    Value partialSize[] = {b.create<arith::MulIOp>(loc, chunks, count)};
    // c. parçanın yinelemesi: GPU'da c, c + C, ...; CPU'da [c * P, (c + 1) * P).
    Value piece = b.create<arith::CeilDivUIOp>(loc, length, chunks);
    auto chunkRange = [&](Value c, Value& first, Value& last, Value& step) {
        if (ctx.onDevice) {
            first = c, last = length, step = chunks;
            return;
        }
        first = b.create<arith::MinUIOp>(loc, b.create<arith::MulIOp>(loc, c, piece), length);
        last = b.create<arith::MinUIOp>(loc, b.create<arith::AddIOp>(loc, first, piece), length);
        step = one;
    };
    // Tek parçada (C = 1) sum / min / max ara sonucu doğrudan çıktıya yazar;
    // ikinci adım ve ara bellek gerekmez.
    const bool direct = !isArg && kind != Reduction::Mean;
    Value single = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, chunks, one);
    Value partial;
    if (direct) {
        auto choose = b.create<scf::IfOp>(loc, TypeRange{out.getType()}, single, true, true);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(choose.thenBlock());
        b.create<scf::YieldOp>(loc, out);
        b.setInsertionPointToStart(choose.elseBlock());
        b.create<scf::YieldOp>(loc, allocateIn(partialSize, accType, ctx.onDevice, loc));
        partial = choose.getResult(0);
    } else {
        partial = allocateIn(partialSize, accType, ctx.onDevice, loc);
    }
    Value partialIndex = isArg ? allocateIn(partialSize, i64, ctx.onDevice, loc) : Value();

    // 1. Parçalar
    Value lowers[] = {zero, zero}, uppers[] = {chunks, count}, steps[] = {one, one};
    b.create<scf::ParallelOp>(
        loc, ValueRange(lowers), ValueRange(uppers), ValueRange(steps),
        [&](OpBuilder&, Location, ValueRange ivs) {
            Value c = ivs[0], p = ivs[1];
            Value o = b.create<arith::DivUIOp>(loc, p, inner);
            Value i = b.create<arith::RemUIOp>(loc, p, inner);
            Value base = b.create<arith::AddIOp>(
                loc, b.create<arith::MulIOp>(loc, b.create<arith::MulIOp>(loc, o, length), inner), i);
            Value at = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, c, count), p);
            auto element = [&](Value l) {
                Value position = b.create<arith::AddIOp>(loc, base, b.create<arith::MulIOp>(loc, l, inner));
                return b.create<memref::LoadOp>(loc, flat, ValueRange(position)).getResult();
            };
            Value first, last, step;
            chunkRange(c, first, last, step);
            if (!isArg) {
                Value init = arith::getIdentityValue(rmw, accType, b, loc);
                auto loop = b.create<scf::ForOp>(
                    loc, first, last, step, ValueRange(init),
                    [&](OpBuilder&, Location, Value l, ValueRange acc) {
                        b.create<scf::YieldOp>(loc, arith::getReductionOp(rmw, b, loc, acc[0], convert(element(l))));
                    });
                b.create<memref::StoreOp>(loc, loop.getResult(0), partial, ValueRange(at));
                return;
            }
            Value inits[] = {zeroOf(inType, loc), minusOne};
            auto loop = b.create<scf::ForOp>(
                loc, first, last, step, ValueRange(inits),
                [&](OpBuilder&, Location, Value l, ValueRange acc) {
                    Value v = element(l);
                    Value none = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, acc[1], b.create<arith::ConstantIntOp>(loc, 0, 64));
                    Value take = b.create<arith::OrIOp>(loc, none, better(v, acc[0]));
                    Value index = b.create<arith::IndexCastOp>(loc, i64, l);
                    Value results[] = {b.create<arith::SelectOp>(loc, take, v, acc[0]),
                                       b.create<arith::SelectOp>(loc, take, index, acc[1])};
                    b.create<scf::YieldOp>(loc, ValueRange(results));
                });
            b.create<memref::StoreOp>(loc, loop.getResult(0), partial, ValueRange(at));
            b.create<memref::StoreOp>(loc, loop.getResult(1), partialIndex, ValueRange(at));
        });

    // 2. Parçaların birleşmesi (sırayla)
    scf::IfOp ifSeveral;
    if (direct) {
        Value several = b.create<arith::XOrIOp>(loc, single, b.create<arith::ConstantIntOp>(loc, 1, 1));
        ifSeveral = b.create<scf::IfOp>(loc, several, /*withElseRegion=*/false);
        b.setInsertionPointToStart(ifSeveral.thenBlock());
    }
    b.create<scf::ParallelOp>(
        loc, ValueRange(zero), ValueRange(count), ValueRange(one),
        [&](OpBuilder&, Location, ValueRange ivs) {
            Value p = ivs[0];
            auto partAt = [&](Value c) {
                return b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, c, count), p).getResult();
            };
            if (!isArg) {
                Value init = arith::getIdentityValue(rmw, accType, b, loc);
                auto loop = b.create<scf::ForOp>(
                    loc, zero, chunks, one, ValueRange(init),
                    [&](OpBuilder&, Location, Value c, ValueRange acc) {
                        Value part = b.create<memref::LoadOp>(loc, partial, ValueRange(partAt(c)));
                        b.create<scf::YieldOp>(loc, arith::getReductionOp(rmw, b, loc, acc[0], part));
                    });
                Value result = loop.getResult(0);
                if (kind == Reduction::Mean) {
                    Value n = b.create<arith::UIToFPOp>(loc, accType, b.create<arith::IndexCastOp>(loc, i64, length));
                    result = b.create<arith::DivFOp>(loc, result, n);
                }
                b.create<memref::StoreOp>(loc, result, out, ValueRange(p));
                return;
            }
            Value inits[] = {zeroOf(inType, loc), minusOne};
            auto loop = b.create<scf::ForOp>(
                loc, zero, chunks, one, ValueRange(inits),
                [&](OpBuilder&, Location, Value c, ValueRange acc) {
                    Value v = b.create<memref::LoadOp>(loc, partial, ValueRange(partAt(c)));
                    Value index = b.create<memref::LoadOp>(loc, partialIndex, ValueRange(partAt(c)));
                    Value zero64 = b.create<arith::ConstantIntOp>(loc, 0, 64);
                    Value has = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, index, zero64);
                    Value none = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, acc[1], zero64);
                    Value equal = inFloat
                        ? b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, v, acc[0]).getResult()
                        : b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, v, acc[0]).getResult();
                    Value earlier = b.create<arith::AndIOp>(
                        loc, equal, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, index, acc[1]));
                    Value wins = b.create<arith::OrIOp>(loc, b.create<arith::OrIOp>(loc, none, better(v, acc[0])), earlier);
                    Value take = b.create<arith::AndIOp>(loc, has, wins);
                    Value results[] = {b.create<arith::SelectOp>(loc, take, v, acc[0]),
                                       b.create<arith::SelectOp>(loc, take, index, acc[1])};
                    b.create<scf::YieldOp>(loc, ValueRange(results));
                });
            b.create<memref::StoreOp>(loc, loop.getResult(1), out, ValueRange(p));
        });

    free(partial, ctx.onDevice, loc); // direct: yalnızca ayrıldıysa (ifSeveral içinde)
    if (ifSeveral) b.setInsertionPointAfter(ifSeveral);
    if (partialIndex) free(partialIndex, ctx.onDevice, loc);
}

MLIRMatrixManager::Result MLIRMatrixManager::reduceAxis(Value input, unsigned axis, Reduction kind,
                                                        bool isUnsigned, mlir::Type resultType,
                                                        Location loc) {
    OpBuilder& b = ctx.builder;
    auto sizes = shapeOf(input, loc);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value outer = one, inner = one;
    llvm::SmallVector<Value, 4> outSizes;
    for (unsigned d = 0; d < sizes.size(); ++d) {
        if (d < axis) outer = b.create<arith::MulIOp>(loc, outer, sizes[d]);
        if (d > axis) inner = b.create<arith::MulIOp>(loc, inner, sizes[d]);
        if (d != axis) outSizes.push_back(sizes[d]);
    }
    Value buffer = allocateBuffer(outSizes, resultType, loc);
    reduceFlat(collapseToVector(b, loc, toBuffer(input, loc)), outer, sizes[axis], inner,
               collapseToVector(b, loc, buffer), kind, isUnsigned, loc);
    return {toTensor(buffer, /*writable=*/false, loc), buffer};
}

Value MLIRMatrixManager::reduceAll(Value input, Reduction kind, bool isUnsigned, mlir::Type resultType,
                                   Location loc) {
    OpBuilder& b = ctx.builder;
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value flat = collapseToVector(b, loc, toBuffer(input, loc));
    Value length = b.create<memref::DimOp>(loc, flat, zero);
    Value sizes[] = {one};
    Value out = allocateIn(sizes, resultType, ctx.onDevice, loc);
    reduceFlat(flat, one, length, one, out, kind, isUnsigned, loc);
    if (ctx.onDevice) {
        Value host = download(out, loc);
        free(out, /*onDevice=*/true, loc);
        out = host;
    }
    Value result = b.create<memref::LoadOp>(loc, out, ValueRange(zero));
    free(out, /*onDevice=*/false, loc);
    return result;
}

// ===========================================================================
// Şekil değiştirme
// ===========================================================================

// Elemanlar satır sırasıyla, yeni şekilli yeni bir belleğe kopyalanır.
// Eleman sayıları farklıysa program hata mesajıyla durur.
MLIRMatrixManager::Result MLIRMatrixManager::reshape(Value input, llvm::ArrayRef<Value> sizes, int line,
                                                     Location loc) {
    OpBuilder& b = ctx.builder;
    auto oldSizes = shapeOf(input, loc);
    Value oldCount = b.create<arith::ConstantIndexOp>(loc, 1);
    for (Value size : oldSizes) oldCount = b.create<arith::MulIOp>(loc, oldCount, size);
    Value newCount = b.create<arith::ConstantIndexOp>(loc, 1);
    for (Value size : sizes) newCount = b.create<arith::MulIOp>(loc, newCount, size);
    Value mismatch = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, oldCount, newCount);
    runtime.ifThen(mismatch, loc, [&] {
        report(0, oldSizes, loc);
        report(1, sizes, loc);
        runtime.call("marlin_panic_reshape", {b.create<arith::ConstantIntOp>(loc, line, 32)}, loc);
    });

    Value buffer = allocateBuffer(sizes, elementTypeOf(input), loc);
    Value from = collapseToVector(b, loc, toBuffer(input, loc));
    Value to = collapseToVector(b, loc, buffer);
    AffineMap maps[] = {b.getMultiDimIdentityMap(1), b.getMultiDimIdentityMap(1)};
    utils::IteratorType iterators[] = {utils::IteratorType::parallel};
    b.create<linalg::GenericOp>(
        loc, TypeRange(), ValueRange(from), ValueRange(to), maps, iterators,
        [](OpBuilder& nested, Location nestedLoc, ValueRange args) {
            nested.create<linalg::YieldOp>(nestedLoc, args[0]);
        });
    return {toTensor(buffer, /*writable=*/false, loc), buffer};
}

// ===========================================================================
// Dilim
// ===========================================================================

// Sonucun her elemanı kaynaktan okunur (linalg.generic, eleman indeksiyle):
//   sonuç[i0, i1, ...] = girdi[start_0 + i0, j, start_2 + i1, ...]
// CPU'da sıralı döngü, @GPU fonksiyonda GPU çekirdeği olur.
MLIRMatrixManager::Result MLIRMatrixManager::slice(Value input, llvm::ArrayRef<Value> starts,
                                                   llvm::ArrayRef<Value> ends, llvm::ArrayRef<bool> ranges,
                                                   int line, Location loc) {
    OpBuilder& b = ctx.builder;
    auto sizes = shapeOf(input, loc);
    // 0 <= start <= end <= uzunluk (tek indekste start < uzunluk: end = start + 1).
    Value outside;
    for (size_t d = 0; d < sizes.size(); ++d) {
        Value bad = b.create<arith::OrIOp>(
            loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, starts[d], ends[d]),
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, ends[d], sizes[d]));
        outside = outside ? b.create<arith::OrIOp>(loc, outside, bad).getResult() : bad;
    }
    runtime.ifThen(outside, loc, [&] {
        llvm::SmallVector<Value, 8> bounds;
        for (size_t d = 0; d < sizes.size(); ++d) {
            bounds.push_back(starts[d]);
            bounds.push_back(ends[d]);
        }
        report(0, bounds, loc);
        report(1, sizes, loc);
        runtime.call("marlin_panic_slice", {b.create<arith::ConstantIntOp>(loc, line, 32)}, loc);
    });

    llvm::SmallVector<Value, 4> outSizes;
    for (size_t d = 0; d < sizes.size(); ++d)
        if (ranges[d]) outSizes.push_back(b.create<arith::SubIOp>(loc, ends[d], starts[d]));
    Value buffer = allocateBuffer(outSizes, elementTypeOf(input), loc);
    Value source = toBuffer(input, loc);

    const unsigned rank = static_cast<unsigned>(outSizes.size());
    AffineMap maps[] = {b.getMultiDimIdentityMap(rank)};
    llvm::SmallVector<utils::IteratorType, 4> iterators(rank, utils::IteratorType::parallel);
    b.create<linalg::GenericOp>(
        loc, TypeRange(), ValueRange(), ValueRange(buffer), maps, iterators,
        [&](OpBuilder& nested, Location nestedLoc, ValueRange) {
            llvm::SmallVector<Value, 4> at;
            unsigned out = 0;
            for (size_t d = 0; d < sizes.size(); ++d) {
                if (!ranges[d]) {
                    at.push_back(starts[d]);
                    continue;
                }
                Value i = nested.create<linalg::IndexOp>(nestedLoc, out++);
                at.push_back(nested.create<arith::AddIOp>(nestedLoc, starts[d], i));
            }
            nested.create<linalg::YieldOp>(nestedLoc,
                                           nested.create<memref::LoadOp>(nestedLoc, source, ValueRange(at)).getResult());
        });
    return {toTensor(buffer, /*writable=*/false, loc), buffer};
}
