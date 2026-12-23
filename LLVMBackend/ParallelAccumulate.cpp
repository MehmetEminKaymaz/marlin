#include "ParallelAccumulate.h"

#include "../MLIRBackend/CodegenContext.h" // kGpuFunctionAttr

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>

using namespace mlir;

namespace {

// Parça sayısının üst sınırı. Çekirdek sayısından birkaç kat fazla: iş
// parçacıkları arasında yük dengelenebilsin.
constexpr int64_t kMaxChunks = 256;
// Bundan büyük hedefler döngüden sonra paralel birleştirilir.
constexpr int64_t kParallelMergeElements = 16384;
// Önbellek satırı (bayt): parça kopyaları bu sınırda başlar.
constexpr int64_t kCacheLine = 64;

// Döngünün birikim yaptığı bir bellek (döngünün dışında tanımlı).
struct Target {
    arith::AtomicRMWKind kind;
    Type elementType;
    SmallVector<Value, 4> sizes; // her boyutun uzunluğu (index); döngüden önce hesaplanır
    Value count;                 // eleman sayısı (boyutsuz yuva: 1)
    Value stride;                // bir parçanın kopyasının yeri: count, 64 baytın katına tamamlanmış
    Value copies;                // parça kopyaları: memref<?xT>, parça c'ninki [c*stride, c*stride+count)
    SmallVector<memref::AtomicRMWOp, 4> updates;
};

class ParallelAccumulatePass
    : public PassWrapper<ParallelAccumulatePass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParallelAccumulatePass)

    StringRef getArgument() const final { return "marlin-parallel-accumulate"; }
    StringRef getDescription() const final {
        return "paralel dongudeki birikimleri parcalara ozel kopyalara cevirir (CPU)";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect>();
    }

    void runOnOperation() override {
        // Dıştakiler önce: bir birikim, hedefinin dışında kaldığı en dıştaki
        // paralel döngüde ele alınır.
        llvm::SmallVector<scf::ParallelOp, 8> loops;
        getOperation().walk<WalkOrder::PreOrder>([&](Operation* op) {
            if (auto function = dyn_cast<FunctionOpInterface>(op);
                function && function->hasAttr(kGpuFunctionAttr))
                return WalkResult::skip();
            if (auto loop = dyn_cast<scf::ParallelOp>(op)) loops.push_back(loop);
            return WalkResult::advance();
        });

        for (scf::ParallelOp loop : loops) {
            llvm::MapVector<Value, Target> targets;
            llvm::DenseMap<Value, Value> hoisted; // hücre → döngüden önce okunan verisi
            bool mixed = false;
            loop.walk([&](memref::AtomicRMWOp update) {
                if (handled.contains(update)) return;
                Value memref = targetOutside(loop, update.getMemref(), hoisted);
                if (!memref) return; // döngüye özel bellek
                update.getMemrefMutable().assign(memref);
                handled.insert(update);
                auto [it, inserted] = targets.insert({memref, Target{update.getKind(), update.getType()}});
                if (!inserted && it->second.kind != update.getKind()) mixed = true;
                it->second.updates.push_back(update);
            });
            if (targets.empty()) continue;
            if (mixed) {
                loop.emitError("ayni bellege farkli birikim islemleri");
                return signalPassFailure();
            }
            if (failed(privatize(loop, targets))) return signalPassFailure();
        }
    }

private:
    static Value targetOutside(scf::ParallelOp loop, Value memref, llvm::DenseMap<Value, Value>& hoisted);
    LogicalResult privatize(scf::ParallelOp loop, llvm::MapVector<Value, Target>& targets);
    // Ele alınmış birikimler (kopyalara yapılan atomik işlemler dahil).
    llvm::DenseSet<Operation*> handled;
};

// Birikimin belleği döngünün dışında mı? Liste ve matris değişkenlerinin
// verisi her kullanımda yuvadan okunur (liste: değişkenin yuvası → hücre →
// veri):
//
//   %hucre = memref.load %yuva[]          (döngünün içinde)
//   %veri = memref.load %hucre[]
//   memref.atomic_rmw addi %e, %veri[%j]
//
// Zincirin başı döngünün dışındaysa ve döngüde zincirin hiçbir halkasına
// yazılmıyorsa veri her yinelemede aynıdır (Sema paralel döngüde listenin
// büyütülmesini ve değişkenin yeniden atanmasını yasaklar). Okumalar döngüden
// önceye kopyalanır; hedef sonuncusudur. Döngünün dışındaki bellek değilse
// boş döner.
Value ParallelAccumulatePass::targetOutside(scf::ParallelOp loop, Value memref,
                                            llvm::DenseMap<Value, Value>& hoisted) {
    Region& body = loop.getRegion();
    if (!body.isAncestor(memref.getParentRegion())) return memref;
    auto load = memref.getDefiningOp<memref::LoadOp>();
    if (!load || !load.getIndices().empty()) return {};
    Value cell = load.getMemref();
    // Döngüde bu halkaya yazan (ya da başka biçimde kullanan) varsa olmaz.
    for (Operation* user : cell.getUsers())
        if (loop->isAncestor(user) && !isa<memref::LoadOp>(user)) return {};
    Value outside = targetOutside(loop, cell, hoisted);
    if (!outside) return {};
    if (auto it = hoisted.find(outside); it != hoisted.end()) return it->second;
    OpBuilder b(loop);
    Value data = b.create<memref::LoadOp>(load.getLoc(), outside);
    hoisted[outside] = data;
    return data;
}

// (i0, i1, ...) → satır sırasıyla tek sıra numarası.
Value linearize(OpBuilder& b, Location loc, ValueRange indices, ArrayRef<Value> sizes) {
    Value linear = b.create<arith::ConstantIndexOp>(loc, 0);
    for (auto [index, size] : llvm::zip(indices, sizes))
        linear = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, linear, size), index);
    return linear;
}

LogicalResult ParallelAccumulatePass::privatize(scf::ParallelOp loop,
                                                llvm::MapVector<Value, Target>& targets) {
    if (loop.getNumLoops() != 1 || loop.getNumReductions() != 0)
        return loop.emitError("birikimli paralel dongu tek boyutlu ve sonucsuz olmali");
    for (auto& [memref, target] : targets)
        for (memref::AtomicRMWOp update : target.updates)
            if (!update.getResult().use_empty())
                return update.emitError("birikimin sonucu kullanilmamali");

    Location loc = loop.getLoc();
    OpBuilder b(loop);
    auto constant = [&](int64_t value) -> Value { return b.create<arith::ConstantIndexOp>(loc, value); };
    Value zero = constant(0), one = constant(1);
    Value lowerBound = loop.getLowerBound()[0];
    Value step = loop.getStep()[0];

    // Yineleme sayısı.
    Value range = b.create<arith::SubIOp>(loc, loop.getUpperBound()[0], lowerBound);
    Value iterations = b.create<arith::MaxSIOp>(loc, b.create<arith::CeilDivSIOp>(loc, range, step), zero);

    // Hedeflerin boyutları ve toplam eleman sayısı.
    Value totalElements = zero;
    for (auto& [memref, target] : targets) {
        auto type = cast<MemRefType>(memref.getType());
        target.count = one;
        for (int64_t d = 0; d < type.getRank(); ++d) {
            Value size = type.isDynamicDim(d) ? b.create<memref::DimOp>(loc, memref, d).getResult()
                                              : constant(type.getDimSize(d));
            target.sizes.push_back(size);
            target.count = b.create<arith::MulIOp>(loc, target.count, size);
        }
        totalElements = b.create<arith::AddIOp>(loc, totalElements, target.count);
    }

    // Parça sayısı: min(256, n, max(1, n / S)); parça boyu yukarı yuvarlanır,
    // sondaki boş parçalar atılır.
    Value perElement = b.create<arith::MaxUIOp>(
        loc, b.create<arith::DivUIOp>(loc, iterations, b.create<arith::MaxUIOp>(loc, totalElements, one)), one);
    Value chunks = b.create<arith::MinUIOp>(
        loc, b.create<arith::MinUIOp>(loc, constant(kMaxChunks), iterations), perElement);
    Value chunkSize = b.create<arith::MaxUIOp>(
        loc, b.create<arith::CeilDivUIOp>(loc, iterations, b.create<arith::MaxUIOp>(loc, chunks, one)), one);
    chunks = b.create<arith::CeilDivUIOp>(loc, iterations, chunkSize);

    // Her parçanın kopyası ayrı önbellek satırlarında: yer 64 baytın katı,
    // bellek 64 bayt hizalı. Aksi halde komşu parçalar (aynı anda başka iş
    // parçacıklarında çalışırlar) aynı satıra yazar ve satır çekirdekler
    // arasında gidip gelir (false sharing; kmeans_par'ın güncelleme adımı
    // tek parçalık bloklarla %30 yavaşlıyordu).
    for (auto& [memref, target] : targets) {
        const int64_t bytes = std::max<int64_t>(1, target.elementType.getIntOrFloatBitWidth() / 8);
        Value perLine = constant(std::max<int64_t>(1, kCacheLine / bytes));
        target.stride = b.create<arith::MulIOp>(
            loc, b.create<arith::CeilDivUIOp>(loc, target.count, perLine), perLine);
        auto copiesType = MemRefType::get({ShapedType::kDynamic}, target.elementType);
        target.copies = b.create<memref::AllocOp>(
            loc, copiesType, ValueRange(b.create<arith::MulIOp>(loc, chunks, target.stride).getResult()),
            b.getI64IntegerAttr(kCacheLine));
    }

    // Parçalar.
    auto chunkLoop = b.create<scf::ParallelOp>(
        loc, ValueRange(zero), ValueRange(chunks), ValueRange(one),
        [&](OpBuilder& nb, Location l, ValueRange ivs) {
            Value chunk = ivs[0];
            // Parçanın kopyaları birim elemanla başlar.
            for (auto& [memref, target] : targets) {
                Value base = nb.create<arith::MulIOp>(l, chunk, target.stride);
                Value identity = arith::getIdentityValue(target.kind, target.elementType, nb, l);
                Value c0 = nb.create<arith::ConstantIndexOp>(l, 0);
                Value c1 = nb.create<arith::ConstantIndexOp>(l, 1);
                Value copies = target.copies;
                nb.create<scf::ForOp>(l, c0, target.count, c1, ValueRange(),
                                      [&](OpBuilder& fb, Location fl, Value e, ValueRange) {
                                          Value at = fb.create<arith::AddIOp>(fl, base, e);
                                          fb.create<memref::StoreOp>(fl, identity, copies, ValueRange(at));
                                          fb.create<scf::YieldOp>(fl);
                                      });
            }
            Value begin = nb.create<arith::MulIOp>(l, chunk, chunkSize);
            Value end = nb.create<arith::MinUIOp>(l, nb.create<arith::AddIOp>(l, begin, chunkSize), iterations);
            nb.create<scf::ForOp>(l, begin, end, nb.create<arith::ConstantIndexOp>(l, 1));
        });

    // Döngünün gövdesi parçanın sıralı döngüsüne taşınır.
    Block* chunkBody = chunkLoop.getBody();
    Value chunk = chunkLoop.getInductionVars()[0];
    scf::ForOp inner;
    for (Operation& op : *chunkBody)
        if (auto forOp = dyn_cast<scf::ForOp>(op)) inner = forOp; // sonuncusu
    Block* innerBody = inner.getBody();
    {
        OpBuilder ib = OpBuilder::atBlockBegin(innerBody);
        Value iv = ib.create<arith::AddIOp>(
            loc, lowerBound, ib.create<arith::MulIOp>(loc, inner.getInductionVar(), step));
        Block* body = loop.getBody();
        body->getArgument(0).replaceAllUsesWith(iv);
        innerBody->getOperations().splice(innerBody->getTerminator()->getIterator(), body->getOperations(),
                                          body->begin(), std::prev(body->end()));
    }

    // Birikimler parçanın kopyasına.
    for (auto& [memref, target] : targets) {
        for (memref::AtomicRMWOp update : target.updates) {
            OpBuilder ub(update);
            Location l = update.getLoc();
            Value at = ub.create<arith::AddIOp>(
                l, ub.create<arith::MulIOp>(l, chunk, target.stride),
                linearize(ub, l, update.getIndices(), target.sizes));
            // İç içe bir paralel döngüde: kopyaya da atomik.
            if (update->getParentOfType<scf::ParallelOp>() != chunkLoop) {
                handled.insert(ub.create<memref::AtomicRMWOp>(l, target.kind, update.getValue(),
                                                              target.copies, ValueRange(at)));
            } else {
                Value old = ub.create<memref::LoadOp>(l, target.copies, ValueRange(at));
                Value updated = arith::getReductionOp(target.kind, ub, l, old, update.getValue());
                ub.create<memref::StoreOp>(l, updated, target.copies, ValueRange(at));
            }
            handled.erase(update);
            update.erase();
        }
    }
    loop.erase();

    // Birleştirme: T[j] = T[j] ⊕ P[0, j] ⊕ P[1, j] ⊕ ...
    b.setInsertionPointAfter(chunkLoop);
    for (auto& [memref, target] : targets) {
        Value original = memref;
        auto mergeElement = [&](OpBuilder& mb, Location l, Value e) {
            // e → (i0, i1, ...)
            SmallVector<Value, 4> indices(target.sizes.size());
            Value rest = e;
            for (size_t d = target.sizes.size(); d-- > 0;) {
                if (d == 0) {
                    indices[d] = rest;
                    break;
                }
                indices[d] = mb.create<arith::RemUIOp>(l, rest, target.sizes[d]);
                rest = mb.create<arith::DivUIOp>(l, rest, target.sizes[d]);
            }
            Value initial = mb.create<memref::LoadOp>(l, original, indices);
            Value c0 = mb.create<arith::ConstantIndexOp>(l, 0);
            Value c1 = mb.create<arith::ConstantIndexOp>(l, 1);
            auto fold = mb.create<scf::ForOp>(
                l, c0, chunks, c1, ValueRange(initial),
                [&](OpBuilder& fb, Location fl, Value c, ValueRange acc) {
                    Value at = fb.create<arith::AddIOp>(fl, fb.create<arith::MulIOp>(fl, c, target.stride), e);
                    Value part = fb.create<memref::LoadOp>(fl, target.copies, ValueRange(at));
                    fb.create<scf::YieldOp>(fl, arith::getReductionOp(target.kind, fb, fl, acc[0], part));
                });
            mb.create<memref::StoreOp>(l, fold.getResult(0), original, indices);
        };

        Value large = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, target.count,
                                              constant(kParallelMergeElements));
        b.create<scf::IfOp>(
            loc, large,
            [&](OpBuilder& tb, Location l) {
                Value c0 = tb.create<arith::ConstantIndexOp>(l, 0);
                Value c1 = tb.create<arith::ConstantIndexOp>(l, 1);
                tb.create<scf::ParallelOp>(l, ValueRange(c0), ValueRange(target.count), ValueRange(c1),
                                           [&](OpBuilder& pb, Location pl, ValueRange ivs) {
                                               mergeElement(pb, pl, ivs[0]);
                                           });
                tb.create<scf::YieldOp>(l);
            },
            [&](OpBuilder& eb, Location l) {
                Value c0 = eb.create<arith::ConstantIndexOp>(l, 0);
                Value c1 = eb.create<arith::ConstantIndexOp>(l, 1);
                eb.create<scf::ForOp>(l, c0, target.count, c1, ValueRange(),
                                      [&](OpBuilder& fb, Location fl, Value e, ValueRange) {
                                          mergeElement(fb, fl, e);
                                          fb.create<scf::YieldOp>(fl);
                                      });
                eb.create<scf::YieldOp>(l);
            });
        b.create<memref::DeallocOp>(loc, target.copies);
    }
    return success();
}

} // namespace

std::unique_ptr<Pass> marlin::createParallelAccumulatePass() {
    return std::make_unique<ParallelAccumulatePass>();
}
