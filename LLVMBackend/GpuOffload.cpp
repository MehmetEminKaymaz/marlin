#include "GpuOffload.h"

#include "../MLIRBackend/CodegenContext.h" // kGpuFunctionAttr

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// Bir GPU bloğundaki iş parçacığı sayısı. GPU'lar iş parçacıklarını 32'lik
// gruplar halinde çalıştırır; 256 yaygın ve güvenli bir seçimdir.
constexpr int64_t kThreadsPerBlock = 256;

// Matris çarpımı çekirdeğinin döşemeleri (bkz. GpuOffload.h, 1).
// Bir blok sonucun kTile x kTile'lık bir parçasını hesaplar; bloktaki
// kThreads x kThreads iş parçacığının her biri bunun kPerThread x kPerThread
// elemanını yazmaçlarda biriktirir. Girdiler kTileK genişliğinde şeritler
// halinde paylaşımlı belleğe alınır.
constexpr int64_t kThreads = 16;
constexpr int64_t kPerThread = 4;
constexpr int64_t kTile = kThreads * kPerThread; // 64
constexpr int64_t kTileK = 16;
// Uzun iç boyutta (bkz. convertMatmul, split-K) hedeflenen blok sayısı ve bir
// parçanın en küçük derinliği.
constexpr int64_t kSplitBlocks = 256;
constexpr int64_t kSplitMinDepth = 512;
// Sonucu en çok bu kadar elemanlı çarpımlar döşemesiz hesaplanır (bkz.
// convertMatmul, küçük sonuç); ilk adımın hedeflenen iş parçacığı sayısı.
constexpr int64_t kSmallOutput = 4096;
constexpr int64_t kSmallWorkers = 65536;

// Birikim (bkz. convertToLaunch): iş parçacığının kendi kopyasında
// biriktirebileceği en çok eleman sayısı (float64: 1 KB) ve birikimli
// döngünün blok sayısı (her iş parçacığı birden çok yineleme yapar).
constexpr int64_t kPrivateAccumulatorElements = 128;
constexpr int64_t kAccumulateBlocks = 1024;

class GpuOffloadPass : public PassWrapper<GpuOffloadPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuOffloadPass)

    StringRef getArgument() const final { return "marlin-gpu-offload"; }
    StringRef getDescription() const final {
        return "marlin.gpu isaretli fonksiyonlardaki paralel isleri GPU cekirdeklerine cevirir";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<gpu::GPUDialect, scf::SCFDialect, arith::ArithDialect,
                        memref::MemRefDialect, affine::AffineDialect>();
    }

    void runOnOperation() override {
        for (func::FuncOp function : getOperation().getOps<func::FuncOp>()) {
            if (function.isExternal() || !function->hasAttr(kGpuFunctionAttr)) continue;
            if (failed(offload(function))) return signalPassFailure();
        }
    }

private:
    LogicalResult offload(func::FuncOp function);
    LogicalResult convertMatmul(linalg::MatmulOp op);
    LogicalResult convertToLaunch(scf::ParallelOp loop);
    LogicalResult prepareKernel(gpu::LaunchOp launch, Operation* hoistBefore);
};

LogicalResult GpuOffloadPass::offload(func::FuncOp function) {
    // 1a. Matris çarpımı → kendi döşemeli çekirdeği.
    llvm::SmallVector<linalg::MatmulOp, 4> products;
    function.walk([&](linalg::MatmulOp op) { products.push_back(op); });
    for (linalg::MatmulOp op : products) {
        if (failed(convertMatmul(op))) return failure();
        op->erase();
    }

    // 1b. Kalan linalg işlemleri → paralel döngüler.
    llvm::SmallVector<linalg::LinalgOp, 8> linalgOps;
    function.walk([&](linalg::LinalgOp op) { linalgOps.push_back(op); });
    IRRewriter rewriter(function.getContext());
    for (linalg::LinalgOp op : linalgOps) {
        rewriter.setInsertionPoint(op);
        if (failed(linalg::linalgOpToParallelLoops(rewriter, op)))
            return op->emitError("matris islemi paralel donguye acilamadi");
        rewriter.eraseOp(op);
    }

    // 2. Paralel döngüler → gpu.launch. (İç içe paralel döngü olmaz: Sema
    //    reddeder, linalg ise iç boyutları sıralı döngü olarak üretir.)
    llvm::SmallVector<scf::ParallelOp, 8> loops;
    function.walk([&](scf::ParallelOp loop) { loops.push_back(loop); });
    for (scf::ParallelOp loop : loops) {
        if (loop->getParentOfType<scf::ParallelOp>())
            return loop.emitError("GPU'da ic ice paralel dongu desteklenmiyor");
        if (failed(convertToLaunch(loop))) return failure();
    }
    return success();
}

// C += A * B (linalg.matmul; C kod üretiminde sıfırlanmıştır).
//
//   gpu.launch blocks(ceil(N / 64), ceil(M / 64)) threads(16, 16)
//              workgroup(As: 64 x 16, Bs: 16 x 64) {
//     acc[4][4] = 0                                    yazmaçlarda
//     for k0 = 0 to K step 16 {
//       As = A[blok satırları, k0 .. k0+16]            her iş parçacığı 4 eleman
//       Bs = B[k0 .. k0+16, blok sütunları]            taşar: 0
//       barrier
//       for kk = 0 to 16 { a[r] = As[ty + 16r, kk]; b[c] = Bs[kk, tx + 16c]
//                          acc[r][c] += a[r] * b[c] }
//       barrier
//     }
//     C[satır, sütun] += acc[r][c]                     matrisin içindekiler
//   }
//
// İş parçacığının satırları ty, ty+16, ... ve sütunları tx, tx+16, ...:
// bir warp'taki komşu iş parçacıkları komşu sütunlara yazar (birleşik bellek
// erişimi) ve paylaşımlı bellekte farklı bankalardan okur.
LogicalResult GpuOffloadPass::convertMatmul(linalg::MatmulOp op) {
    if (!op.hasPureBufferSemantics())
        return op.emitError("GPU matris carpimi bellek uzerinde olmali");
    Value lhs = op.getDpsInputOperand(0)->get();
    Value rhs = op.getDpsInputOperand(1)->get();
    Value out = op.getDpsInitOperand(0)->get();
    Type elementType = cast<MemRefType>(out.getType()).getElementType();
    const bool isFloat = isa<FloatType>(elementType);
    if (!isFloat && !isa<IntegerType>(elementType))
        return op.emitError("GPU matris carpimi bu eleman tipini desteklemiyor");

    MLIRContext* context = op.getContext();
    Location loc = op.getLoc();
    OpBuilder b(op);
    auto constant = [&](int64_t value) -> Value {
        return b.create<arith::ConstantIndexOp>(loc, value);
    };
    // Çarpma ile toplama tek işlem (FMA) olabilir; CUDA'nın varsayılanı da budur.
    auto contract = arith::FastMathFlagsAttr::get(context, arith::FastMathFlags::contract);
    auto multiplyAdd = [&](Value acc, Value x, Value y) -> Value {
        if (isFloat)
            return b.create<arith::AddFOp>(loc, acc, b.create<arith::MulFOp>(loc, x, y, contract),
                                           contract);
        return b.create<arith::AddIOp>(loc, acc, b.create<arith::MulIOp>(loc, x, y));
    };
    auto lessThan = [&](Value x, Value y) {
        return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, x, y);
    };
    auto both = [&](Value x, Value y) { return b.create<arith::AndIOp>(loc, x, y); };

    Value zero = constant(0), one = constant(1);
    Value rows = b.create<memref::DimOp>(loc, lhs, 0);
    Value depth = b.create<memref::DimOp>(loc, lhs, 1);
    Value cols = b.create<memref::DimOp>(loc, rhs, 1);

    // Sonuç boşsa çekirdek başlatılmaz (GPU sıfır blokla başlatılamaz).
    Value nonEmpty = both(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, rows, zero),
                          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, cols, zero));
    auto ifNonEmpty = b.create<scf::IfOp>(loc, nonEmpty, /*withElseRegion=*/false);
    b.setInsertionPointToStart(ifNonEmpty.thenBlock());

    // UZUN İÇ BOYUT (split-K)
    //
    // Sonuç az döşemeliyse ((8 x 1M) * (1M x 4): tek döşeme) birkaç blok
    // bütün iç boyutu sırayla tarar ve GPU'nun çoğu boş kalır. O zaman iç
    // boyut S parçaya bölünür: z. blok sırası (gridDim.z) kendi parçasının
    // çarpımını ara[z, satır, sütun]'a yazar; ardından bir çekirdek ara
    // sonuçları z sırasıyla toplayıp sonuca ekler. Atomik işlem yoktur: sonuç
    // her çalıştırmada aynıdır ve Vulkan'da da çalışır.
    //   S = min(kSplitBlocks / döşeme sayısı, ceil(K / kSplitMinDepth))
    Value tiles = b.create<arith::MulIOp>(loc, b.create<arith::CeilDivUIOp>(loc, cols, constant(kTile)),
                                          b.create<arith::CeilDivUIOp>(loc, rows, constant(kTile)));
    // Bölenler en az 1: boş matrislerde (satır, sütun ya da K = 0) bu değerler
    // hiç kullanılmasa da hesaplanır ve sıfıra bölme işlemciyi durdurur.
    Value splits = b.create<arith::DivUIOp>(loc, constant(kSplitBlocks), b.create<arith::MaxUIOp>(loc, tiles, one));
    splits = b.create<arith::MinUIOp>(loc, splits, b.create<arith::CeilDivUIOp>(loc, depth, constant(kSplitMinDepth)));
    // Parça derinliği şerit genişliğinin katı.
    Value chunk = b.create<arith::MulIOp>(
        loc, b.create<arith::CeilDivUIOp>(
                 loc, b.create<arith::CeilDivUIOp>(loc, depth, b.create<arith::MaxUIOp>(loc, splits, one)),
                 constant(kTileK)),
        constant(kTileK));
    chunk = b.create<arith::MaxUIOp>(loc, chunk, constant(kTileK));
    splits = b.create<arith::CeilDivUIOp>(loc, depth, chunk); // boş parça kalmasın
    Value split = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, splits, one);

    Value tile = constant(kTile);
    auto workgroup = gpu::AddressSpaceAttr::get(context, gpu::AddressSpace::Workgroup);
    auto lhsTileType = MemRefType::get({kTile, kTileK}, elementType, MemRefLayoutAttrInterface(),
                                       workgroup);
    auto rhsTileType = MemRefType::get({kTileK, kTile}, elementType, MemRefLayoutAttrInterface(),
                                       workgroup);
    Type tileTypes[] = {lhsTileType, rhsTileType};
    Value gridX = b.create<arith::CeilDivUIOp>(loc, cols, tile);
    Value gridY = b.create<arith::CeilDivUIOp>(loc, rows, tile);

    // Çekirdek: `partial` verilmişse z. parçanın çarpımı ara[z]'ye yazılır,
    // verilmemişse bütün iç boyutun çarpımı sonuca eklenir.
    auto emitLaunch = [&](Value gridZ, Value partial) -> gpu::LaunchOp {
        auto launch = b.create<gpu::LaunchOp>(
            loc, gridX, gridY, gridZ, constant(kThreads), constant(kThreads), constant(1),
            /*dynamicSharedMemorySize=*/Value(), /*asyncTokenType=*/Type(),
            /*asyncDependencies=*/ValueRange(), /*workgroupAttributions=*/TypeRange(tileTypes));
        OpBuilder::InsertionGuard launchGuard(b);
        Block* kernel = &launch.getBody().front();
        b.setInsertionPointToEnd(kernel);
        Value lhsTile = launch.getWorkgroupAttributions()[0];
        Value rhsTile = launch.getWorkgroupAttributions()[1];

        // Çekirdeğin içinde kullanılan sabitler çekirdekte üretilir.
        Value zero = constant(0);
        Value one = constant(1);
        Value tile = constant(kTile);
        Value threads = constant(kThreads);
        Value tx = launch.getThreadIds().x, ty = launch.getThreadIds().y;
        Value rowBase = b.create<arith::MulIOp>(loc, launch.getBlockIds().y, constant(kTile));
        Value colBase = b.create<arith::MulIOp>(loc, launch.getBlockIds().x, constant(kTile));
        Value thread = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, ty, threads), tx);
        Value zeroElement = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elementType));
        // Bu bloğun iç boyut aralığı [kBegin, kEnd).
        Value kBegin = zero, kEnd = depth;
        if (partial) {
            kBegin = b.create<arith::MulIOp>(loc, launch.getBlockIds().z, chunk);
            kEnd = b.create<arith::MinUIOp>(loc, b.create<arith::AddIOp>(loc, kBegin, chunk), depth);
        }

        // matrix[row, col], sınır dışındaysa 0.
        auto loadOrZero = [&](Value matrix, Value row, Value col, Value rowLimit, Value colLimit) {
            auto inside = b.create<scf::IfOp>(
                loc, both(lessThan(row, rowLimit), lessThan(col, colLimit)),
                [&](OpBuilder& nb, Location l) {
                    nb.create<scf::YieldOp>(
                        l, nb.create<memref::LoadOp>(l, matrix, ValueRange{row, col}).getResult());
                },
                [&](OpBuilder& nb, Location l) { nb.create<scf::YieldOp>(l, zeroElement); });
            return inside.getResult(0);
        };

        // Her iş parçacığı bir şeridin (kTile * kTileK eleman) bu kadarını taşır.
        constexpr int64_t kLoadsPerThread = kTile * kTileK / (kThreads * kThreads);
        llvm::SmallVector<Value, kPerThread * kPerThread> initial(kPerThread * kPerThread, zeroElement);
        auto stripLoop = b.create<scf::ForOp>(loc, kBegin, kEnd, constant(kTileK), initial);
        {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(stripLoop.getBody());
            Value k0 = stripLoop.getInductionVar();
            for (int64_t q = 0; q < kLoadsPerThread; ++q) {
                Value element = b.create<arith::AddIOp>(loc, thread, constant(q * kThreads * kThreads));
                // A şeridi kTile x kTileK, B şeridi kTileK x kTile; ikisi de satır satır.
                Value lhsRow = b.create<arith::DivUIOp>(loc, element, constant(kTileK));
                Value lhsCol = b.create<arith::RemUIOp>(loc, element, constant(kTileK));
                Value value = loadOrZero(lhs, b.create<arith::AddIOp>(loc, rowBase, lhsRow),
                                         b.create<arith::AddIOp>(loc, k0, lhsCol), rows, kEnd);
                b.create<memref::StoreOp>(loc, value, lhsTile, ValueRange{lhsRow, lhsCol});

                Value rhsRow = b.create<arith::DivUIOp>(loc, element, tile);
                Value rhsCol = b.create<arith::RemUIOp>(loc, element, tile);
                value = loadOrZero(rhs, b.create<arith::AddIOp>(loc, k0, rhsRow),
                                   b.create<arith::AddIOp>(loc, colBase, rhsCol), kEnd, cols);
                b.create<memref::StoreOp>(loc, value, rhsTile, ValueRange{rhsRow, rhsCol});
            }
            b.create<gpu::BarrierOp>(loc);

            auto innerLoop = b.create<scf::ForOp>(loc, zero, constant(kTileK), one,
                                                  stripLoop.getRegionIterArgs());
            {
                OpBuilder::InsertionGuard innerGuard(b);
                b.setInsertionPointToStart(innerLoop.getBody());
                Value kk = innerLoop.getInductionVar();
                llvm::SmallVector<Value, kPerThread> lhsValues, rhsValues;
                for (int64_t r = 0; r < kPerThread; ++r) {
                    Value row = b.create<arith::AddIOp>(loc, ty, constant(r * kThreads));
                    lhsValues.push_back(b.create<memref::LoadOp>(loc, lhsTile, ValueRange{row, kk}));
                    Value col = b.create<arith::AddIOp>(loc, tx, constant(r * kThreads));
                    rhsValues.push_back(b.create<memref::LoadOp>(loc, rhsTile, ValueRange{kk, col}));
                }
                llvm::SmallVector<Value, kPerThread * kPerThread> sums;
                for (int64_t r = 0; r < kPerThread; ++r)
                    for (int64_t c = 0; c < kPerThread; ++c)
                        sums.push_back(multiplyAdd(innerLoop.getRegionIterArgs()[r * kPerThread + c],
                                                   lhsValues[r], rhsValues[c]));
                b.create<scf::YieldOp>(loc, sums);
            }
            // Şerit bir sonraki turda üzerine yazılmadan önce herkes işini bitirmeli.
            b.create<gpu::BarrierOp>(loc);
            b.create<scf::YieldOp>(loc, innerLoop.getResults());
        }

        for (int64_t r = 0; r < kPerThread; ++r) {
            Value row = b.create<arith::AddIOp>(loc, rowBase,
                                                b.create<arith::AddIOp>(loc, ty, constant(r * kThreads)));
            for (int64_t c = 0; c < kPerThread; ++c) {
                Value col = b.create<arith::AddIOp>(
                    loc, colBase, b.create<arith::AddIOp>(loc, tx, constant(c * kThreads)));
                auto inside = b.create<scf::IfOp>(loc, both(lessThan(row, rows), lessThan(col, cols)),
                                                  /*withElseRegion=*/false);
                OpBuilder::InsertionGuard guard(b);
                b.setInsertionPointToStart(inside.thenBlock());
                Value sum = stripLoop.getResult(r * kPerThread + c);
                if (partial) {
                    b.create<memref::StoreOp>(loc, sum, partial,
                                              ValueRange{launch.getBlockIds().z, row, col});
                    continue;
                }
                Value old = b.create<memref::LoadOp>(loc, out, ValueRange{row, col});
                Value updated = isFloat ? b.create<arith::AddFOp>(loc, old, sum).getResult()
                                        : b.create<arith::AddIOp>(loc, old, sum).getResult();
                b.create<memref::StoreOp>(loc, updated, out, ValueRange{row, col});
            }
        }
        b.create<gpu::TerminatorOp>(loc);
        return launch;
    };

    // KÜÇÜK SONUÇ (en çok kSmallOutput eleman; (8 x 1M) * (1M x 4) gibi)
    //
    // Döşemeli çekirdek her blokta 64 x 64 sonucun hepsini hesaplar; sonuç
    // 8 x 4 ise işlemlerin 127 / 128'i boşa gider (float64 hızı tüketici
    // kartlarda float32'nin 1/64'ü: RTX 4060'ta 1M derinlikte ~35 ms). Küçük
    // sonuçta her eleman iç boyut boyunca bir indirgemedir:
    //   1. (c, p): ara[c, p] = Σ A[satır, k] * B[k, sütun],  k = c, c + C, ...
    //   2. (p):    sonuç[p] += ara[0, p] + ... + ara[C - 1, p]   (sırayla)
    // İki paralel döngü de aşağıda (2) GPU çekirdeği olur.
    Value outputs = b.create<arith::MulIOp>(loc, rows, cols);
    Value small = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, outputs, constant(kSmallOutput));
    auto ifSmall = b.create<scf::IfOp>(loc, small, /*withElseRegion=*/true);
    {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifSmall.thenBlock());
        Value chunks = b.create<arith::DivUIOp>(loc, constant(kSmallWorkers), b.create<arith::MaxUIOp>(loc, outputs, one));
        chunks = b.create<arith::MaxUIOp>(loc, b.create<arith::MinUIOp>(loc, chunks, depth), one);
        auto partialType = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, elementType);
        Value partialSizes[] = {chunks, outputs};
        Value partial = b.create<gpu::AllocOp>(loc, partialType, /*asyncToken=*/Type(), ValueRange(),
                                               ValueRange(partialSizes), ValueRange())
                            .getMemref();
        Value lowers[] = {zero, zero}, uppers[] = {chunks, outputs}, steps[] = {one, one};
        b.create<scf::ParallelOp>(
            loc, ValueRange(lowers), ValueRange(uppers), ValueRange(steps),
            [&](OpBuilder&, Location, ValueRange ivs) {
                Value row = b.create<arith::DivUIOp>(loc, ivs[1], cols);
                Value col = b.create<arith::RemUIOp>(loc, ivs[1], cols);
                auto dot = b.create<scf::ForOp>(
                    loc, ivs[0], depth, chunks, ValueRange(b.create<arith::ConstantOp>(loc, b.getZeroAttr(elementType)).getResult()),
                    [&](OpBuilder&, Location, Value k, ValueRange acc) {
                        Value x = b.create<memref::LoadOp>(loc, lhs, ValueRange{row, k});
                        Value y = b.create<memref::LoadOp>(loc, rhs, ValueRange{k, col});
                        b.create<scf::YieldOp>(loc, multiplyAdd(acc[0], x, y));
                    });
                b.create<memref::StoreOp>(loc, dot.getResult(0), partial, ivs);
            });
        b.create<scf::ParallelOp>(
            loc, ValueRange(zero), ValueRange(outputs), ValueRange(one),
            [&](OpBuilder&, Location, ValueRange ivs) {
                Value row = b.create<arith::DivUIOp>(loc, ivs[0], cols);
                Value col = b.create<arith::RemUIOp>(loc, ivs[0], cols);
                Value old = b.create<memref::LoadOp>(loc, out, ValueRange{row, col});
                auto fold = b.create<scf::ForOp>(
                    loc, zero, chunks, one, ValueRange(old),
                    [&](OpBuilder&, Location, Value c, ValueRange acc) {
                        Value part = b.create<memref::LoadOp>(loc, partial, ValueRange{c, ivs[0]});
                        Value sum = isFloat ? b.create<arith::AddFOp>(loc, acc[0], part).getResult()
                                            : b.create<arith::AddIOp>(loc, acc[0], part).getResult();
                        b.create<scf::YieldOp>(loc, sum);
                    });
                b.create<memref::StoreOp>(loc, fold.getResult(0), out, ValueRange{row, col});
            });
        b.create<gpu::DeallocOp>(loc, /*asyncToken=*/Type(), ValueRange(), partial);
    }
    // Döşemeli çekirdek ifSmall'un else kolunda.
    b.setInsertionPointToStart(ifSmall.elseBlock());

    auto ifSplit = b.create<scf::IfOp>(loc, split, /*withElseRegion=*/true);
    gpu::LaunchOp whole, parts;
    {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifSplit.elseBlock());
        whole = emitLaunch(one, Value());

        b.setInsertionPointToStart(ifSplit.thenBlock());
        auto partialType = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic, ShapedType::kDynamic},
                                           elementType);
        Value partialSizes[] = {splits, rows, cols};
        Value partial = b.create<gpu::AllocOp>(loc, partialType, /*asyncToken=*/Type(), ValueRange(),
                                               ValueRange(partialSizes), ValueRange())
                            .getMemref();
        parts = emitLaunch(splits, partial);
        // sonuç[satır, sütun] += ara[0, ...] + ara[1, ...] + ... (z sırasıyla);
        // bu paralel döngü de aşağıda (2) GPU çekirdeği olur.
        Value lowers[] = {zero, zero}, uppers[] = {rows, cols}, steps[] = {one, one};
        b.create<scf::ParallelOp>(
            loc, ValueRange(lowers), ValueRange(uppers), ValueRange(steps),
            [&](OpBuilder&, Location, ValueRange ivs) {
                Value old = b.create<memref::LoadOp>(loc, out, ivs);
                auto fold = b.create<scf::ForOp>(
                    loc, zero, splits, one, ValueRange(old),
                    [&](OpBuilder&, Location, Value z, ValueRange acc) {
                        Value part = b.create<memref::LoadOp>(loc, partial, ValueRange{z, ivs[0], ivs[1]});
                        Value sum = isFloat ? b.create<arith::AddFOp>(loc, acc[0], part).getResult()
                                            : b.create<arith::AddIOp>(loc, acc[0], part).getResult();
                        b.create<scf::YieldOp>(loc, sum);
                    });
                b.create<memref::StoreOp>(loc, fold.getResult(0), out, ivs);
            });
        b.create<gpu::DeallocOp>(loc, /*asyncToken=*/Type(), ValueRange(), partial);
    }
    if (failed(prepareKernel(whole, ifNonEmpty))) return failure();
    return prepareKernel(parts, ifNonEmpty);
}

// (i0, i1, ...) → satır sırasıyla tek sıra numarası; ve tersi.
static Value linearize(OpBuilder& b, Location loc, ValueRange indices, ArrayRef<Value> sizes) {
    Value linear = b.create<arith::ConstantIndexOp>(loc, 0);
    for (auto [index, size] : llvm::zip(indices, sizes))
        linear = b.create<arith::AddIOp>(loc, b.create<arith::MulIOp>(loc, linear, size), index);
    return linear;
}

static SmallVector<Value, 4> delinearize(OpBuilder& b, Location loc, Value linear, ArrayRef<Value> sizes) {
    SmallVector<Value, 4> indices(sizes.size());
    for (size_t d = sizes.size(); d-- > 0;) {
        if (d == 0) {
            indices[d] = linear;
            break;
        }
        indices[d] = b.create<arith::RemUIOp>(loc, linear, sizes[d]);
        linear = b.create<arith::DivUIOp>(loc, linear, sizes[d]);
    }
    return indices;
}

// Döngünün birikim yaptığı, döngü dışındaki bir bellek (bkz. convertToLaunch).
struct Accumulator {
    Value memref;
    arith::AtomicRMWKind kind;
    Type elementType;
    SmallVector<memref::AtomicRMWOp, 4> updates;
    // Çekirdeğin içinde:
    Value priv;                  // iş parçacığının kopyası (memref<kPrivate x T>)
    Value shared;                // blokta birleştirme alanı (memref<256 x T>, paylaşımlı)
    SmallVector<Value, 4> sizes; // hedefin boyutları
    Value count;                 // eleman sayısı
    Value usePrivate;            // count <= kPrivateAccumulatorElements
};

LogicalResult GpuOffloadPass::convertToLaunch(scf::ParallelOp loop) {
    if (loop.getNumReductions() != 0)
        return loop.emitError("GPU'da indirgemeli paralel dongu desteklenmiyor");

    // Birikimler (x = x + e, a[j] = a[j] + e ...; bkz. AST/SemaParallel.cpp):
    // döngünün dışındaki belleğe atomik işlemler.
    // Matris değişkeninin belleği her kullanımda yuvasından okunur; yuva
    // döngünün dışındaysa okuma döngüden önceye alınır (aşağıda
    // prepareKernel de aynısını yapar: GPU, CPU'nun yığıtını göremez).
    llvm::SmallVector<Accumulator, 2> accumulators;
    llvm::DenseMap<Value, Value> hoisted;
    auto outside = [&](Value memref) -> Value {
        if (!loop.getRegion().isAncestor(memref.getParentRegion())) return memref;
        auto load = memref.getDefiningOp<memref::LoadOp>();
        if (!load || !load.getIndices().empty()) return {};
        Value slot = load.getMemref();
        if (loop.getRegion().isAncestor(slot.getParentRegion())) return {};
        for (Operation* user : slot.getUsers())
            if (loop->isAncestor(user) && !isa<memref::LoadOp>(user)) return {};
        Value& data = hoisted[slot];
        if (!data) data = OpBuilder(loop).create<memref::LoadOp>(load.getLoc(), slot);
        return data;
    };
    WalkResult scan = loop.getBody()->walk([&](memref::AtomicRMWOp update) {
        Value memref = outside(update.getMemref());
        if (!memref) return WalkResult::advance();
        update.getMemrefMutable().assign(memref);
        auto it = llvm::find_if(accumulators, [&](const Accumulator& a) { return a.memref == memref; });
        if (it == accumulators.end()) {
            accumulators.push_back({memref, update.getKind(), update.getType(), {}, {}, {}, {}, {}, {}});
            it = std::prev(accumulators.end());
        } else if (it->kind != update.getKind()) {
            update.emitError("ayni bellege farkli birikim islemleri");
            return WalkResult::interrupt();
        }
        if (!update.getResult().use_empty()) {
            update.emitError("birikimin sonucu kullanilmamali");
            return WalkResult::interrupt();
        }
        it->updates.push_back(update);
        return WalkResult::advance();
    });
    if (scan.wasInterrupted()) return failure();

    Location loc = loop.getLoc();
    OpBuilder b(loop);
    auto lowerBounds = loop.getLowerBound();
    auto upperBounds = loop.getUpperBound();
    auto steps = loop.getStep();
    const unsigned dimensions = static_cast<unsigned>(lowerBounds.size());

    // Her boyutun yineleme sayısı ve hepsinin çarpımı.
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    llvm::SmallVector<Value, 4> counts;
    Value total = one;
    for (unsigned d = 0; d < dimensions; ++d) {
        Value range = b.create<arith::SubIOp>(loc, upperBounds[d], lowerBounds[d]);
        Value count = b.create<arith::CeilDivSIOp>(loc, range, steps[d]);
        count = b.create<arith::MaxSIOp>(loc, count, zero); // boş aralık: 0 yineleme
        counts.push_back(count);
        total = b.create<arith::MulIOp>(loc, total, count);
    }

    // Yapılacak iş yoksa çekirdek hiç başlatılmaz (GPU sıfır blokla başlatılamaz).
    // Birikimli döngüde blok sayısı sınırlıdır: her iş parçacığı birden çok
    // yineleme yapar (aşağıda).
    Value threads = b.create<arith::ConstantIndexOp>(loc, kThreadsPerBlock);
    Value blocks = b.create<arith::CeilDivUIOp>(loc, total, threads);
    if (!accumulators.empty())
        blocks = b.create<arith::MinUIOp>(loc, blocks, b.create<arith::ConstantIndexOp>(loc, kAccumulateBlocks));
    Value nonEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, total, zero);
    auto ifNonEmpty = b.create<scf::IfOp>(loc, nonEmpty, /*withElseRegion=*/false);

    b.setInsertionPointToStart(ifNonEmpty.thenBlock());
    MLIRContext* context = loop.getContext();
    auto workgroup = gpu::AddressSpaceAttr::get(context, gpu::AddressSpace::Workgroup);
    auto privateSpace = gpu::AddressSpaceAttr::get(context, gpu::AddressSpace::Private);
    llvm::SmallVector<Type, 2> sharedTypes, privateTypes;
    for (const Accumulator& acc : accumulators) {
        sharedTypes.push_back(
            MemRefType::get({kThreadsPerBlock}, acc.elementType, MemRefLayoutAttrInterface(), workgroup));
        privateTypes.push_back(MemRefType::get({kPrivateAccumulatorElements}, acc.elementType,
                                               MemRefLayoutAttrInterface(), privateSpace));
    }
    auto launch = b.create<gpu::LaunchOp>(loc, blocks, one, one, threads, one, one,
                                          /*dynamicSharedMemorySize=*/Value(), /*asyncTokenType=*/Type(),
                                          /*asyncDependencies=*/ValueRange(),
                                          /*workgroupAttributions=*/TypeRange(sharedTypes),
                                          /*privateAttributions=*/TypeRange(privateTypes));
    Block* kernel = &launch.getBody().front();
    b.setInsertionPointToEnd(kernel);
    Value threadId = launch.getThreadIds().x;
    Value position = b.create<arith::AddIOp>(
        loc, b.create<arith::MulIOp>(loc, launch.getBlockIds().x, launch.getBlockSize().x), threadId);

    // BİRİKİM
    //
    // Binlerce iş parçacığı aynı adrese (toplam, k küme merkezi) atomik
    // olarak biriktirirse GPU belleğinde sıraya girer. Bunun yerine:
    //   1. Her iş parçacığı birden çok yineleme yapar ve kendi kopyasında
    //      (özel bellek) atomiksiz biriktirir.
    //   2. Blok bitince kopyalar her eleman için paylaşımlı bellekte ağaç
    //      biçiminde birleşir (256 → 128 → ... → 1).
    //   3. Blokun sonucu hedefe tek atomik işlemle eklenir.
    // Hedef kopyaya sığmıyorsa (kPrivateAccumulatorElements) iş parçacıkları
    // doğrudan hedefe atomik olarak biriktirir.
    // (Paylaşımlı bellekte atomik işlem NVIDIA'da float64 için donanımda
    // yoktur, karşılaştır-değiştir döngüsüdür; o yüzden kullanılmaz.)
    for (auto [acc, shared, priv] :
         llvm::zip(accumulators, launch.getWorkgroupAttributions(), launch.getPrivateAttributions())) {
        acc.shared = shared;
        acc.priv = priv;
        auto type = cast<MemRefType>(acc.memref.getType());
        acc.count = b.create<arith::ConstantIndexOp>(loc, 1);
        for (int64_t d = 0; d < type.getRank(); ++d) {
            acc.sizes.push_back(b.create<memref::DimOp>(loc, acc.memref, d));
            acc.count = b.create<arith::MulIOp>(loc, acc.count, acc.sizes.back());
        }
        acc.usePrivate = b.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ule, acc.count,
            b.create<arith::ConstantIndexOp>(loc, kPrivateAccumulatorElements));
        auto ifPrivate = b.create<scf::IfOp>(loc, acc.usePrivate, /*withElseRegion=*/false);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifPrivate.thenBlock());
        Value identity = arith::getIdentityValue(acc.kind, acc.elementType, b, loc);
        b.create<scf::ForOp>(loc, b.create<arith::ConstantIndexOp>(loc, 0), acc.count,
                             b.create<arith::ConstantIndexOp>(loc, 1), ValueRange(),
                             [&](OpBuilder& fb, Location fl, Value e, ValueRange) {
                                 fb.create<memref::StoreOp>(fl, identity, acc.priv, ValueRange(e));
                                 fb.create<scf::YieldOp>(fl);
                             });
    }

    // Bu iş parçacığının yinelemeleri: birikimsiz döngüde yalnızca kendi
    // sırası (son bloktaki fazlalıklar bir şey yapmaz); birikimlide sırası,
    // sırası + bütün iş parçacıklarının sayısı, ...
    Block* destination;
    Value iteration;
    if (accumulators.empty()) {
        Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, position, total);
        auto ifInRange = b.create<scf::IfOp>(loc, inRange, /*withElseRegion=*/false);
        destination = ifInRange.thenBlock();
        iteration = position;
    } else {
        Value allThreads = b.create<arith::MulIOp>(loc, launch.getGridSize().x, launch.getBlockSize().x);
        auto strided = b.create<scf::ForOp>(loc, position, total, allThreads);
        destination = strided.getBody();
        iteration = strided.getInductionVar();
    }

    // Blokun sonucu hedefe.
    for (Accumulator& acc : accumulators) {
        auto ifPrivate = b.create<scf::IfOp>(loc, acc.usePrivate, /*withElseRegion=*/false);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifPrivate.thenBlock());
        b.create<scf::ForOp>(
            loc, b.create<arith::ConstantIndexOp>(loc, 0), acc.count, b.create<arith::ConstantIndexOp>(loc, 1),
            ValueRange(), [&](OpBuilder& fb, Location fl, Value e, ValueRange) {
                fb.create<memref::StoreOp>(fl, fb.create<memref::LoadOp>(fl, acc.priv, ValueRange(e)), acc.shared,
                                           ValueRange(threadId));
                fb.create<gpu::BarrierOp>(fl);
                for (int64_t half = kThreadsPerBlock / 2; half >= 1; half /= 2) {
                    Value h = fb.create<arith::ConstantIndexOp>(fl, half);
                    auto lower = fb.create<scf::IfOp>(
                        fl, fb.create<arith::CmpIOp>(fl, arith::CmpIPredicate::ult, threadId, h), false);
                    {
                        OpBuilder::InsertionGuard g(fb);
                        fb.setInsertionPointToStart(lower.thenBlock());
                        Value mine = fb.create<memref::LoadOp>(fl, acc.shared, ValueRange(threadId));
                        Value other = fb.create<memref::LoadOp>(
                            fl, acc.shared, ValueRange(fb.create<arith::AddIOp>(fl, threadId, h).getResult()));
                        fb.create<memref::StoreOp>(fl, arith::getReductionOp(acc.kind, fb, fl, mine, other),
                                                   acc.shared, ValueRange(threadId));
                    }
                    fb.create<gpu::BarrierOp>(fl);
                }
                auto first = fb.create<scf::IfOp>(
                    fl, fb.create<arith::CmpIOp>(fl, arith::CmpIPredicate::eq, threadId,
                                                 fb.create<arith::ConstantIndexOp>(fl, 0)),
                    false);
                {
                    OpBuilder::InsertionGuard g(fb);
                    fb.setInsertionPointToStart(first.thenBlock());
                    Value c0 = fb.create<arith::ConstantIndexOp>(fl, 0);
                    Value part = fb.create<memref::LoadOp>(fl, acc.shared, ValueRange(c0));
                    fb.create<memref::AtomicRMWOp>(fl, acc.kind, part, acc.memref, delinearize(fb, fl, e, acc.sizes));
                }
                fb.create<scf::YieldOp>(fl);
            });
    }
    b.create<gpu::TerminatorOp>(loc);

    // Sıradan döngü değişkenlerine: son boyut en hızlı değişir.
    b.setInsertionPointToStart(destination);
    llvm::SmallVector<Value, 4> inductionVars(dimensions);
    Value rest = iteration;
    for (unsigned d = dimensions; d-- > 0;) {
        Value index = rest;
        if (d > 0) {
            index = b.create<arith::RemUIOp>(loc, rest, counts[d]);
            rest = b.create<arith::DivUIOp>(loc, rest, counts[d]);
        }
        inductionVars[d] = b.create<arith::AddIOp>(
            loc, lowerBounds[d], b.create<arith::MulIOp>(loc, index, steps[d]));
    }

    // Döngü gövdesini (sonlandırıcısı hariç) çekirdeğe taşı.
    Block* body = loop.getBody();
    for (unsigned d = 0; d < dimensions; ++d)
        body->getArgument(d).replaceAllUsesWith(inductionVars[d]);
    destination->getOperations().splice(destination->getTerminator()->getIterator(),
                                        body->getOperations(), body->begin(),
                                        std::prev(body->end()));
    loop.erase();

    // Gövdedeki birikimler: kopya varsa ona (atomiksiz), yoksa hedefe (atomik).
    for (Accumulator& acc : accumulators) {
        for (memref::AtomicRMWOp update : acc.updates) {
            OpBuilder ub(update);
            Location l = update.getLoc();
            ub.create<scf::IfOp>(
                l, acc.usePrivate,
                [&](OpBuilder& tb, Location tl) {
                    Value at = linearize(tb, tl, update.getIndices(), acc.sizes);
                    Value old = tb.create<memref::LoadOp>(tl, acc.priv, ValueRange(at));
                    tb.create<memref::StoreOp>(tl, arith::getReductionOp(acc.kind, tb, tl, old, update.getValue()),
                                               acc.priv, ValueRange(at));
                    tb.create<scf::YieldOp>(tl);
                },
                [&](OpBuilder& eb, Location el) {
                    eb.create<memref::AtomicRMWOp>(el, acc.kind, update.getValue(), acc.memref,
                                                   update.getIndices());
                    eb.create<scf::YieldOp>(el);
                });
            update.erase();
        }
    }

    return prepareKernel(launch, ifNonEmpty);
}

// Çekirdek gövdesini GPU'da çalışabilir hale getirir (bkz. GpuOffload.h, 3).
// `hoistBefore`: CPU'da kalması gereken işlemlerin taşınacağı yer.
LogicalResult GpuOffloadPass::prepareKernel(gpu::LaunchOp launch, Operation* hoistBefore) {
    Block* kernel = &launch.getBody().front();
    auto definedOutside = [&](Value value) {
        return !launch->isAncestor(value.getParentRegion()->getParentOp());
    };

    llvm::SmallVector<memref::AllocaOp, 8> allocas;
    llvm::SmallVector<memref::LoadOp, 8> hostLoads;
    llvm::SetVector<Value> hostAccumulators;
    Operation* hostCall = nullptr;
    launch.getBody().walk([&](Operation* op) {
        if (auto update = dyn_cast<memref::AtomicRMWOp>(op)) {
            // Birikim, döngünün dışındaki bir sayı değişkenine (CPU yığıtındaki
            // yuvaya): aşağıda GPU belleğindeki bir yuvaya yönlendirilir.
            if (update.getMemRefType().getRank() == 0 && definedOutside(update.getMemref()))
                hostAccumulators.insert(update.getMemref());
        } else if (auto alloca = dyn_cast<memref::AllocaOp>(op)) {
            allocas.push_back(alloca);
        } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
            // Boyutsuz (tek değerlik) bir yuva ve döngünün dışında: CPU'daki
            // bir değişken. Matrisler (boyutlu, GPU belleğinde) burada kalır.
            if (load.getMemRefType().getRank() == 0 && definedOutside(load.getMemRef()))
                hostLoads.push_back(load);
        } else if (auto call = dyn_cast<func::CallOp>(op)) {
            // Gövdesi olmayan fonksiyon: çalışma zamanı kütüphanesi (CPU kodu).
            auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
                op, call.getCalleeAttr());
            if (callee && callee.isExternal()) hostCall = op;
        }
    });

    if (hostCall)
        return hostCall->emitError("GPU'da calisan kod calisma zamani kutuphanesini cagiramaz");

    for (memref::AllocaOp alloca : allocas) {
        if (alloca->getNumOperands() != 0)
            return alloca.emitError("GPU'da degisken boyutlu yigit tahsisi desteklenmiyor");
        alloca->moveBefore(&kernel->front());
    }
    for (memref::LoadOp load : hostLoads)
        load->moveBefore(hoistBefore);

    // Sayı değişkenine birikim (toplam = toplam + e): GPU, CPU'nun yığıtına
    // yazamaz. Değişkenin değeri GPU'da ayrılan tek değerlik bir yuvaya
    // kopyalanır, iş parçacıkları ona atomik olarak biriktirir, sonuç
    // çekirdekten sonra değişkene geri kopyalanır.
    for (Value slot : hostAccumulators) {
        Location loc = launch.getLoc();
        OpBuilder b(hoistBefore);
        auto type = cast<MemRefType>(slot.getType());
        Value device = b.create<gpu::AllocOp>(loc, type, /*asyncToken=*/Type(), ValueRange(), ValueRange(),
                                              ValueRange())
                           .getMemref();
        b.create<gpu::MemcpyOp>(loc, /*asyncToken=*/Type(), ValueRange(), device, slot);
        slot.replaceUsesWithIf(device, [&](OpOperand& use) { return launch->isAncestor(use.getOwner()); });
        b.setInsertionPointAfter(hoistBefore);
        b.create<gpu::MemcpyOp>(loc, /*asyncToken=*/Type(), ValueRange(), slot, device);
        b.create<gpu::DeallocOp>(loc, /*asyncToken=*/Type(), ValueRange(), device);
    }
    return success();
}

// Çekirdek gövdelerini GPU derleyicisi için son haline getirir
// (bkz. GpuOffload.h, createGpuKernelPreparePass).
class GpuKernelPreparePass
    : public PassWrapper<GpuKernelPreparePass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuKernelPreparePass)

    StringRef getArgument() const final { return "marlin-gpu-kernel-prepare"; }
    StringRef getDescription() const final {
        return "sabitleri GPU cekirdeklerine tasir, carpma-toplamayi birlestirmeye izin verir";
    }

    void runOnOperation() override {
        getOperation().walk([&](gpu::LaunchOp launch) {
            sinkConstants(launch);
            allowContraction(launch);
        });
    }

private:
    // Çekirdeğin dışında üretilip içinde kullanılan sabitler çekirdeğin
    // başına kopyalanır. Dışarıda kalsalar çekirdeğe parametre olarak
    // geçerlerdi ve GPU derleyicisi değerlerini bilemezdi (ör. döngü adımının
    // 1 olduğunu bilmeyen derleyici döngüyü açamaz, adres hesabını sadeleştiremez).
    static void sinkConstants(gpu::LaunchOp launch) {
        Region& body = launch.getBody();
        llvm::SetVector<Operation*> constants;
        body.walk([&](Operation* op) {
            for (Value operand : op->getOperands()) {
                auto constant = operand.getDefiningOp<arith::ConstantOp>();
                if (constant && !launch->isAncestor(constant)) constants.insert(constant);
            }
        });
        OpBuilder b(&body.front(), body.front().begin());
        for (Operation* constant : constants) {
            Operation* copy = b.clone(*constant);
            constant->getResult(0).replaceUsesWithIf(copy->getResult(0), [&](OpOperand& use) {
                return launch->isProperAncestor(use.getOwner());
            });
        }
    }

    // Kayan noktalı çarpma ve toplamaya `contract` izni: GPU derleyicisi
    // a * b + c'yi tek bir FMA komutuyla hesaplayabilir (CUDA'nın varsayılanı).
    // Sonuç ara yuvarlama yapılmadığı için son basamakta farklı olabilir.
    static void allowContraction(gpu::LaunchOp launch) {
        launch.getBody().walk([](Operation* op) {
            auto fastMath = dyn_cast<arith::ArithFastMathInterface>(op);
            if (!fastMath || !isa<arith::MulFOp, arith::AddFOp, arith::SubFOp>(op)) return;
            arith::FastMathFlags flags =
                fastMath.getFastMathFlagsAttr().getValue() | arith::FastMathFlags::contract;
            op->setAttr(fastMath.getFastMathAttrName(),
                        arith::FastMathFlagsAttr::get(op->getContext(), flags));
        });
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createGpuOffloadPass() {
    return std::make_unique<GpuOffloadPass>();
}

std::unique_ptr<Pass> marlin::createGpuKernelPreparePass() {
    return std::make_unique<GpuKernelPreparePass>();
}
