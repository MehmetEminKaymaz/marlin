#include "ParallelElementwise.h"

#include "../MLIRBackend/CodegenContext.h" // kGpuFunctionAttr

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// Bu kadar elemandan küçük işler hiç bölünmez, sıralı tek döngü olur. Bir
// işi görevlere dağıtmak (iş parçacıklarını uyandırmak, sonlarını beklemek)
// onlarca mikrosaniye sürer; aynı sürede tek çekirdek yüz binlerce elemanı
// hesaplar. Ölçüm (eleman eleman `x * 0.5 + b`, 20 iş parçacıklı dizüstü):
// 256x256'da bölmek 3 kat yavaşlatır, 1024x1024'te (2^20 eleman) kazandırmaya
// başlar. Daha büyük matrislerde iş bellek hızıyla sınırlıdır; kazanç
// makinenin bellek bant genişliğine bağlıdır.
constexpr int64_t kMinParallel = 1 << 20;
// Bölünen işte bir parçanın eleman sayısı (float64'te 512 KB).
constexpr int64_t kChunk = 64 * 1024;

// Satır satır bitişik (özdeş yerleşimli) bellek: tek boyutlu görülebilir.
bool isContiguous(Value value) {
    auto type = dyn_cast<MemRefType>(value.getType());
    return type && type.getRank() >= 1 && type.getLayout().isIdentity();
}

// (d0, ..., dn-1) -> (dn-r, ..., dn-1): sonucun son r boyutu.
bool isTrailingProjection(AffineMap map) {
    const unsigned dims = map.getNumDims(), results = map.getNumResults();
    if (map.getNumSymbols() != 0 || results == 0 || results > dims) return false;
    for (unsigned r = 0; r < results; ++r) {
        auto dim = dyn_cast<AffineDimExpr>(map.getResult(r));
        if (!dim || dim.getPosition() != dims - results + r) return false;
    }
    return true;
}

bool insideUserParallel(Operation* op) {
    return op->getParentOfType<scf::ParallelOp>() != nullptr;
}

bool isElementwise(linalg::GenericOp op) {
    if (!op.hasPureBufferSemantics() || op.getNumLoops() == 0) return false;
    if (!llvm::all_of(op.getIteratorTypesArray(),
                      [](utils::IteratorType t) { return t == utils::IteratorType::parallel; })) return false;
    // Girdiler: özdeş ya da yayınlanan (sonucun son boyutları; tek boyutlu
    // görünümde i % girdinin eleman sayısı). Çıktı özdeş.
    auto maps = op.getIndexingMapsArray();
    for (auto [index, map] : llvm::enumerate(maps)) {
        if (map.isIdentity()) continue;
        if (index >= op.getNumDpsInputs() || !isTrailingProjection(map)) return false;
    }
    if (!llvm::all_of(op->getOperands(), isContiguous)) return false;
    // Gövde eleman indeksine bakıyorsa (linalg.index) tek boyutlu indeks
    // ondan farklıdır.
    bool usesIndex = false;
    op.getRegion().walk([&](linalg::IndexOp) { usesIndex = true; });
    return !usesIndex;
}

Value flatten(OpBuilder& b, Location loc, Value buffer) {
    auto type = cast<MemRefType>(buffer.getType());
    if (type.getRank() == 1) return buffer;
    ReassociationIndices all;
    for (int64_t d = 0; d < type.getRank(); ++d) all.push_back(d);
    return b.create<memref::CollapseShapeOp>(loc, buffer, llvm::ArrayRef<ReassociationIndices>{all});
}

using ElementBody = llvm::function_ref<void(OpBuilder&, Value)>;

//   if (n >= kMinParallel)
//     scf.parallel (p) = (0) to (n) step (kChunk) { scf.for i = p to min(p + kChunk, n) { gövde(i) } }
//   else
//     scf.for i = 0 to n { gövde(i) }
void buildLoops(OpBuilder& b, Location loc, Value total, ElementBody body) {
    OpBuilder::InsertionGuard guard(b);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value chunk = b.create<arith::ConstantIndexOp>(loc, kChunk);
    Value large = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, total,
                                          b.create<arith::ConstantIndexOp>(loc, kMinParallel));
    auto branch = b.create<scf::IfOp>(loc, large, /*withElseRegion=*/true);

    b.setInsertionPointToStart(branch.thenBlock());
    auto parts = b.create<scf::ParallelOp>(loc, ValueRange{zero}, ValueRange{total},
                                           ValueRange{chunk});
    b.setInsertionPointToStart(parts.getBody());
    Value begin = parts.getInductionVars()[0];
    Value end = b.create<arith::MinUIOp>(loc, b.create<arith::AddIOp>(loc, begin, chunk), total);
    auto partLoop = b.create<scf::ForOp>(loc, begin, end, one);
    b.setInsertionPointToStart(partLoop.getBody());
    body(b, partLoop.getInductionVar());

    b.setInsertionPointToStart(branch.elseBlock());
    auto plainLoop = b.create<scf::ForOp>(loc, zero, total, one);
    b.setInsertionPointToStart(plainLoop.getBody());
    body(b, plainLoop.getInductionVar());
}

void parallelizeGeneric(linalg::GenericOp op) {
    Location loc = op.getLoc();
    OpBuilder b(op);
    llvm::SmallVector<Value, 4> flat;
    for (Value operand : op->getOperands()) flat.push_back(flatten(b, loc, operand));
    Value total = b.create<memref::DimOp>(loc, flat.back(), 0);

    Block& body = op.getRegion().front();
    const unsigned inputs = op.getNumDpsInputs();
    // Yayınlanan girdinin eleman sayısı (döngüden önce).
    auto maps = op.getIndexingMapsArray();
    llvm::SmallVector<Value, 4> repeat(flat.size());
    for (unsigned k = 0; k < inputs; ++k)
        if (!maps[k].isIdentity()) repeat[k] = b.create<memref::DimOp>(loc, flat[k], 0);
    buildLoops(b, loc, total, [&](OpBuilder& nested, Value i) {
        IRMapping mapping;
        for (auto [k, operand, argument] : llvm::enumerate(flat, body.getArguments())) {
            if (argument.use_empty()) continue;
            Value at = repeat[k] ? nested.create<arith::RemUIOp>(loc, i, repeat[k]).getResult() : i;
            mapping.map(argument, nested.create<memref::LoadOp>(loc, operand, ValueRange{at}));
        }
        for (Operation& inner : body.without_terminator()) nested.clone(inner, mapping);
        auto yield = cast<linalg::YieldOp>(body.getTerminator());
        for (auto [index, value] : llvm::enumerate(yield.getValues()))
            nested.create<memref::StoreOp>(loc, mapping.lookupOrDefault(value),
                                           flat[inputs + index], ValueRange{i});
    });
    op.erase();
}

void parallelizeFill(linalg::FillOp op) {
    Location loc = op.getLoc();
    OpBuilder b(op);
    Value value = op.getInputs()[0];
    Value out = flatten(b, loc, op.getOutputs()[0]);
    Value total = b.create<memref::DimOp>(loc, out, 0);
    buildLoops(b, loc, total, [&](OpBuilder& nested, Value i) {
        nested.create<memref::StoreOp>(loc, value, out, ValueRange{i});
    });
    op.erase();
}

class ParallelElementwisePass
    : public PassWrapper<ParallelElementwisePass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParallelElementwisePass)

    StringRef getArgument() const final { return "marlin-parallel-elementwise"; }
    StringRef getDescription() const final {
        return "CPU fonksiyonlarindaki eleman eleman linalg islemlerini parcali paralel donguye acar";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<scf::SCFDialect, memref::MemRefDialect, arith::ArithDialect>();
    }

    void runOnOperation() override {
        for (FunctionOpInterface function : getOperation().getOps<FunctionOpInterface>()) {
            if (function.isExternal() || function->hasAttr(kGpuFunctionAttr)) continue;

            llvm::SmallVector<linalg::GenericOp, 8> generics;
            llvm::SmallVector<linalg::FillOp, 4> fills;
            function.walk([&](Operation* op) {
                if (insideUserParallel(op)) return;
                if (auto generic = dyn_cast<linalg::GenericOp>(op); generic && isElementwise(generic))
                    generics.push_back(generic);
                else if (auto fill = dyn_cast<linalg::FillOp>(op);
                         fill && fill.hasPureBufferSemantics() &&
                         isContiguous(fill.getOutputs()[0]))
                    fills.push_back(fill);
            });
            for (linalg::GenericOp op : generics) parallelizeGeneric(op);
            for (linalg::FillOp op : fills) parallelizeFill(op);
        }
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createParallelElementwisePass() {
    return std::make_unique<ParallelElementwisePass>();
}
