#include "ReproducibleSum.h"

#include "../MLIRBackend/CodegenContext.h" // kGpuFunctionAttr

#include <array>

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// Bu iki sayı sum()'ın sonucunu belirler (bkz. ReproducibleSum.h);
// değiştirilirse ondalıklı toplamların son basamakları değişir.
constexpr int64_t kBlock = 4096;
constexpr int64_t kLanes = 8;
static_assert(kBlock % kLanes == 0, "blok, kisimlarin kati olmali");

bool isContiguous(Value value) {
    auto type = dyn_cast<MemRefType>(value.getType());
    return type && type.getRank() >= 1 && type.getLayout().isIdentity();
}

// sum()'ın ürettiği biçim (bkz. MLIRMatrixManager::sum):
//   linalg.generic ins(girdiler: özdeş eşleme) outs(%acc: memref<T>, () eşlemesi)
//     iterator_types = ["reduction", ...] {
//     ^(%e0, %e1, ..., %eski):
//        %eleman = ...(%e0, %e1, ...)
//        %yeni = arith.addf %eski, %eleman      (tamsayıda addi)
//        linalg.yield %yeni
//   }
struct Sum {
    linalg::GenericOp op;
    Operation* add = nullptr; // son toplama; gövdenin geri kalanı elemanı hesaplar
    Value element;
};

bool matchSum(linalg::GenericOp op, Sum& sum) {
    if (!op.hasPureBufferSemantics() || op.getNumDpsInits() != 1 || op.getNumLoops() == 0)
        return false;
    if (!llvm::all_of(op.getIteratorTypesArray(),
                      [](utils::IteratorType t) { return t == utils::IteratorType::reduction; })) return false;
    Value out = op.getDpsInitOperand(0)->get();
    auto outType = dyn_cast<MemRefType>(out.getType());
    if (!outType || outType.getRank() != 0) return false;
    auto maps = op.getIndexingMapsArray();
    for (unsigned i = 0; i < op.getNumDpsInputs(); ++i) {
        if (!maps[i].isIdentity() || !isContiguous(op.getDpsInputOperand(i)->get())) return false;
    }
    if (maps.back().getNumResults() != 0) return false;

    Block& body = op.getRegion().front();
    BlockArgument old = body.getArguments().back();
    auto yield = cast<linalg::YieldOp>(body.getTerminator());
    if (yield.getValues().size() != 1) return false;
    Operation* add = yield.getValues()[0].getDefiningOp();
    if (!add || add->getBlock() != &body || !isa<arith::AddFOp, arith::AddIOp>(add)) return false;
    if (add->getOperand(0) != old || !old.hasOneUse()) return false;
    bool usesIndex = false;
    op.getRegion().walk([&](linalg::IndexOp) { usesIndex = true; });
    if (usesIndex) return false;
    sum = {op, add, add->getOperand(1)};
    return true;
}

class SumBuilder {
    OpBuilder& b;
    Location loc;
    Sum sum;
    llvm::SmallVector<Value, 4> inputs; // tek boyutlu görünümler
    Type type;

public:
    SumBuilder(OpBuilder& builder, Sum s) : b(builder), loc(s.op.getLoc()), sum(s) {
        type = s.add->getResult(0).getType();
        for (Value input : s.op.getDpsInputs()) {
            auto memrefType = cast<MemRefType>(input.getType());
            if (memrefType.getRank() == 1) {
                inputs.push_back(input);
                continue;
            }
            ReassociationIndices all;
            for (int64_t d = 0; d < memrefType.getRank(); ++d) all.push_back(d);
            inputs.push_back(b.create<memref::CollapseShapeOp>(loc, input, llvm::ArrayRef<ReassociationIndices>{all}));
        }
    }

    Value index(int64_t value) { return b.create<arith::ConstantIndexOp>(loc, value); }
    Value zero() { return b.create<arith::ConstantOp>(loc, cast<TypedAttr>(b.getZeroAttr(type))); }
    Value add(Value x, Value y) {
        if (isa<FloatType>(type)) return b.create<arith::AddFOp>(loc, x, y);
        return b.create<arith::AddIOp>(loc, x, y);
    }
    Value total() { return b.create<memref::DimOp>(loc, inputs[0], 0); }

    // `position` konumundaki elemanın değeri: gövde (son toplama hariç)
    // girdilerin o konumdaki elemanlarıyla kopyalanır.
    Value element(Value position) {
        Block& body = sum.op.getRegion().front();
        IRMapping mapping;
        for (auto [input, argument] : llvm::zip(inputs, body.getArguments()))
            if (!argument.use_empty())
                mapping.map(argument, b.create<memref::LoadOp>(loc, input, ValueRange{position}));
        for (Operation& op : body.without_terminator()) {
            if (&op == sum.add) break;
            b.clone(op, mapping);
        }
        return mapping.lookupOrDefault(sum.element);
    }

    // Gövde (son toplamadan önceki kısmı) yalnızca arith dialect'inin eleman
    // eleman işlemlerinden oluşuyorsa 8 eleman birlikte, vektör işlemleriyle
    // hesaplanabilir. Değilse (ör. tamsayı bölmesindeki sıfır denetimi) her
    // kısmi toplamın elemanı ayrı hesaplanır; sıra ikisinde de aynıdır.
    bool vectorizable() {
        Block& body = sum.op.getRegion().front();
        for (Operation& op : body.without_terminator()) {
            if (&op == sum.add) break;
            if (op.getNumRegions() != 0 || op.getNumResults() != 1) return false;
            if (op.getDialect() == nullptr || op.getDialect()->getNamespace() != "arith") return false;
            if (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()) return false;
            if (!op.getResult(0).getType().isIntOrFloat()) return false;
        }
        return true;
    }

    VectorType vectorOf(Type scalar) { return VectorType::get({kLanes}, scalar); }

    // `base`dan başlayan 8 elemanın değerleri, tek vektörde: k numaralı
    // kanal, base + k konumundaki eleman.
    Value vectorElement(Value base) {
        Block& body = sum.op.getRegion().front();
        IRMapping mapping;
        auto lift = [&](Value scalar) -> Value {
            if (Value mapped = mapping.lookupOrNull(scalar)) return mapped;
            return b.create<vector::BroadcastOp>(loc, vectorOf(scalar.getType()), scalar);
        };
        for (auto [input, argument] : llvm::zip(inputs, body.getArguments()))
            if (!argument.use_empty())
                mapping.map(argument, b.create<vector::LoadOp>(loc, vectorOf(argument.getType()),
                                                               input, ValueRange{base}));
        for (Operation& op : body.without_terminator()) {
            if (&op == sum.add) break;
            if (isa<arith::ConstantOp>(op)) {
                mapping.map(op.getResult(0), lift(b.clone(op)->getResult(0)));
                continue;
            }
            OperationState state(loc, op.getName());
            for (Value operand : op.getOperands()) state.addOperands(lift(operand));
            state.addTypes(vectorOf(op.getResult(0).getType()));
            state.addAttributes(op.getAttrs());
            mapping.map(op.getResult(0), b.create(state)->getResult(0));
        }
        return lift(sum.element);
    }

    // [begin, end) aralığındaki bir bloğun toplamı.
    Value blockSum(Value begin, Value end) {
        Value lanes = index(kLanes);
        Value groups = b.create<arith::DivUIOp>(loc, b.create<arith::SubIOp>(loc, end, begin), lanes);
        Value groupsEnd = b.create<arith::AddIOp>(loc, begin, b.create<arith::MulIOp>(loc, groups, lanes));

        llvm::SmallVector<Value, kLanes> t;
        if (vectorizable()) {
            Value initial = b.create<vector::BroadcastOp>(loc, vectorOf(type), zero());
            auto groupLoop = b.create<scf::ForOp>(loc, begin, groupsEnd, lanes, ValueRange{initial});
            {
                OpBuilder::InsertionGuard guard(b);
                b.setInsertionPointToStart(groupLoop.getBody());
                Value next = add(groupLoop.getRegionIterArgs()[0],
                                 vectorElement(groupLoop.getInductionVar()));
                b.create<scf::YieldOp>(loc, next);
            }
            for (int64_t k = 0; k < kLanes; ++k)
                t.push_back(b.create<vector::ExtractOp>(loc, groupLoop.getResult(0), k));
        } else {
            llvm::SmallVector<Value, kLanes> initial(kLanes, zero());
            auto groupLoop = b.create<scf::ForOp>(loc, begin, groupsEnd, lanes, initial);
            {
                OpBuilder::InsertionGuard guard(b);
                b.setInsertionPointToStart(groupLoop.getBody());
                Value base = groupLoop.getInductionVar();
                llvm::SmallVector<Value, kLanes> next;
                for (int64_t k = 0; k < kLanes; ++k) {
                    Value position = k == 0 ? base : b.create<arith::AddIOp>(loc, base, index(k));
                    next.push_back(add(groupLoop.getRegionIterArgs()[k], element(position)));
                }
                b.create<scf::YieldOp>(loc, next);
            }
            for (Value lane : groupLoop.getResults()) t.push_back(lane);
        }
        Value combined = add(add(add(t[0], t[1]), add(t[2], t[3])),
                             add(add(t[4], t[5]), add(t[6], t[7])));

        auto tailLoop = b.create<scf::ForOp>(loc, groupsEnd, end, index(1), ValueRange{combined});
        {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(tailLoop.getBody());
            Value position = tailLoop.getInductionVar();
            b.create<scf::YieldOp>(loc, add(tailLoop.getRegionIterArgs()[0], element(position)));
        }
        return tailLoop.getResult(0);
    }

    // initial + blok_0 + blok_1 + ... (soldan sağa).
    Value build(Value initial, bool parallel) {
        Value n = total();
        Value block = index(kBlock);
        Value blocks = b.create<arith::DivUIOp>(
            loc, b.create<arith::AddIOp>(loc, n, index(kBlock - 1)), block);
        Value single = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, blocks, index(1));

        auto branch = b.create<scf::IfOp>(loc, TypeRange{type}, single,
                                          /*addThenBlock=*/true, /*addElseBlock=*/true);
        OpBuilder::InsertionGuard guard(b);

        // Tek blok: ara dizi ve görev yok.
        b.setInsertionPointToStart(branch.thenBlock());
        b.create<scf::YieldOp>(loc, add(initial, blockSum(index(0), n)));

        // Birden çok blok: her bloğun toplamı kendi yerine yazılır (hangi
        // çekirdek hesaplarsa hesaplasın), sonra sırayla toplanır.
        b.setInsertionPointToStart(branch.elseBlock());
        Value partial = b.create<memref::AllocOp>(loc, MemRefType::get({ShapedType::kDynamic}, type),
                                                  ValueRange{blocks});
        auto fillBlock = [&](Value k) {
            Value begin = b.create<arith::MulIOp>(loc, k, block);
            Value end = b.create<arith::MinUIOp>(loc, b.create<arith::AddIOp>(loc, begin, block), n);
            b.create<memref::StoreOp>(loc, blockSum(begin, end), partial, ValueRange{k});
        };
        {
            OpBuilder::InsertionGuard loopGuard(b);
            if (parallel) {
                auto loop = b.create<scf::ParallelOp>(loc, ValueRange{index(0)}, ValueRange{blocks},
                                                      ValueRange{index(1)});
                b.setInsertionPointToStart(loop.getBody());
                fillBlock(loop.getInductionVars()[0]);
            } else {
                auto loop = b.create<scf::ForOp>(loc, index(0), blocks, index(1));
                b.setInsertionPointToStart(loop.getBody());
                fillBlock(loop.getInductionVar());
            }
        }
        auto combine = b.create<scf::ForOp>(loc, index(0), blocks, index(1), ValueRange{initial});
        {
            OpBuilder::InsertionGuard loopGuard(b);
            b.setInsertionPointToStart(combine.getBody());
            Value value = b.create<memref::LoadOp>(loc, partial, ValueRange{combine.getInductionVar()});
            b.create<scf::YieldOp>(loc, add(combine.getRegionIterArgs()[0], value));
        }
        b.create<memref::DeallocOp>(loc, partial);
        b.create<scf::YieldOp>(loc, combine.getResult(0));
        return branch.getResult(0);
    }
};

class ReproducibleSumPass : public PassWrapper<ReproducibleSumPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReproducibleSumPass)

    StringRef getArgument() const final { return "marlin-reproducible-sum"; }
    StringRef getDescription() const final {
        return "CPU'daki sum() indirgemelerini sabit sirali, bloklu, paralel toplama acar";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<scf::SCFDialect, memref::MemRefDialect, arith::ArithDialect,
                        vector::VectorDialect>();
    }

    void runOnOperation() override {
        for (FunctionOpInterface function : getOperation().getOps<FunctionOpInterface>()) {
            if (function.isExternal() || function->hasAttr(kGpuFunctionAttr)) continue;
            llvm::SmallVector<Sum, 4> sums;
            function.walk([&](linalg::GenericOp op) {
                Sum sum;
                if (matchSum(op, sum)) sums.push_back(sum);
            });
            for (Sum sum : sums) {
                OpBuilder b(sum.op);
                Location loc = sum.op.getLoc();
                Value accumulator = sum.op.getDpsInitOperand(0)->get();
                const bool parallel = sum.op->getParentOfType<scf::ParallelOp>() == nullptr;
                SumBuilder builder(b, sum);
                Value initial = b.create<memref::LoadOp>(loc, accumulator, ValueRange{});
                Value result = builder.build(initial, parallel);
                b.create<memref::StoreOp>(loc, result, accumulator, ValueRange{});
                sum.op.erase();
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createReproducibleSumPass() {
    return std::make_unique<ReproducibleSumPass>();
}
