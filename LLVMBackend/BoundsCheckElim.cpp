#include "BoundsCheckElim.h"

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <climits>
#include <optional>

using namespace mlir;

namespace {

// Zincirler kısa (birkaç dönüşüm); bozuk ya da döngüsel bir IR'de takılmamak için üst sınır.
constexpr int kMaxSteps = 64;

// Tamsayı / index tipinin bit genişliği. Marlin'in hedefleri 64 bittir:
// index 64 bit sayılır. (GPU çekirdeklerinde denetim üretilmez.)
std::optional<unsigned> widthOf(Type type) {
    if (auto integer = dyn_cast<IntegerType>(type)) return integer.getWidth();
    if (isa<IndexType>(type)) return 64u;
    return std::nullopt;
}

// Değeri işaret genişleterek (ya da aynı genişlikte) çeviren işlem mi?
// Böyle bir işlemin sonucu, girdisiyle sayıca aynıdır.
bool isWidening(Operation* op) {
    if (!op || op->getNumOperands() != 1 || op->getNumResults() != 1) return false;
    if (!isa<arith::ExtSIOp, arith::IndexCastOp>(op)) return false;
    auto in = widthOf(op->getOperand(0).getType());
    auto out = widthOf(op->getResult(0).getType());
    return in && out && *in <= *out;
}

// Değeri daraltan işlem mi (trunci ya da genişliği azaltan index_cast)?
bool isNarrowing(Operation* op) {
    if (!op || op->getNumOperands() != 1 || op->getNumResults() != 1) return false;
    if (!isa<arith::TruncIOp, arith::IndexCastOp>(op)) return false;
    auto in = widthOf(op->getOperand(0).getType());
    auto out = widthOf(op->getResult(0).getType());
    return in && out && *in > *out;
}

class Analyzer {
public:
    explicit Analyzer(DominanceInfo& dominance) : dominance(dominance) {}

    // Tek yazılan yerel değişkenden okunan değer → yazılan değer.
    Value resolve(Value value) {
        for (int step = 0; step < kMaxSteps; ++step) {
            auto load = value.getDefiningOp<memref::LoadOp>();
            if (!load) return value;
            auto alloca = load.getMemRef().getDefiningOp<memref::AllocaOp>();
            if (!alloca || alloca.getType().getRank() != 0) return value;
            memref::StoreOp store;
            for (Operation* user : alloca->getUsers()) {
                if (isa<memref::LoadOp>(user)) continue; // tek işlenen: bellek
                auto otherStore = dyn_cast<memref::StoreOp>(user);
                // Başka her kullanım (çağrıya verme, belleğin kendisini yazma ...)
                // değişkeni bilinmeyen biçimde değiştirebilir.
                if (!otherStore || otherStore.getValueToStore() == alloca.getResult() || store)
                    return value;
                store = otherStore;
            }
            if (!store || !dominance.properlyDominates(store.getOperation(), load.getOperation()))
                return value;
            value = store.getValueToStore();
        }
        return value;
    }

    // Matrisin kendisi: yerel değişkenden okunan ve memref.cast ile yalnızca
    // tipi değişen değerler aynı belleği gösterir (boyutları aynıdır).
    Value memrefRoot(Value value) {
        for (int step = 0; step < kMaxSteps; ++step) {
            value = resolve(value);
            auto cast = value.getDefiningOp<memref::CastOp>();
            if (!cast) return value;
            value = cast.getSource();
        }
        return value;
    }

    // resolve + "alloc ile ayrılan matrisin boyutu = ayırırken verilen değer".
    Value canonical(Value value) {
        for (int step = 0; step < kMaxSteps; ++step) {
            value = resolve(value);
            auto dim = value.getDefiningOp<memref::DimOp>();
            if (!dim) return value;
            std::optional<int64_t> index = dim.getConstantIndex();
            if (!index) return value;
            Value source = memrefRoot(dim.getSource());
            Operation* def = source.getDefiningOp();
            if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def)) return value;
            auto type = cast<MemRefType>(source.getType());
            if (*index < 0 || *index >= type.getRank() || !type.isDynamicDim(*index)) return value;
            ValueRange sizes = isa<memref::AllocOp>(def) ? cast<memref::AllocOp>(def).getDynamicSizes()
                                                         : cast<memref::AllocaOp>(def).getDynamicSizes();
            value = sizes[type.getDynamicDimIndex(*index)];
        }
        return value;
    }

    // Sayıca aynı mı: aynı değer, aynı matrisin aynı boyutu ya da aynı
    // dönüşümün aynı girdiye uygulanması.
    bool same(Value a, Value b, int depth = 0) {
        if (depth > kMaxSteps) return false;
        a = canonical(a);
        b = canonical(b);
        if (a == b) return true;
        if (a.getType() != b.getType()) return false;
        std::optional<std::pair<Value, int64_t>> da = dimOf(a), db = dimOf(b);
        if (da && db) return da->second == db->second && memrefRoot(da->first) == memrefRoot(db->first);
        Operation* oa = a.getDefiningOp();
        Operation* ob = b.getDefiningOp();
        if (!oa || !ob || oa->getName() != ob->getName()) return false;
        if (!isWidening(oa) && !isNarrowing(oa)) return false;
        return same(oa->getOperand(0), ob->getOperand(0), depth + 1);
    }

    // Sayıca a = işaret genişletmeleri çıkarılmış değer.
    Value widenedRoot(Value value) {
        for (int step = 0; step < kMaxSteps; ++step) {
            value = canonical(value);
            Operation* def = value.getDefiningOp();
            if (!isWidening(def)) return value;
            value = def->getOperand(0);
        }
        return value;
    }

    // `value`, `root`tan yalnızca genişletme / daraltma zinciriyle mi türüyor?
    bool derivesFrom(Value value, Value root) {
        for (int step = 0; step < kMaxSteps; ++step) {
            if (same(value, root)) return true;
            value = canonical(value);
            Operation* def = value.getDefiningOp();
            if (!isWidening(def) && !isNarrowing(def)) return false;
            value = def->getOperand(0);
        }
        return false;
    }

    std::optional<int64_t> constant(Value value) {
        APInt bits;
        if (matchPattern(widenedRoot(value), m_ConstantInt(&bits))) return bits.getSExtValue();
        return std::nullopt;
    }

    // `cmpi uge, indeks, uzunluk`ta indeks bir döngü değişkeni ve döngü
    // [>= 0, üst) aralığında dönüyorsa döngünün üst sınırı; aksi halde boş.
    Value upperBoundOf(arith::CmpIOp cmp) {
        if (cmp.getPredicate() != arith::CmpIPredicate::uge) return {};

        // 1. İndeksten döngü değişkenine: genişletmeler kayıpsız; daraltmaların
        //    en dar genişliği aşağıda döngü sınırıyla karşılaştırılır.
        Value value = cmp.getLhs();
        unsigned narrowest = UINT_MAX;
        BlockArgument iv;
        for (int step = 0; step < kMaxSteps && !iv; ++step) {
            value = resolve(value);
            if (auto arg = dyn_cast<BlockArgument>(value)) {
                iv = arg;
                break;
            }
            Operation* def = value.getDefiningOp();
            if (isNarrowing(def)) narrowest = std::min(narrowest, *widthOf(def->getResult(0).getType()));
            else if (!isWidening(def)) return {};
            value = def->getOperand(0);
        }
        if (!iv) return {};

        // 2. Döngünün sınırları.
        Value lower, upper, step;
        Operation* owner = iv.getOwner()->getParentOp();
        if (auto loop = dyn_cast_or_null<scf::ForOp>(owner)) {
            if (loop.getInductionVar() != iv) return {};
            lower = loop.getLowerBound();
            upper = loop.getUpperBound();
            step = loop.getStep();
        } else if (auto loop = dyn_cast_or_null<scf::ParallelOp>(owner)) {
            auto ivs = loop.getInductionVars();
            auto it = std::find(ivs.begin(), ivs.end(), iv);
            if (it == ivs.end()) return {};
            const size_t k = static_cast<size_t>(it - ivs.begin());
            lower = loop.getLowerBound()[k];
            upper = loop.getUpperBound()[k];
            step = loop.getStep()[k];
        } else {
            return {};
        }
        std::optional<int64_t> lo = constant(lower), st = constant(step);
        if (!lo || *lo < 0 || !st || *st <= 0) return {};

        // Döngü değişkeni [0, üst) aralığında; üst sınır, işaret genişletmeleri
        // çıkarılınca kalan tipin genişliğine sığar. Daraltmalar bu genişlikten
        // dar değilse indeks = döngü değişkeni.
        std::optional<unsigned> bound = widthOf(widenedRoot(upper).getType());
        if (!bound || narrowest < *bound) return {};
        return upper;
    }

    // `cmpi uge, indeks, uzunluk` hiçbir zaman doğru olamaz mı? (3. koşul:
    // üst sınır uzunluktan türüyor.)
    bool neverTrue(arith::CmpIOp cmp) {
        Value upper = upperBoundOf(cmp);
        return upper && derivesFrom(upper, widenedRoot(cmp.getRhs()));
    }

private:
    std::optional<std::pair<Value, int64_t>> dimOf(Value value) {
        if (auto dim = value.getDefiningOp<memref::DimOp>()) {
            if (auto index = dim.getConstantIndex()) return std::make_pair(dim.getSource(), *index);
            return std::nullopt;
        }
        // Bufferization'dan kalmış olabilir: tensor.dim(to_tensor(m)).
        if (auto dim = value.getDefiningOp<tensor::DimOp>()) {
            auto toTensor = dim.getSource().getDefiningOp<bufferization::ToTensorOp>();
            std::optional<int64_t> index = dim.getConstantIndex();
            if (toTensor && index) return std::make_pair(toTensor.getMemref(), *index);
        }
        return std::nullopt;
    }

    DominanceInfo& dominance;
};

// Sabit false olan denetimden sonra: ori(false, x) → x, if(false) { ... } silinir.
void simplifyUsers(Value falseValue) {
    llvm::SmallVector<Value, 8> work{falseValue};
    while (!work.empty()) {
        Value value = work.pop_back_val();
        llvm::SmallVector<Operation*, 4> users(value.getUsers().begin(), value.getUsers().end());
        for (Operation* user : users) {
            if (auto orOp = dyn_cast<arith::OrIOp>(user)) {
                Value other = orOp.getLhs() == value ? orOp.getRhs() : orOp.getLhs();
                orOp.getResult().replaceAllUsesWith(other);
                orOp.erase();
                if (other == value) work.push_back(value);
                else if (matchPattern(other, m_Zero())) work.push_back(other);
            } else if (auto ifOp = dyn_cast<scf::IfOp>(user)) {
                if (ifOp.getCondition() == value && ifOp.getNumResults() == 0 && ifOp.getElseRegion().empty())
                    ifOp.erase();
            }
        }
    }
}

class BoundsCheckElimPass : public PassWrapper<BoundsCheckElimPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BoundsCheckElimPass)

    StringRef getArgument() const final { return "marlin-bounds-check-elim"; }
    StringRef getDescription() const final {
        return "Dongu sinirindan belli olan indeks denetimlerini kaldirir";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<arith::ArithDialect, scf::SCFDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        DominanceInfo& dominance = getAnalysis<DominanceInfo>();
        Analyzer analyzer(dominance);

        llvm::SmallVector<arith::CmpIOp, 32> provable;
        module.walk([&](arith::CmpIOp cmp) {
            if (analyzer.neverTrue(cmp)) provable.push_back(cmp);
        });
        for (arith::CmpIOp cmp : provable) foldToFalse(cmp);
    }

private:
    static void foldToFalse(arith::CmpIOp cmp) {
        OpBuilder builder(cmp);
        Value never = builder.create<arith::ConstantIntOp>(cmp.getLoc(), 0, 1);
        cmp.getResult().replaceAllUsesWith(never);
        cmp.erase();
        simplifyUsers(never);
        if (never.use_empty()) never.getDefiningOp()->erase();
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createBoundsCheckElimPass() {
    return std::make_unique<BoundsCheckElimPass>();
}
