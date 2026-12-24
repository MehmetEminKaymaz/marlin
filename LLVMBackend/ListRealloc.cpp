#include "ListRealloc.h"

#include "../MLIRBackend/CodegenContext.h" // kGpuFunctionAttr

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// realloc'a verilebilen memref: tek boyutlu, bitişik, varsayılan bellek
// alanında, skaler elemanlı. MLIR böyle bir memref'i ayırırken adresi elle
// hizalamaz (bkz. AllocLikeOpLLVMLowering::getAlignment): tanımlayıcıdaki
// ayrılan adres malloc'un döndürdüğünün kendisidir.
bool isPlainBuffer(MemRefType type) {
    return type.getRank() == 1 && type.getLayout().isIdentity() && !type.getMemorySpace() &&
           type.getElementType().isSignlessIntOrIndexOrFloat();
}

bool canLower(memref::ReallocOp op) {
    auto source = cast<MemRefType>(op.getSource().getType());
    return !op.getAlignment() && isPlainBuffer(source) && isPlainBuffer(op.getType());
}

class ListReallocPass : public PassWrapper<ListReallocPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ListReallocPass)

    StringRef getArgument() const final { return "marlin-list-realloc"; }
    StringRef getDescription() const final {
        return "Tek boyutlu skaler memref.realloc islemlerini C'nin realloc cagrisina acar";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<LLVM::LLVMDialect, arith::ArithDialect>();
    }

    void runOnOperation() override {
        ModuleOp module = getOperation();
        llvm::SmallVector<memref::ReallocOp, 8> work;
        for (FunctionOpInterface function : module.getOps<FunctionOpInterface>()) {
            if (function.isExternal() || function->hasAttr(kGpuFunctionAttr)) continue;
            function.walk([&](memref::ReallocOp op) {
                if (canLower(op)) work.push_back(op);
            });
        }
        if (work.empty()) return;

        // Tanımlayıcıdaki alanların ve realloc'un boyut parametresinin
        // genişliği: MLIR'in memref → llvm dönüşümü de index'i böyle seçer.
        const DataLayout layout(module);
        MLIRContext* context = module.getContext();
        indexType = IntegerType::get(
            context, layout.getTypeSizeInBits(IndexType::get(context)));
        ptrType = LLVM::LLVMPointerType::get(context);

        LLVM::LLVMFuncOp reallocFn = declareRealloc(module);
        if (!reallocFn) return; // aynı adlı başka bir sembol var: dokunma
        for (memref::ReallocOp op : work) lower(op, reallocFn, layout);
    }

private:
    Type indexType;
    Type ptrType;

    LLVM::LLVMFuncOp declareRealloc(ModuleOp module) {
        Operation* existing = SymbolTable::lookupSymbolIn(module, "realloc");
        if (existing) return dyn_cast<LLVM::LLVMFuncOp>(existing);
        OpBuilder b(module.getBodyRegion());
        auto type = LLVM::LLVMFunctionType::get(ptrType, {ptrType, indexType});
        return b.create<LLVM::LLVMFuncOp>(module.getLoc(), "realloc", type);
    }

    void lower(memref::ReallocOp op, LLVM::LLVMFuncOp reallocFn, const DataLayout& layout) {
        OpBuilder b(op);
        Location loc = op.getLoc();
        MLIRContext* context = b.getContext();
        MemRefType type = op.getType();

        // memref<?xT> tanımlayıcısı: {ayrılan, hizalı, kayma, [boyut], [adım]}
        auto sizes = LLVM::LLVMArrayType::get(indexType, 1);
        auto descriptorType = LLVM::LLVMStructType::getLiteral(
            context, {ptrType, ptrType, indexType, sizes, sizes});
        auto toDescriptor = b.create<UnrealizedConversionCastOp>(loc, descriptorType,
                                                                 op.getSource());
        Value allocated = b.create<LLVM::ExtractValueOp>(loc, toDescriptor.getResult(0),
                                                         llvm::ArrayRef<int64_t>{0});

        Value length = op.getDynamicResultSize();
        if (!length) length = b.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
        Value lengthInt = b.create<arith::IndexCastOp>(loc, indexType, length);
        auto constant = [&](int64_t value) -> Value {
            return b.create<LLVM::ConstantOp>(loc, indexType, value);
        };
        const int64_t elementBytes =
            static_cast<int64_t>(layout.getTypeSize(type.getElementType()));
        Value bytes = b.create<LLVM::MulOp>(loc, lengthInt, constant(elementBytes));
        Value grown =
            b.create<LLVM::CallOp>(loc, reallocFn, ValueRange{allocated, bytes}).getResult();

        Value descriptor = b.create<LLVM::UndefOp>(loc, descriptorType);
        auto insert = [&](Value value, llvm::ArrayRef<int64_t> position) {
            descriptor = b.create<LLVM::InsertValueOp>(loc, descriptor, value, position);
        };
        insert(grown, {0});
        insert(grown, {1});
        insert(constant(0), {2});
        insert(lengthInt, {3, 0});
        insert(constant(1), {4, 0});

        auto result = b.create<UnrealizedConversionCastOp>(loc, type, descriptor);
        op.replaceAllUsesWith(result.getResult(0));
        op.erase();
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createListReallocPass() {
    return std::make_unique<ListReallocPass>();
}
