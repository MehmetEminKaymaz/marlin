#include "VectorToLLVM.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

// Gövde, LLVM 19'daki LowerVectorToLLVMPass::runOnOperation ile aynıdır
// (mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.cpp); varsayılan
// seçenekler: reassociateFPReductions = false, force32BitVectorIndices = true,
// mimariye özgü eklentiler (amx, arm-neon, arm-sve, x86-vector) kapalı.
class VectorToLLVMPass : public PassWrapper<VectorToLLVMPass, OperationPass<ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorToLLVMPass)

    StringRef getArgument() const final { return "marlin-vector-to-llvm"; }
    StringRef getDescription() const final {
        return "convert-vector-to-llvm, ozdes bloklari birlestirmeden";
    }
    void getDependentDialects(DialectRegistry& registry) const override {
        registry.insert<LLVM::LLVMDialect>();
    }

    void runOnOperation() override {
        MLIRContext* context = &getContext();
        {
            RewritePatternSet patterns(context);
            vector::populateVectorToVectorCanonicalizationPatterns(patterns);
            vector::populateVectorBitCastLoweringPatterns(patterns);
            vector::populateVectorBroadcastLoweringPatterns(patterns);
            vector::populateVectorContractLoweringPatterns(patterns,
                                                           vector::VectorTransformsOptions());
            vector::populateVectorMaskOpLoweringPatterns(patterns);
            vector::populateVectorShapeCastLoweringPatterns(patterns);
            vector::populateVectorInterleaveLoweringPatterns(patterns);
            vector::populateVectorTransposeLoweringPatterns(patterns,
                                                            vector::VectorTransformsOptions());
            vector::populateVectorTransferLoweringPatterns(patterns, /*maxTransferRank=*/1);
            // Tek fark: özdeş bloklar birleştirilmez (bkz. VectorToLLVM.h).
            // Ulaşılamayan blokların ve ölü blok argümanlarının silinmesi sürer.
            GreedyRewriteConfig config;
            config.enableRegionSimplification = GreedySimplifyRegionLevel::Normal;
            (void)applyPatternsAndFoldGreedily(getOperation(), std::move(patterns), config);
        }

        LowerToLLVMOptions options(context);
        LLVMTypeConverter converter(context, options);
        RewritePatternSet patterns(context);
        vector::populateVectorMaskMaterializationPatterns(patterns,
                                                          /*force32BitVectorIndices=*/true);
        vector::populateVectorTransferLoweringPatterns(patterns);
        populateVectorToLLVMMatrixConversionPatterns(converter, patterns);
        populateVectorToLLVMConversionPatterns(converter, patterns,
                                               /*reassociateFPReductions=*/false,
                                               /*force32BitVectorIndices=*/true);
        populateVectorToLLVMMatrixConversionPatterns(converter, patterns);

        LLVMConversionTarget target(*context);
        target.addLegalDialect<arith::ArithDialect>();
        target.addLegalDialect<memref::MemRefDialect>();
        target.addLegalOp<UnrealizedConversionCastOp>();
        if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> marlin::createVectorToLLVMPass() {
    return std::make_unique<VectorToLLVMPass>();
}
