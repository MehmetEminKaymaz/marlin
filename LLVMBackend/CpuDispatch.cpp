#include "CpuDispatch.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

namespace marlin {

namespace {

constexpr const char* kFastCpu = "x86-64-v3";
constexpr const char* kFastSuffix = ".x86_64_v3";
constexpr const char* kGenericSuffix = ".generic";

bool hasLoop(const llvm::Function& function) {
    llvm::SmallVector<std::pair<const llvm::BasicBlock*, const llvm::BasicBlock*>, 4> backEdges;
    llvm::FindFunctionBackedges(function, backEdges);
    return !backEdges.empty();
}

bool isCandidate(const llvm::Function& function) {
    if (function.isDeclaration() || function.isVarArg()) return false;
    if (function.getName() == "main" || function.getName().starts_with("marlin.rt.")) return false;
    if (function.hasFnAttribute(llvm::Attribute::PresplitCoroutine) ||
        function.hasFnAttribute(llvm::Attribute::Naked) ||
        function.hasFnAttribute(llvm::Attribute::OptimizeNone))
        return false;
    for (const llvm::BasicBlock& block : function)
        for (const llvm::Instruction& instruction : block) {
            const auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
            if (!call) continue;
            if (const auto* tail = llvm::dyn_cast<llvm::CallInst>(call); tail && tail->isMustTailCall())
                return false;
            if (const llvm::Function* callee = call->getCalledFunction();
                callee && callee->getName().starts_with("llvm.coro."))
                return false;
        }
    return hasLoop(function);
}

struct Versions {
    llvm::Function* generic;
    llvm::Function* fast;
};

llvm::Function* cloneAs(llvm::Function& function, llvm::StringRef suffix) {
    llvm::ValueToValueMapTy map;
    llvm::Function* clone = llvm::CloneFunction(&function, map);
    clone->setName(function.getName() + suffix);
    clone->setLinkage(llvm::GlobalValue::InternalLinkage);
    clone->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
    return clone;
}

// marlin.cpu.x86_64_v3 (i8): program açılırken çalışma zamanının cpuid
// denetimiyle yazılır.
llvm::GlobalVariable* createFlag(llvm::Module& module, llvm::StringRef cpu, llvm::StringRef features) {
    llvm::LLVMContext& context = module.getContext();
    llvm::Type* i8 = llvm::Type::getInt8Ty(context);
    auto* flag = new llvm::GlobalVariable(module, i8, /*isConstant=*/false,
                                          llvm::GlobalValue::InternalLinkage,
                                          llvm::ConstantInt::get(i8, 0), "marlin.cpu.x86_64_v3");

    llvm::FunctionCallee probe = module.getOrInsertFunction(
        "marlin_cpu_x86_64_v3", llvm::FunctionType::get(llvm::Type::getInt32Ty(context), false));
    llvm::Function* init = llvm::Function::Create(
        llvm::FunctionType::get(llvm::Type::getVoidTy(context), false),
        llvm::GlobalValue::InternalLinkage, "marlin.cpu.init", module);
    init->addFnAttr("target-cpu", cpu);
    if (!features.empty()) init->addFnAttr("target-features", features);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(context, "entry", init));
    llvm::Value* supported = b.CreateICmpNE(b.CreateCall(probe), b.getInt32(0));
    b.CreateStore(b.CreateZExt(supported, i8), flag);
    b.CreateRetVoid();
    // Öncelik 101: kullanıcıya açık en erken değer (0-100 C/C++ uygulamalarına
    // ayrılmıştır); başka hiçbir başlatıcı Marlin fonksiyonu çağırmaz.
    llvm::appendToGlobalCtors(module, init, 101);
    return flag;
}

// F'nin gövdesini bayrağa göre iki kopyadan birini çağıran dağıtıcıyla
// değiştirir.
void makeDispatcher(llvm::Function& function, const Versions& versions, llvm::GlobalVariable* flag) {
    // deleteBody bağlantıyı dışa açık yapar; özgün bağlantı korunur.
    const llvm::GlobalValue::LinkageTypes linkage = function.getLinkage();
    function.deleteBody();
    function.setLinkage(linkage);
    llvm::LLVMContext& context = function.getContext();
    llvm::BasicBlock* entry = llvm::BasicBlock::Create(context, "entry", &function);
    llvm::BasicBlock* fast = llvm::BasicBlock::Create(context, "fast", &function);
    llvm::BasicBlock* generic = llvm::BasicBlock::Create(context, "generic", &function);

    llvm::IRBuilder<> b(entry);
    llvm::Value* useFast = b.CreateICmpNE(b.CreateLoad(b.getInt8Ty(), flag), b.getInt8(0));
    b.CreateCondBr(useFast, fast, generic);

    llvm::SmallVector<llvm::Value*, 8> args;
    for (llvm::Argument& arg : function.args()) args.push_back(&arg);
    auto forward = [&](llvm::BasicBlock* block, llvm::Function* target) {
        b.SetInsertPoint(block);
        llvm::CallInst* call = b.CreateCall(target, args);
        call->setTailCall();
        call->setCallingConv(target->getCallingConv());
        if (function.getReturnType()->isVoidTy())
            b.CreateRetVoid();
        else
            b.CreateRet(call);
    };
    forward(fast, versions.fast);
    forward(generic, versions.generic);
}

} // namespace

void dispatchOnCpu(llvm::Module& module) {
    llvm::SmallVector<llvm::Function*, 16> candidates;
    for (llvm::Function& function : module)
        if (isCandidate(function)) candidates.push_back(&function);
    if (candidates.empty()) return;

    // Hedef işlemci configure'da her fonksiyona yazıldı; başlatıcı da aynısını alır.
    const llvm::Function& sample = *candidates.front();
    const llvm::StringRef cpu = sample.getFnAttribute("target-cpu").getValueAsString();
    const llvm::StringRef features = sample.hasFnAttribute("target-features")
        ? sample.getFnAttribute("target-features").getValueAsString()
        : llvm::StringRef();
    llvm::GlobalVariable* flag = createFlag(module, cpu, features);

    llvm::DenseMap<llvm::Function*, Versions> versions;
    for (llvm::Function* function : candidates) {
        Versions v{cloneAs(*function, kGenericSuffix), cloneAs(*function, kFastSuffix)};
        // İşlemcinin özellikleri (AVX2, FMA, BMI ...) target-cpu'dan çıkarılır;
        // generic'in özellik listesi (varsa) taşınmaz.
        v.fast->addFnAttr("target-cpu", kFastCpu);
        v.fast->removeFnAttr("target-features");
        versions[function] = v;
    }

    // Kopyaların birbirine yaptığı çağrılar aynı sürüme gider.
    auto redirect = [&](llvm::Function* body, bool fast) {
        for (llvm::BasicBlock& block : *body)
            for (llvm::Instruction& instruction : block) {
                auto* call = llvm::dyn_cast<llvm::CallBase>(&instruction);
                if (!call) continue;
                auto found = versions.find(call->getCalledFunction());
                if (found == versions.end()) continue;
                call->setCalledFunction(fast ? found->second.fast : found->second.generic);
            }
    };
    for (auto& [function, v] : versions) {
        redirect(v.generic, /*fast=*/false);
        redirect(v.fast, /*fast=*/true);
    }
    for (auto& [function, v] : versions) makeDispatcher(*function, v, flag);
}

} // namespace marlin
