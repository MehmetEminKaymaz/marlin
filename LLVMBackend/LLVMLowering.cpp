#include "LLVMLowering.h"

#include "GpuOffload.h"
#include "GpuSpirv.h"
#include "../runtime/gpu_package.h"
#include "NestedParallel.h"
#include "ParallelMatmul.h"
#include "ListRealloc.h"
#include "BoundsCheckElim.h"
#include "DynamicParallelFor.h"
#include "ParallelAccumulate.h"
#include "ParallelElementwise.h"
#include "ReproducibleSum.h"
#include "RuntimeInline.h"
#include "VectorToLLVM.h"

#include "llvm/IR/IRBuilder.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/AsyncToLLVM/AsyncToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Async/Passes.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/NVVMToLLVM/NVVMToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVM/NVVM/Target.h"
#include "mlir/Target/LLVM/NVVM/Utils.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

namespace marlin {

// Bufferization, her operasyonun tensor'larını belleğe nasıl yerleştireceğini
// dialect'lerin sağladığı "dış modeller"den öğrenir. Bunlar MLIRContext
// oluşturulmadan önce registry'ye eklenmelidir.
void registerLoweringInterfaces(mlir::DialectRegistry& registry) {
    mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::cf::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
    // GPU modüllerini NVIDIA makine koduna derleyen hedef.
    mlir::NVVM::registerNVVMTargetInterfaceExternalModels(registry);
    // gpu-to-llvm, CPU tarafındaki kodu llvm dialect'ine çevirirken yüklü her
    // dialect'ten kendi dönüşüm kurallarını ister; kurallar burada kaydedilir.
    mlir::arith::registerConvertArithToLLVMInterface(registry);
    mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
    mlir::registerConvertFuncToLLVMInterface(registry);
    mlir::registerConvertMemRefToLLVMInterface(registry);
    mlir::registerConvertMathToLLVMInterface(registry);
    mlir::registerConvertComplexToLLVMInterface(registry);
    mlir::index::registerConvertIndexToLLVMInterface(registry);
    mlir::ub::registerConvertUBToLLVMInterface(registry);
    mlir::registerConvertNVVMToLLVMInterface(registry);
}

// FONKSİYON ADRESLERİ
//
// Fonksiyon değerleri kod üretiminde i64 adres olarak taşınır; fonksiyon
// tipiyle aralarında unrealized_conversion_cast köprüleri vardır (bkz.
// MLIRGenerator::functionAddress). func → llvm dönüşümü fonksiyon tipini
// !llvm.ptr yapınca köprüler zincir olur:
//
//   değer olarak:  llvm.mlir.addressof → (ptr → fn) → (fn → i64)
//   çağrıda:       i64 → (i64 → fn) → (fn → ptr) → llvm.call
//
// reconcile-unrealized-casts yalnızca başladığı tipe dönen zincirleri
// silebilir; ptr ↔ i64 ise gerçek bir dönüşümdür. Zincirin iki ucu burada
// ptrtoint / inttoptr ile bağlanır, aradaki köprüler kullanılmaz hale gelip
// silinir.
static void lowerFunctionAddressCasts(mlir::ModuleOp module) {
    llvm::SmallVector<mlir::UnrealizedConversionCastOp, 16> casts;
    module.walk([&](mlir::UnrealizedConversionCastOp cast) {
        if (cast->getNumOperands() == 1 && cast->getNumResults() == 1) casts.push_back(cast);
    });

    for (mlir::UnrealizedConversionCastOp cast : casts) {
        mlir::Value origin = cast.getOperand(0);
        while (auto inner = origin.getDefiningOp<mlir::UnrealizedConversionCastOp>()) {
            if (inner->getNumOperands() != 1) break;
            origin = inner.getOperand(0);
        }
        const mlir::Type from = origin.getType();
        const mlir::Type to = cast.getResult(0).getType();
        mlir::OpBuilder builder(cast);
        mlir::Value replacement;
        if (mlir::isa<mlir::LLVM::LLVMPointerType>(from) && to.isInteger(64))
            replacement = builder.create<mlir::LLVM::PtrToIntOp>(cast.getLoc(), to, origin);
        else if (from.isInteger(64) && mlir::isa<mlir::LLVM::LLVMPointerType>(to))
            replacement = builder.create<mlir::LLVM::IntToPtrOp>(cast.getLoc(), to, origin);
        if (replacement) cast.getResult(0).replaceAllUsesWith(replacement);
    }

    // Kullanılmaz kalan köprüler silinir; dıştaki silinince içteki de
    // kullanılmaz hale gelir, bu yüzden değişiklik kalmayana kadar tekrarlanır.
    for (bool erased = true; erased;) {
        erased = false;
        for (mlir::UnrealizedConversionCastOp& cast : casts) {
            if (!cast || !cast.getResult(0).use_empty()) continue;
            cast.erase();
            cast = nullptr;
            erased = true;
        }
    }
}

// GÖREV KÖPRÜLERİ
//
// Görevin değeri (!async.value<T>) runtime'a doğrudan argüman olarak verilir;
// T her sonuç tipi için farklı olduğundan kod üretimi her tip için ayrı adla
// bildirir: marlin_task_wrap.0, marlin_task_wrap.1 ... (bkz.
// MLIRGeneratorTask.cpp). LLVM'e indikten sonra hepsi aynı imzaya sahiptir
// (!llvm.ptr); çağrılar tek C fonksiyonuna (marlin_task_wrap) bağlanır,
// fazla bildirimler silinir.
static void bindTaskBridges(mlir::ModuleOp module) {
    auto baseName = [](llvm::StringRef name) -> std::string {
        if (!name.starts_with("marlin_task_")) return "";
        const size_t dot = name.find('.');
        return dot == llvm::StringRef::npos ? "" : name.take_front(dot).str();
    };
    module.walk([&](mlir::LLVM::CallOp call) {
        std::optional<llvm::StringRef> callee = call.getCallee();
        if (!callee) return;
        const std::string base = baseName(*callee);
        if (!base.empty())
            call.setCalleeAttr(mlir::FlatSymbolRefAttr::get(module.getContext(), base));
    });

    llvm::SmallVector<mlir::LLVM::LLVMFuncOp, 8> bridges;
    for (auto function : module.getOps<mlir::LLVM::LLVMFuncOp>())
        if (!baseName(function.getName()).empty()) bridges.push_back(function);
    for (mlir::LLVM::LLVMFuncOp function : bridges) {
        const std::string base = baseName(function.getName());
        if (module.lookupSymbol(base)) function.erase();
        else function.setSymName(base);
    }
}

// GPU ADIMLARI (yalnızca program @GPU fonksiyon içeriyorsa)
//
// GPU'da çalışacak kod, CPU kodunun arasından adım adım ayrılır:
//
//   G1  marlin-gpu-offload      işaretli fonksiyonlardaki paralel döngüler ve
//                              matris işlemleri → gpu.launch (GpuOffload.h)
//   G2  marlin-gpu-kernel-prepare  sabitleri çekirdeğe taşır, FMA'ya izin verir
//       gpu-kernel-outlining   her gpu.launch gövdesi → ayrı bir gpu.module
//                              içinde gpu.func (çekirdek); yerinde
//                              gpu.launch_func çağrısı kalır. Çekirdeğin
//                              çağırdığı fonksiyonlar da modüle kopyalanır.
//   G2b SPIR-V                 her gpu.module'ün Vulkan sürümü (GpuSpirv.h);
//                              @GPU çağrılarına çekirdeklerin gereksinimleri
//                              yazılır.
//   G3  gpu-async-region      CPU tarafındaki gpu işlemlerini (alloc, memcpy,
//                              launch_func) birbirine sıralı bağlar ve CPU'nun
//                              sonucu okumadan önce GPU'yu beklemesini sağlar.
//   G4  convert-gpu-to-nvvm    gpu.module'ün içi → NVIDIA'ya özgü llvm
//                              dialect'i (matematik → libdevice çağrıları)
//   G5  gpu-to-llvm            CPU tarafındaki gpu işlemleri → GPU çalışma
//                              zamanı çağrıları (mgpu*; bkz. runtime/marlin_gpu.c)
//   G6  gpu-module-to-binary   gpu.module → PTX (NVPTX kod üretici; bkz.
//                              findGpuToolchain); programın içine gömülür,
//                              sürücü çalışırken derler.
//   G7  paket                  PTX + SPIR-V + çekirdek tablosu tek nesnede
//                              (runtime/gpu_package.h); çalışma zamanı
//                              makinedeki GPU'ya göre birini kullanır.
// G4 ve G6 yalnızca CUDA araç takımı varsa çalışır: NVIDIA çekirdeklerinin
// matematik fonksiyonları (sin, exp ...) onun libdevice'ından gelir. Yoksa
// paket yalnızca SPIR-V içerir.
//
// Çekirdek her zaman PTX metni olarak gömülür; NVIDIA sürücüsü onu program
// çalışırken o makinedeki kartın makine koduna çevirir (ve ön belleğinde
// saklar). Makine kodu (cubin / fatbin) derleme anında tek bir mimari için
// üretilirdi: eski mimari için üretilen kod yeni kartta çalışmaz (sürücü yine
// içindeki PTX'e döner), yeni ptxas sürümleri de eski mimarileri bırakır
// (CUDA 13'te sm_50 yok). PTX ile ptxas gerekmez ve aynı program her kuşak
// kartta çalışır; ölçümde fatbin'le arada hız farkı yoktur.

// NVIDIA HEDEFİ
//
// Çekirdekler sm_50 (Maxwell, 2014) için üretilir; PTX'i sürücü her yeni
// kartın makine koduna çevirir. Bir istisna: float64 atomik toplama
// (`parallel for`da birikim, ör. toplam = toplam + x[i] ya da
// merkez[j, t] = merkez[j, t] + x[i, t]) sm_60'ta (Pascal, 2016) tek
// komuttur (red.global.add.f64); sm_50'de karşılaştır-değiştir döngüsüyle
// taklit edilir ve çok iş parçacığı aynı adrese biriktirince bu döngü
// yüzlerce kat yavaşlar (k-means'in merkez güncellemesi: 20 turda ~13 s).
// Böyle modüller sm_60 için üretilir ve çağrılarına MARLIN_GPU_NEEDS_SM60
// yazılır: eski kartta çalışma zamanı onları CUDA'da çalıştırmaz (Vulkan'ı ya
// da CPU'yu dener).
static bool usesFloat64AtomicAdd(mlir::gpu::GPUModuleOp module) {
    bool found = false;
    module.walk([&](mlir::memref::AtomicRMWOp update) {
        if (update.getKind() == mlir::arith::AtomicRMWKind::addf && update.getType().isF64()) found = true;
    });
    return found;
}

static void attachNvvmTargets(mlir::ModuleOp module, GpuPackages& packages) {
    mlir::MLIRContext* context = module.getContext();
    context->getOrLoadDialect<mlir::NVVM::NVVMDialect>();
    for (auto gpuModule : module.getOps<mlir::gpu::GPUModuleOp>()) {
        const bool sm60 = usesFloat64AtomicAdd(gpuModule);
        if (sm60) packages[gpuModule.getName().str()].requirements |= MARLIN_GPU_NEEDS_SM60;
        auto target = mlir::NVVM::NVVMTargetAttr::get(context, /*optLevel=*/2, "nvptx64-nvidia-cuda",
                                                      sm60 ? "sm_60" : "sm_50", "+ptx60");
        gpuModule.setTargetsAttr(mlir::ArrayAttr::get(context, {target}));
    }
}

GpuToolchain findGpuToolchain() {
    GpuToolchain result;
    const std::string toolkit = mlir::NVVM::getCUDAToolkitPath().str();
    if (toolkit.empty()) {
        result.missing = "CUDA arac takimi bulunamadi (CUDA_PATH, CUDA_HOME ya da CUDA_ROOT tanimli degil)";
        return result;
    }
    llvm::SmallString<256> libdevice(toolkit);
    llvm::sys::path::append(libdevice, "nvvm", "libdevice", "libdevice.10.bc");
    if (!llvm::sys::fs::is_regular_file(libdevice)) {
        result.missing = "CUDA arac takiminda libdevice yok (" + std::string(libdevice) + ")";
        return result;
    }
    result.cuda = true;
    result.toolkit = toolkit;
    return result;
}

// BELLEK ERİŞİMLERİNİN SINIFI (TBAA)
//
// LLVM, iki bellek erişiminin aynı yeri gösterip gösteremeyeceğini bilmezse
// en kötüsünü varsayar. Listede bunun bedeli büyüktür: liste bir "hücre"dir,
// hücrede verinin adresi ve uzunluk (memref tanımlayıcısı) durur (bkz.
// MLIRListManager.h). Döngüde bir elemana yazmak LLVM'e göre hücreyi de
// değiştirmiş olabilir; adres ve uzunluk her turda yeniden okunur, sınır
// denetimi döngüden çıkarılamaz, döngü vektörleşmez:
//
//   for i in 0 .. len(y) { y[i] = a * x[i] + y[i]; }
//
// Marlin'de bir bellek bölgesi ya hep tanımlayıcı (hücreler, matris ve liste
// değişkenleri, listesi/matrisi tutan sütunlar) ya hep eleman verisi olarak
// erişilir; memref'in eleman tipi değişmez. Erişimler iki sınıfa ayrılır ve
// LLVM'e bu iki sınıfın birbirini hiçbir zaman göstermediği TBAA ile söylenir:
//
//   tanımlayıcı  memref tanımlayıcısı biçimindeki yapı ({ptr, ptr, i64, ...})
//                okuyan / yazan erişimler
//   veri         memref'in veri adresinden (tanımlayıcının 1. alanı) türeyen
//                adrese skaler ya da vektör erişimler (memref.load / store,
//                vector.load / store)
//
// İkisine de uymayan erişimler (ör. GPU argüman paketleri) işaretlenmez; LLVM
// onları her şeyle çakışabilir sayar. (LLVM bir yapı okumasını alanlarına
// bölerken işareti alanlara da taşır.)
static bool isMemRefDescriptor(mlir::Type type) {
    auto structType = mlir::dyn_cast<mlir::LLVM::LLVMStructType>(type);
    if (!structType || structType.isOpaque()) return false;
    llvm::ArrayRef<mlir::Type> body = structType.getBody();
    return body.size() >= 3 && mlir::isa<mlir::LLVM::LLVMPointerType>(body[0]) &&
           mlir::isa<mlir::LLVM::LLVMPointerType>(body[1]) && body[2].isInteger(64);
}

// Adres, skaler elemanlı bir memref'in veri adresinden (GEP'lerle) mi türüyor?
// (Elemanı yapı olan bir belleğin alanına erişim veri sayılmaz.)
static bool addressesMemRefData(mlir::Value address) {
    while (auto gep = address.getDefiningOp<mlir::LLVM::GEPOp>()) {
        if (mlir::isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(gep.getElemType()))
            return false;
        address = gep.getBase();
    }
    auto extract = address.getDefiningOp<mlir::LLVM::ExtractValueOp>();
    return extract && extract.getPosition().size() == 1 && extract.getPosition()[0] == 1 &&
           isMemRefDescriptor(extract.getContainer().getType());
}

static void tagMemoryAccesses(mlir::ModuleOp module) {
    mlir::MLIRContext* context = module.getContext();
    auto root = mlir::LLVM::TBAARootAttr::get(context, mlir::StringAttr::get(context, "Marlin TBAA"));
    auto typeNode = [&](llvm::StringRef name) {
        return mlir::LLVM::TBAATypeDescriptorAttr::get(
            context, name, {mlir::LLVM::TBAAMemberAttr::get(root, 0)});
    };
    auto tagOf = [&](mlir::LLVM::TBAATypeDescriptorAttr type) {
        return mlir::ArrayAttr::get(context, {mlir::LLVM::TBAATagAttr::get(type, type, 0)});
    };
    const mlir::ArrayAttr descriptorTag = tagOf(typeNode("marlin memref tanimlayicisi"));
    const mlir::ArrayAttr dataTag = tagOf(typeNode("marlin eleman verisi"));

    auto classify = [&](mlir::Type accessType, mlir::Value address) -> mlir::ArrayAttr {
        if (isMemRefDescriptor(accessType)) return descriptorTag;
        if (mlir::isa<mlir::LLVM::LLVMStructType, mlir::LLVM::LLVMArrayType>(accessType)) return {};
        if (addressesMemRefData(address)) return dataTag;
        return {};
    };
    // Yalnızca CPU fonksiyonları (gpu.module içindekiler ayrı derlenir).
    for (auto function : module.getOps<mlir::LLVM::LLVMFuncOp>()) {
        function.walk([&](mlir::Operation* op) {
            if (auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(op)) {
                if (mlir::ArrayAttr tag = classify(load.getType(), load.getAddr())) load.setTBAATags(tag);
            } else if (auto store = mlir::dyn_cast<mlir::LLVM::StoreOp>(op)) {
                if (mlir::ArrayAttr tag = classify(store.getValue().getType(), store.getAddr()))
                    store.setTBAATags(tag);
            }
        });
    }
}

// Kullanıcının yazdığı her ondalıklı işleme (arith ve math dialect'leri)
// bayraklar eklenir; LLVM'e indirilirken aynı adlı LLVM bayraklarına dönüşürler.
// En önemli etkisi `reassoc`: `t = t + l[i]` gibi bir indirgeme döngüsü,
// toplama sırası değişebildiği için vektörleşir. `nnan` / `ninf` eklenmez:
// NaN ve sonsuzlukla ilgili denetimler (x != x ...) olduğu gibi çalışır.
void relaxFloatingPoint(mlir::ModuleOp module) {
    using mlir::arith::FastMathFlags;
    const FastMathFlags relaxed = FastMathFlags::reassoc | FastMathFlags::contract |
                                  FastMathFlags::nsz | FastMathFlags::arcp | FastMathFlags::afn;
    module.walk([&](mlir::arith::ArithFastMathInterface op) {
        FastMathFlags flags = op.getFastMathFlagsAttr().getValue() | relaxed;
        op->setAttr(op.getFastMathAttrName(),
                    mlir::arith::FastMathFlagsAttr::get(module.getContext(), flags));
    });
}

bool lowerToLLVMDialect(mlir::ModuleOp module, const GpuToolchain* gpu, bool stopAfterGpuSplit) {
    const bool usesGpu = gpu != nullptr;
    mlir::PassManager pm(module->getName());
    // Derleyicinin kendisinde hata ayıklamak için: MARLIN_DEBUG_IR tanımlıysa
    // başarısız olan pass'ten sonraki IR stderr'e yazılır.
    if (std::getenv("MARLIN_DEBUG_IR")) {
        module->getContext()->disableMultithreading();
        pm.enableIRPrinting(
            /*shouldPrintBeforePass=*/[](mlir::Pass*, mlir::Operation*) { return false; },
            /*shouldPrintAfterPass=*/[](mlir::Pass*, mlir::Operation*) { return true; },
            /*printModuleScope=*/true, /*printAfterOnlyOnChange=*/false,
            /*printAfterOnlyOnFailure=*/true);
    }

    // A) Matris ifadeleri: tensor → bellek.
    //    Matris işlemleri tensor üzerinde üretilir (bkz. MLIRMatrixManager).
    //    one-shot-bufferize her tensor'u bir belleğe yerleştirir; sonuçlar,
    //    kod üretiminin onlar için ayırdığı belleğe yerinde yazılır.
    //    Tensor seviyesinde çalışacak dönüşümler (döşeme, füzyon ...) bu
    //    adımdan ÖNCE eklenmelidir.
    pm.addPass(mlir::bufferization::createOneShotBufferizePass());
    //    Döngü sınırından belli olan matris indeks denetimleri kaldırılır
    //    (for i in 0 .. rows(x) içinde x[i, ...]; bkz. BoundsCheckElim.h).
    //    Tensor'lar belleğe yerleştikten sonra: boyutlar artık memref.dim.
    pm.addPass(createBoundsCheckElimPass());

    // G1 — linalg işlemleri hâlâ dururken çalışmalı: @GPU fonksiyonlardakiler
    //      paralel döngüye, oradan GPU çekirdeğine çevrilir.
    if (usesGpu) pm.addPass(createGpuOffloadPass());

    // B) CPU'daki linalg işlemleri → döngüler.
    //    Matris çarpımı döşemeli, vektörlü bir paralel döngüye açılır ve
    //    aşağıda (C) çekirdeklere dağıtılır (bkz. ParallelMatmul.h). Eleman
    //    eleman işlemler ve fill de parçalı paralel döngü olur (bkz.
    //    ParallelElementwise.h). sum() sabit sıralı, bloklu bir toplama
    //    açılır; bloklar da paralel hesaplanır (bkz. ReproducibleSum.h).
    //    Kalanlar (transpose ...) sıralı scf.for döngüleri olur.
    pm.addPass(createParallelMatmulPass());
    pm.addPass(createParallelElementwisePass());
    pm.addPass(createReproducibleSumPass());
    pm.addPass(mlir::createConvertLinalgToLoopsPass());
    //    Paralel döngülerdeki birikimler (x = x + e ...) parçalara özel
    //    kopyalara çevrilir; kopyalar döngüden sonra sabit sırayla birleşir
    //    (bkz. ParallelAccumulate.h). @GPU fonksiyonlarda atomik kalırlar.
    pm.addPass(createParallelAccumulatePass());

    // G2
    if (usesGpu) {
        pm.addPass(createGpuKernelPreparePass());
        pm.addPass(mlir::createGpuKernelOutliningPass());
    }
    if (mlir::failed(pm.run(module))) return false;
    // (--emit=gpu-mlir burada durur: CPU kodu ve GPU çekirdekleri ayrılmış,
    // ikisi de hâlâ okunabilir üst seviye MLIR.)
    if (stopAfterGpuSplit) return true;

    // G2b — çekirdeklerin Vulkan sürümü (SPIR-V) ve her @GPU çağrısının
    //       gereksinimleri (bkz. GpuSpirv.h). CUDA araç takımı yoksa
    //       çekirdekler şimdiden pakete konur; aşağıdaki NVIDIA adımları
    //       (G4, G6) atlanır.
    const bool cuda = usesGpu && gpu->cuda;
    GpuPackages gpuPackages;
    if (usesGpu) {
        gpuPackages = buildGpuPackages(module, /*noCuda=*/!cuda);
        // Modüllerin hangi NVIDIA kuşağı için derleneceği (G6 bunu okur).
        if (cuda) attachNvvmTargets(module, gpuPackages);
        resolveGpuRequirements(module, gpuPackages, cuda ? 0u : MARLIN_GPU_NO_CUDA);
        if (!cuda) packGpuBinaries(module, gpuPackages);
    }
    pm.clear();

    // C) Paralel döngüler (scf.parallel) → iş parçacıkları.
    //    Yineleme aralığı iş parçacığı sayısının 16 katı bloğa bölünür;
    //    iş parçacığı sayısı kadar görev açılır ve her görev sıradaki bloğu
    //    ortak bir sayaçtan alır (dinamik dağıtım, bkz. DynamicParallelFor.h;
    //    MLIR'in async-parallel-for'unun değiştirilmiş kopyası). Sonraki
    //    pass'ler görevleri çalışma zamanı çağrılarına ve LLVM
    //    coroutine'lerine indirir.
    //    (@GPU fonksiyonlardaki paralel döngüler G1'de GPU'ya ayrıldı; buraya
    //    yalnızca CPU'dakiler gelir.)
    //
    //    Ayarlar:
    //      * İş parçacığı sayısı çalışırken makineden öğrenilir (-1).
    //      * En küçük parça 1 yinelemedir. Pass'in varsayılanı 1000'dir; o
    //        durumda 1000 yinelemeden kısa döngüler hiç bölünmez ve tek iş
    //        parçacığında çalışır. Kullanıcı `parallel` yazdıysa, yineleme
    //        sayısı az ama her yinelemesi ağır döngüler de dağıtılmalıdır.
    //    Paralel döngünün içinden (iç içe ya da çağrılan fonksiyonda) girilen
    //    paralel döngüler çalışırken sıralı olur; aksi halde havuz işçileri
    //    birbirini bekleyip kilitlenir (bkz. NestedParallel.h).
    pm.addPass(createNestedParallelPass());
    pm.addPass(createDynamicParallelForPass(/*numWorkerThreads=*/-1, /*minTaskSize=*/1));
    // Yukarıdaki pass'in ürettiği yardımcı işlemleri (tavana bölme, affine
    // ifadeler) temel işlemlere açar.
    pm.addPass(mlir::arith::createArithExpandOpsPass());
    pm.addPass(mlir::createLowerAffinePass());

    // 0) Listelerin kullandığı üst seviye memref işlemleri daha basit olanlara
    //    açılır: listelerin realloc'u → C'nin realloc'u (bkz. ListRealloc.h),
    //    kalanlar → "yeni yer ayır, kopyala, eskiyi bırak"; görünüm
    //    değiştiren işlemler → açık adres hesabı. Realloc açılımı scf.if
    //    ürettiği için scf dönüşümünden önce gelmelidir.
    pm.addPass(createListReallocPass());
    pm.addPass(mlir::memref::createExpandReallocPass());
    pm.addPass(mlir::memref::createExpandStridedMetadataPass());
    // Adres hesabı affine ifadeler olarak üretilir; onlar da açılır.
    pm.addPass(mlir::createLowerAffinePass());

    // 1) scf.if / scf.for / scf.while / scf.execute_region → cf blokları.
    //    Bu noktadan sonra yapısal bilgi kaybolur; paralelleştirme ve GPU'ya
    //    yönlendirme gibi scf üzerinde çalışacak pass'ler bundan ÖNCE gelmeli.
    pm.addPass(mlir::createConvertSCFToCFPass());

    // 2) Görevler (async.execute, async.func) → coroutine'ler + çalışma zamanı
    //    çağrıları. `marl` ile başlatılan görevler ve paralel döngülerin
    //    parçaları burada coroutine olur; görevden çağrılan ve bekleyebilen
    //    fonksiyonlar (async.func) da öyle (bkz. MLIRGeneratorTask.cpp).
    //    scf → cf dönüşümünden SONRA gelmelidir: coroutine'in askıya alındığı
    //    nokta yeni bloklar açar ve bu bir scf.if / scf.for bölgesinin içinde
    //    olamaz.
    //    Coroutine'ler ve async tipleri hemen ardından llvm dialect'ine iner.
    //    Araya başka pass girmemeli: desen yeniden yazıcısı kullanan pass'ler
    //    (ör. math-to-libm) aynı görünen blokları birleştirir ve async tipli
    //    blok argümanları açar; async → llvm dönüşümü dal işlenenlerini
    //    çevirmediği için bunlar tutarsız kalırdı.
    pm.addPass(mlir::createAsyncFuncToAsyncRuntimePass());
    pm.addPass(mlir::createAsyncToAsyncRuntimePass());
    pm.addPass(mlir::createAsyncRuntimeRefCountingPass());
    pm.addPass(mlir::createAsyncRuntimeRefCountingOptPass());
    pm.addPass(mlir::createConvertAsyncToLLVMPass());             // görevler → coroutine'ler

    if (usesGpu) {
        // G3 — yalnızca CPU fonksiyonlarında.
        pm.addNestedPass<mlir::func::FuncOp>(mlir::createGpuAsyncRegionPass());
    }
    if (cuda) {
        // G4 — yalnızca GPU modüllerinde. Aşağıdaki matematik dönüşümlerinden
        //      ÖNCE gelmeli: GPU'da sin/cos gibi işlemlerin karşılığı libm
        //      değil libdevice'tır.
        pm.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::createStripDebugInfoPass());
        pm.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::createConvertGpuOpsToNVVMOps());
        pm.addNestedPass<mlir::gpu::GPUModuleOp>(mlir::createReconcileUnrealizedCastsPass());
    }

    // 3) Matematik. Önce LLVM'de doğrudan karşılığı (intrinsic) olanlar
    //    çevrilir; kalanlar (tan, atan, atan2, tanh) libm fonksiyonlarına
    //    çağrı olur. Bu çağrılar func dialect'inde üretildiği için func → llvm
    //    dönüşümünden önce gelmelidir.
    pm.addPass(mlir::createConvertMathToLLVMPass());
    pm.addPass(mlir::createConvertMathToLibmPass());

    // 4) Kalan dialect'ler → llvm dialect'i.
    //    Vektör işlemleri (CPU'daki matris çarpımı çekirdeği) memref'lerden
    //    önce çevrilmeli: vektör yükleme/yazma memref'in adres bilgisini okur.
    //    Upstream convert-vector-to-llvm yerine, özdeş blokları birleştirmeyen
    //    kopyası kullanılır (yerel değişkenler yazmaca alınabilsin diye; bkz.
    //    VectorToLLVM.h).
    pm.addPass(createVectorToLLVMPass());
    pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass()); // memref → ptr + GEP
    pm.addPass(mlir::createArithToLLVMConversionPass());
    pm.addPass(mlir::createConvertFuncToLLVMPass());
    pm.addPass(mlir::createConvertControlFlowToLLVMPass());

    if (usesGpu) pm.addPass(mlir::createGpuToLLVMConversionPass()); // G5
    if (cuda) {
        mlir::GpuModuleToBinaryPassOptions binary; // G6
        binary.toolkitPath = gpu->toolkit;
        binary.compilationTarget = "isa"; // PTX
        pm.addPass(mlir::createGpuModuleToBinaryPass(binary));
    }
    if (mlir::failed(pm.run(module))) return false;
    // G7 — PTX, SPIR-V ile birlikte pakete (gpu_package.h).
    if (cuda) packGpuBinaries(module, gpuPackages);

    // 5) Fonksiyon adreslerinin tip köprüleri → ptrtoint / inttoptr; görevlerin
    //    tipli runtime köprüleri → tek C fonksiyonu.
    lowerFunctionAddressCasts(module);
    bindTaskBridges(module);

    // 6) Dönüşümler arasında geçici olarak bırakılan tip köprülerini
    //    (builtin.unrealized_conversion_cast) temizler.
    mlir::PassManager reconcile(module->getName());
    reconcile.addPass(mlir::createReconcileUnrealizedCastsPass());
    if (mlir::failed(reconcile.run(module))) return false;

    // 7) Bellek erişimlerinin sınıfı (tanımlayıcı / eleman verisi), LLVM'in
    //    takma ad analizi için.
    tagMemoryAccesses(module);
    return true;
}

// Giriş noktası. Kullanıcının `main`i iki durumda sarmalanır; fonksiyon
// içselleştirilir ve onu çağıran bir `i32 main()` eklenir:
//
//   * main void dönüyor: süreç çıkış kodu tanımsız kalırdı; 0 döner.
//   * program görev başlatıyor (`exitThroughRuntime`): main bitince program
//     biter, hâlâ çalışan görevler beklenmez. Sıradan dönüş, kapanışta görev
//     havuzunun kuyruktaki işleri bitirmesini beklerdi; bunun yerine
//     marlin_rt_exit süreci doğrudan kapatır (çıktıları boşaltarak).
static void wrapMain(llvm::Module& module, bool exitThroughRuntime) {
    llvm::Function* userMain = module.getFunction("main");
    if (!userMain) return;
    const bool returnsVoid = userMain->getReturnType()->isVoidTy();
    if (!returnsVoid && !exitThroughRuntime) return;

    userMain->setName("marlin.main");
    userMain->setLinkage(llvm::GlobalValue::InternalLinkage);

    llvm::LLVMContext& context = module.getContext();
    llvm::Type* i32 = llvm::Type::getInt32Ty(context);
    llvm::Function* entry = llvm::Function::Create(
        llvm::FunctionType::get(i32, /*isVarArg=*/false),
        llvm::GlobalValue::ExternalLinkage, "main", module);

    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", entry));
    llvm::Value* call = builder.CreateCall(userMain);
    llvm::Value* code = returnsVoid ? llvm::ConstantInt::get(i32, 0) : call;
    if (exitThroughRuntime) {
        llvm::FunctionCallee exit = module.getOrInsertFunction(
            "marlin_rt_exit", llvm::FunctionType::get(llvm::Type::getVoidTy(context), {i32}, false));
        builder.CreateCall(exit, {code});
        builder.CreateUnreachable();
        return;
    }
    builder.CreateRet(code);
}

// OPTİMİZASYON İÇİN DİL BİLGİSİ
//
// LLVM, Marlin'in bildiği bazı şeyleri IR'dan çıkaramaz; burada fonksiyonlara
// ve bağlanma türlerine yazılır:
//
//   * Çalışma zamanı hata fonksiyonları (marlin_panic_*) geri dönmez (mesajı
//     yazıp süreci kapatır) ve nadiren çağrılır: noreturn + cold. Bu
//     bilinmezse LLVM sınır denetiminden sonra döngünün devam edebileceğini
//     varsayar: listenin uzunluğunu ve veri adresini her turda yeniden okur,
//     denetimi döngü dışına taşıyamaz, döngüyü vektörleştiremez. noreturn
//     ile denetim çoğu döngüde tümüyle kalkar ya da döngü dışına çıkar.
//   * Marlin'de istisna (exception) yoktur; çalışma zamanı da C'dir. Hiçbir
//     fonksiyon yığını istisnayla açmaz: nounwind.
//   * Program bütün modülleriyle tek bir LLVM modülüdür ve dışarıdan
//     yalnızca `main` çağrılır. Diğer tanımlar internal olur: kullanılmayanlar
//     silinir, tek yerden çağrılanlar içselleştirilir, sabit argümanlar
//     fonksiyonun içine yayılır (IPSCCP), kullanılmayan argümanlar düşer.
//     (Fonksiyon değerleri adresle taşındığı için bundan etkilenmez.)
static void annotateForOptimization(llvm::Module& module) {
    for (llvm::Function& function : module) {
        if (function.isIntrinsic()) continue;
        function.setDoesNotThrow();
        if (function.getName().starts_with("marlin_panic_")) {
            function.setDoesNotReturn();
            function.addFnAttr(llvm::Attribute::Cold);
        }
        if (!function.isDeclaration() && function.getName() != "main" && !function.hasLocalLinkage())
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
    for (llvm::GlobalVariable& global : module.globals()) {
        if (global.isDeclaration() || global.hasLocalLinkage() || global.hasAppendingLinkage()) continue;
        if (global.getName().starts_with("llvm.")) continue;
        global.setLinkage(llvm::GlobalValue::InternalLinkage);
    }
}

std::unique_ptr<llvm::Module> translateToLLVMIR(mlir::ModuleOp module,
                                                llvm::LLVMContext& llvmContext,
                                                bool usesTasks) {
    std::unique_ptr<llvm::Module> llvmModule =
        mlir::translateModuleToLLVMIR(module, llvmContext, "marlin");
    if (!llvmModule) return nullptr;

    wrapMain(*llvmModule, usesTasks);
    inlineRuntime(*llvmModule);
    annotateForOptimization(*llvmModule);
    return llvmModule;
}

} // namespace marlin
