// ÇALIŞMA ZAMANININ SIK ÇAĞRILAN PARÇALARI, LLVM IR OLARAK
//
// Çalışma zamanı C'dir ve ayrı derlenip programa bağlanır (libmarlinrt.a).
// LLVM, programı optimize ederken onun fonksiyonlarının içini görmez: her
// `len(s)` gerçek bir çağrıdır; bir map araması, anahtarın string olup
// olmadığını her seferinde yeniden sorar; `s == "abc"` karşılaştırmanın
// yalnızca eşitlik için kullanıldığını bilemez. Döngünün içindeki çağrı,
// çevresindeki kodun da optimize edilmesini engeller (çağrı her belleği
// okuyup yazabilir).
//
// Burada, en sık çağrılan küçük fonksiyonların aynı işi yapan LLVM IR
// karşılıkları modüle eklenir; programdaki çağrılar onlara bağlanır. LLVM
// onları programın içine alır (inline) ve programla birlikte optimize eder.
// Bu, "çalışma zamanını programla birlikte optimize etmek"in (LTO)
// taşınabilir biçimidir: çalışma zamanını LLVM bitcode'una derlemek için
// derleyiciyle aynı sürümde bir clang gerekirdi (platformlarda C derleyicisi
// farklıdır: gcc, AppleClang, clang-cl). IR'ı derleyici kendisi üretir.
//
//   marlin_str_len      s ? s->length : 0
//   marlin_str_retain   başvuru sayacını artırır (boş string ve literal hariç)
//   marlin_str_release  azaltır; sıfıra inerse marlin_str_free (C) çağrılır
//   ..._local           aynıları, atomik olmayan işlemlerle (başka iş
//                       parçacığıyla aynı anda çalışamayan kod; bkz.
//                       AST/SemaRefcount.cpp)
//   marlin_str_at       sınır içindeyse baytı okur; değilse C'deki asıl
//                       fonksiyonu çağırır (o hata mesajını yazıp durur)
//   marlin_str_compare  uzunluklar ve memcmp (LLVM memcmp'yi tanır:
//                       sonucu yalnızca eşitlik için kullanılıyorsa bcmp'ye
//                       ya da birkaç karşılaştırmaya indirir)
//   marlin_map_find     tamsayı anahtarlarda tablo araması burada yapılır;
//                       string anahtarlar ve henüz kullanılmamış (anahtar
//                       türü belirlenmemiş) tablolar C'deki asıl fonksiyona
//                       gider. "Yalnızca okur" diye işaretlenir: aynı
//                       aramalar birleşir (bkz. markReadOnly)
//
// Her biri C'deki karşılığıyla aynı sonucu verir; iki taraf aynı veriyi aynı
// atomik işlemlerle kullanır, çalışma zamanının kendi çağrıları (std
// fonksiyonları) C sürümlerini kullanmaya devam eder.
//
// YERLEŞİM
//
// IR, C yapılarının alanlarına adresle (bayt uzaklığıyla) erişir. Uzaklıklar
// aşağıdaki sabitlerdir; C tarafı aynı değerleri _Static_assert ile denetler
// (runtime/marlin_rt.c: MarlinString, runtime/marlin_map.c: Map ve Slot).
// Yapılardan biri değişirse çalışma zamanı derlenmez; burası da
// güncellenmelidir.

#include "RuntimeInline.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"

#include <functional>

namespace marlin {

namespace {

// MarlinString: refs @0, length @8, data @16
constexpr int64_t kStringLength = 8;
constexpr int64_t kStringData = 16;
constexpr int64_t kStringLiteral = -1;
// Map: slots @0, capacity @8, is_string @32
constexpr int64_t kMapCapacity = 8;
constexpr int64_t kMapIsString = 32;
// Slot (32 bayt): hash @0, key @8, row @16, state @24
constexpr int64_t kSlotSize = 32;
constexpr int64_t kSlotKey = 8;
constexpr int64_t kSlotRow = 16;
constexpr int64_t kSlotState = 24;
constexpr int32_t kSlotEmpty = 0;
constexpr int32_t kSlotFull = 1;

class RuntimeBuilder {
public:
    explicit RuntimeBuilder(llvm::Module& module)
        : module(module), context(module.getContext()), b(context),
          i8(b.getInt8Ty()), i32(b.getInt32Ty()), i64(b.getInt64Ty()), ptr(b.getPtrTy()),
          voidTy(b.getVoidTy()) {}

    void run() {
        replace("marlin_str_len", llvm::FunctionType::get(i64, {i64}, false),
                [&](llvm::Function*) { return lengthFunction(); });
        replace("marlin_str_retain", llvm::FunctionType::get(voidTy, {i64}, false),
                [&](llvm::Function* runtime) { return build("str_retain", runtime, &RuntimeBuilder::buildRetain); });
        replace("marlin_str_release", llvm::FunctionType::get(voidTy, {i64}, false),
                [&](llvm::Function* runtime) { return build("str_release", runtime, &RuntimeBuilder::buildRelease); });
        replace("marlin_str_retain_local", llvm::FunctionType::get(voidTy, {i64}, false),
                [&](llvm::Function* runtime) { return build("str_retain_local", runtime, &RuntimeBuilder::buildRetainLocal); });
        replace("marlin_str_release_local", llvm::FunctionType::get(voidTy, {i64}, false),
                [&](llvm::Function* runtime) { return build("str_release_local", runtime, &RuntimeBuilder::buildReleaseLocal); });
        replace("marlin_str_at", llvm::FunctionType::get(i32, {i64, i64, i32}, false),
                [&](llvm::Function* runtime) { return build("str_at", runtime, &RuntimeBuilder::buildStringAt); });
        replace("marlin_str_compare", llvm::FunctionType::get(i32, {i64, i64}, false),
                [&](llvm::Function* runtime) { return build("str_compare", runtime, &RuntimeBuilder::buildCompare); });
        replace("marlin_map_find", llvm::FunctionType::get(i64, {i64, i64, i32}, false),
                [&](llvm::Function* runtime) {
                    llvm::Function* find = build("map_find", runtime, &RuntimeBuilder::buildMapFind);
                    markReadOnly(find, runtime);
                    return find;
                });
    }

private:
    // runtime: C'deki fonksiyonun bildirimi (yavaş yol onu çağırabilir).
    using Body = void (RuntimeBuilder::*)(llvm::Function* function, llvm::Function* runtime);

    // Programdaki `name` çağrılarını `make`in verdiği IR fonksiyonuna bağlar.
    // Bildirimin türü beklenenden farklıysa (derleyici başka bir imzayla
    // çağırıyorsa) dokunulmaz: çağrı C fonksiyonuna gitmeye devam eder.
    void replace(llvm::StringRef name, llvm::FunctionType* type,
                 const std::function<llvm::Function*(llvm::Function* runtime)>& make) {
        llvm::Function* runtime = module.getFunction(name);
        if (!runtime || !runtime->isDeclaration() || runtime->use_empty()) return;
        if (runtime->getFunctionType() != type) return;
        // Önce programdaki çağrılar ayrılır: IR fonksiyonunun yavaş yolu C
        // fonksiyonunu çağırabilir; o çağrı taşınmamalı.
        llvm::Function* placeholder =
            llvm::Function::Create(type, llvm::GlobalValue::InternalLinkage, "", module);
        runtime->replaceAllUsesWith(placeholder);
        llvm::Function* inlined = make(runtime);
        placeholder->replaceAllUsesWith(inlined);
        placeholder->eraseFromParent();
        if (runtime->use_empty()) runtime->eraseFromParent();
    }

    // Map araması belleğe yazmaz. LLVM, arada belleğe yazılmayan iki aynı
    // aramayı (aynı tablo, aynı anahtar) tek aramaya indirir:
    //
    //   if has(m, k) { m[k] = m[k] + 1; } else { m[k] = 1; }
    //
    // üç arama yapardı; bir arama kalır. Bunun için çağrı programın içine
    // alınmaz (içine alınmış iki arama döngüsünü LLVM birleştiremez).
    // willreturn verilmez: başlatılmamış map'te C fonksiyonu programı durdurur;
    // sonucu kullanılmayan arama da bu yüzden silinmez.
    void markReadOnly(llvm::Function* function, llvm::Function* runtime) {
        function->setOnlyReadsMemory();
        function->addFnAttr(llvm::Attribute::NoInline);
        runtime->setOnlyReadsMemory();
    }

    llvm::Function* build(llvm::StringRef name, llvm::Function* runtime, Body body) {
        llvm::Function* function = llvm::Function::Create(
            runtime->getFunctionType(), llvm::GlobalValue::InternalLinkage, "marlin.rt." + name, module);
        (this->*body)(function, runtime);
        return function;
    }

    llvm::BasicBlock* block(llvm::Function* function, const char* name) {
        return llvm::BasicBlock::Create(context, name, function);
    }

    llvm::Constant* constant(llvm::Type* type, int64_t value) {
        return llvm::ConstantInt::get(type, static_cast<uint64_t>(value), /*isSigned=*/true);
    }

    // handle + offset (handle, çalışma zamanının i64 olarak taşıdığı adres)
    llvm::Value* field(llvm::Value* handle, int64_t offset) {
        llvm::Value* base = b.CreateIntToPtr(handle, ptr);
        return offset ? b.CreateConstInBoundsGEP1_64(i8, base, offset) : base;
    }

    llvm::LoadInst* load(llvm::Type* type, llvm::Value* address) {
        return b.CreateAlignedLoad(type, address, llvm::Align(type == i8 ? 1 : type == i32 ? 4 : 8));
    }

    // Çalışma zamanı hatasına giden yol nadirdir.
    llvm::MDNode* unlikelySecond() { return llvm::MDBuilder(context).createBranchWeights(2000, 1); }

    // --- Stringler ---

    // s ? s->length : 0. Diğer IR fonksiyonları da bunu çağırır.
    llvm::Function* lengthFunction() {
        if (length) return length;
        // (Başka bir fonksiyonun gövdesi kurulurken ilk kez istenebilir.)
        llvm::IRBuilderBase::InsertPointGuard keep(b);
        length = llvm::Function::Create(llvm::FunctionType::get(i64, {i64}, false),
                                        llvm::GlobalValue::InternalLinkage, "marlin.rt.str_len", module);
        llvm::Value* s = length->getArg(0);
        llvm::BasicBlock* entry = block(length, "entry");
        llvm::BasicBlock* full = block(length, "full");
        llvm::BasicBlock* empty = block(length, "empty");
        b.SetInsertPoint(entry);
        b.CreateCondBr(b.CreateICmpEQ(s, constant(i64, 0)), empty, full);
        b.SetInsertPoint(full);
        b.CreateRet(load(i64, field(s, kStringLength)));
        b.SetInsertPoint(empty);
        b.CreateRet(constant(i64, 0));
        return length;
    }

    llvm::Value* stringLength(llvm::Value* s) { return b.CreateCall(lengthFunction(), {s}); }

    // Sayacın okunması: başka iş parçacıkları aynı anda atomik olarak
    // değiştirebilir; okuma da atomik (sırasız) olmalıdır.
    llvm::Value* loadRefs(llvm::Value* address) {
        llvm::LoadInst* refs = load(i64, address);
        refs->setAtomic(llvm::AtomicOrdering::Monotonic);
        return refs;
    }

    void buildRetain(llvm::Function* function, llvm::Function*) { buildCount(function, true, true); }
    void buildRelease(llvm::Function* function, llvm::Function*) { buildCount(function, false, true); }
    void buildRetainLocal(llvm::Function* function, llvm::Function*) { buildCount(function, true, false); }
    void buildReleaseLocal(llvm::Function* function, llvm::Function*) { buildCount(function, false, false); }

    // Boş string (0) ve literal (sayaç -1) sayılmaz. `atomic`: başka iş
    // parçacıkları da aynı anda değiştirebilir. Değilse (sıralı kod; bkz.
    // AST/SemaRefcount.cpp) sıradan okuma ve yazma: LLVM birbirini götüren
    // artırma / azaltmaları siler.
    void buildCount(llvm::Function* function, bool increment, bool atomic) {
        llvm::Value* s = function->getArg(0);
        llvm::BasicBlock* entry = block(function, "entry");
        llvm::BasicBlock* check = block(function, "check");
        llvm::BasicBlock* count = block(function, "count");
        llvm::BasicBlock* done = block(function, "done");
        b.SetInsertPoint(entry);
        b.CreateCondBr(b.CreateICmpEQ(s, constant(i64, 0)), done, check);
        b.SetInsertPoint(check);
        llvm::Value* refs = field(s, 0);
        llvm::Value* current = atomic ? loadRefs(refs) : load(i64, refs);
        b.CreateCondBr(b.CreateICmpEQ(current, constant(i64, kStringLiteral)), done, count);
        b.SetInsertPoint(count);
        if (increment) {
            if (atomic)
                b.CreateAtomicRMW(llvm::AtomicRMWInst::Add, refs, constant(i64, 1), llvm::MaybeAlign(8),
                                  llvm::AtomicOrdering::Monotonic);
            else
                b.CreateAlignedStore(b.CreateAdd(current, constant(i64, 1)), refs, llvm::Align(8));
            b.CreateBr(done);
        } else {
            llvm::Value* before = current;
            if (atomic)
                before = b.CreateAtomicRMW(llvm::AtomicRMWInst::Sub, refs, constant(i64, 1),
                                           llvm::MaybeAlign(8), llvm::AtomicOrdering::AcquireRelease);
            else
                b.CreateAlignedStore(b.CreateSub(current, constant(i64, 1)), refs, llvm::Align(8));
            // Son başvuru: bellek C'de bırakılır.
            llvm::BasicBlock* release = block(function, "free");
            b.CreateCondBr(b.CreateICmpEQ(before, constant(i64, 1)), release, done);
            b.SetInsertPoint(release);
            llvm::FunctionCallee free =
                module.getOrInsertFunction("marlin_str_free", llvm::FunctionType::get(voidTy, {i64}, false));
            b.CreateCall(free, {s});
            b.CreateBr(done);
        }
        b.SetInsertPoint(done);
        b.CreateRetVoid();
    }

    void buildStringAt(llvm::Function* function, llvm::Function* runtime) {
        llvm::Value* s = function->getArg(0);
        llvm::Value* index = function->getArg(1);
        llvm::Value* line = function->getArg(2);
        llvm::BasicBlock* entry = block(function, "entry");
        llvm::BasicBlock* fast = block(function, "fast");
        llvm::BasicBlock* slow = block(function, "slow");
        b.SetInsertPoint(entry);
        // İşaretsiz karşılaştırma negatif indeksleri de dışarıda bırakır; boş
        // stringin uzunluğu 0'dır, ona hiçbir indeks uymaz.
        b.CreateCondBr(b.CreateICmpULT(index, stringLength(s)), fast, slow, unlikelySecond());
        b.SetInsertPoint(fast);
        llvm::Value* byte = load(i8, b.CreateInBoundsGEP(i8, field(s, kStringData), {index}));
        b.CreateRet(b.CreateZExt(byte, i32));
        b.SetInsertPoint(slow);
        b.CreateRet(b.CreateCall(runtime, {s, index, line}));
    }

    // Sözlük sırası: negatif a < b, sıfır eşit, pozitif a > b (C ile aynı:
    // -1, 0, 1).
    void buildCompare(llvm::Function* function, llvm::Function*) {
        llvm::Value* a = function->getArg(0);
        llvm::Value* c = function->getArg(1);
        llvm::BasicBlock* entry = block(function, "entry");
        llvm::BasicBlock* bytes = block(function, "bytes");
        llvm::BasicBlock* differ = block(function, "differ");
        llvm::BasicBlock* byLength = block(function, "by_length");
        b.SetInsertPoint(entry);
        llvm::Value* la = stringLength(a);
        llvm::Value* lc = stringLength(c);
        llvm::Value* shorter = b.CreateICmpSLT(la, lc);
        llvm::Value* common = b.CreateSelect(shorter, la, lc);
        // Ortak uzunluk 0 ise baytlara bakılmaz (boş stringin adresi 0'dır).
        b.CreateCondBr(b.CreateICmpEQ(common, constant(i64, 0)), byLength, bytes);
        b.SetInsertPoint(bytes);
        llvm::FunctionCallee memcmp =
            module.getOrInsertFunction("memcmp", llvm::FunctionType::get(i32, {ptr, ptr, i64}, false));
        llvm::Value* order = b.CreateCall(memcmp, {field(a, kStringData), field(c, kStringData), common});
        b.CreateCondBr(b.CreateICmpEQ(order, constant(i32, 0)), byLength, differ);
        b.SetInsertPoint(differ);
        b.CreateRet(b.CreateSelect(b.CreateICmpSLT(order, constant(i32, 0)), constant(i32, -1), constant(i32, 1)));
        b.SetInsertPoint(byLength);
        llvm::Value* longer = b.CreateZExt(b.CreateICmpSGT(la, lc), i32);
        b.CreateRet(b.CreateSelect(shorter, constant(i32, -1), longer));
    }

    // --- Map ---

    // runtime/marlin_map.c, hash_int (splitmix64'ün son adımı)
    llvm::Value* hashInt(llvm::Value* key) {
        llvm::Value* z = b.CreateAdd(key, constant(i64, static_cast<int64_t>(0x9E3779B97F4A7C15ULL)));
        z = b.CreateMul(b.CreateXor(z, b.CreateLShr(z, 30)), constant(i64, static_cast<int64_t>(0xBF58476D1CE4E5B9ULL)));
        z = b.CreateMul(b.CreateXor(z, b.CreateLShr(z, 27)), constant(i64, static_cast<int64_t>(0x94D049BB133111EBULL)));
        return b.CreateXor(z, b.CreateLShr(z, 31));
    }

    // Satır numarası ya da -1. Tamsayı anahtarlarda iki anahtar ancak
    // değerleri aynıysa eşittir (C'deki keys_equal); hash karşılaştırması
    // gerekmez. Silinmiş yuvalar atlanır, boş yuva aramayı bitirir.
    void buildMapFind(llvm::Function* function, llvm::Function* runtime) {
        llvm::Value* handle = function->getArg(0);
        llvm::Value* key = function->getArg(1);
        llvm::Value* isString = function->getArg(2);
        llvm::BasicBlock* entry = block(function, "entry");
        llvm::BasicBlock* header = block(function, "header");
        llvm::BasicBlock* start = block(function, "start");
        llvm::BasicBlock* probe = block(function, "probe");
        llvm::BasicBlock* next = block(function, "next");
        llvm::BasicBlock* found = block(function, "found");
        llvm::BasicBlock* missing = block(function, "missing");
        llvm::BasicBlock* slow = block(function, "slow");

        // String anahtar ya da başlatılmamış map (0; C hata mesajı verir):
        // C'deki fonksiyon.
        b.SetInsertPoint(entry);
        llvm::Value* intKey = b.CreateICmpEQ(isString, constant(i32, 0));
        llvm::Value* hasMap = b.CreateICmpNE(handle, constant(i64, 0));
        b.CreateCondBr(b.CreateAnd(intKey, hasMap), header, slow, unlikelySecond());

        // Anahtar türü henüz belirlenmemiş (-1): C belirler.
        b.SetInsertPoint(header);
        llvm::Value* kind = load(i32, field(handle, kMapIsString));
        b.CreateCondBr(b.CreateICmpEQ(kind, constant(i32, 0)), start, slow, unlikelySecond());

        b.SetInsertPoint(start);
        llvm::Value* slots = load(ptr, field(handle, 0));
        llvm::Value* mask = b.CreateSub(load(i64, field(handle, kMapCapacity)), constant(i64, 1));
        llvm::Value* first = b.CreateAnd(hashInt(key), mask);
        b.CreateBr(probe);

        b.SetInsertPoint(probe);
        llvm::PHINode* index = b.CreatePHI(i64, 2, "index");
        index->addIncoming(first, start);
        llvm::Value* slot = b.CreateInBoundsGEP(i8, slots, {b.CreateMul(index, constant(i64, kSlotSize))});
        llvm::Value* state = load(i32, b.CreateConstInBoundsGEP1_64(i8, slot, kSlotState));
        llvm::Value* slotKey = load(i64, b.CreateConstInBoundsGEP1_64(i8, slot, kSlotKey));
        llvm::Value* match = b.CreateAnd(b.CreateICmpEQ(state, constant(i32, kSlotFull)),
                                         b.CreateICmpEQ(slotKey, key));
        llvm::BasicBlock* notMatch = block(function, "not_match");
        b.CreateCondBr(match, found, notMatch);

        b.SetInsertPoint(notMatch);
        b.CreateCondBr(b.CreateICmpEQ(state, constant(i32, kSlotEmpty)), missing, next);

        b.SetInsertPoint(next);
        llvm::Value* following = b.CreateAnd(b.CreateAdd(index, constant(i64, 1)), mask);
        index->addIncoming(following, next);
        b.CreateBr(probe);

        b.SetInsertPoint(found);
        b.CreateRet(load(i64, b.CreateConstInBoundsGEP1_64(i8, slot, kSlotRow)));
        b.SetInsertPoint(missing);
        b.CreateRet(constant(i64, -1));
        b.SetInsertPoint(slow);
        b.CreateRet(b.CreateCall(runtime, {handle, key, isString}));
    }

    llvm::Module& module;
    llvm::LLVMContext& context;
    llvm::IRBuilder<> b;
    llvm::Type* i8;
    llvm::Type* i32;
    llvm::Type* i64;
    llvm::PointerType* ptr;
    llvm::Type* voidTy;
    llvm::Function* length = nullptr;
};

} // namespace

void inlineRuntime(llvm::Module& module) { RuntimeBuilder(module).run(); }

} // namespace marlin
