#pragma once

namespace llvm {
class Module;
}

namespace marlin {

// Sık çağrılan küçük çalışma zamanı fonksiyonlarının (string uzunluğu, başvuru
// sayacı, string indeksi ve karşılaştırması, tamsayı anahtarlı map araması)
// LLVM IR karşılıklarını modüle ekler; programdaki çağrılar onlara bağlanır.
// Ayrıntılar: RuntimeInline.cpp.
void inlineRuntime(llvm::Module& module);

} // namespace marlin
