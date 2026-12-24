#ifndef NATIVECODEGEN_H
#define NATIVECODEGEN_H

#include <memory>
#include <string>
#include <vector>

#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"

// ---------------------------------------------------------------------------
// LLVM IR → makine kodu (derleyicinin çalıştığı makine için)
//
//   llvm::Module ──configure──▶ ──optimize──▶ ──emitObject──▶ .o ──link──▶ çalıştırılabilir
// ---------------------------------------------------------------------------
namespace marlin {

class NativeCodegen {
    std::unique_ptr<llvm::TargetMachine> targetMachine;
    unsigned optLevel;
    // Döngülü fonksiyonların x86-64-v3 kopyası üretilip çalışırken seçilir
    // (bkz. CpuDispatch.h).
    bool cpuDispatch;

    NativeCodegen(std::unique_ptr<llvm::TargetMachine> tm, unsigned level, bool dispatch)
        : targetMachine(std::move(tm)), optLevel(level), cpuDispatch(dispatch) {}

public:
    /// optLevel: 0..3 (-O0 .. -O3).
    /// cpu: programın çalışacağı işlemci (--cpu). Boşsa taşınabilir varsayılan
    /// (defaultCpu); "native" derleyicinin çalıştığı makinenin işlemcisi ve
    /// özellikleri; ya da LLVM'in tanıdığı bir ad (x86-64-v3, znver4, apple-m2
    /// ...). Başarısızsa nullptr döner, `error` dolar.
    static std::unique_ptr<NativeCodegen> create(unsigned optLevel, const std::string& cpu,
                                                 std::string& error);

    /// --cpu verilmediğinde kullanılan işlemci: o platformun her makinesinde
    /// çalışan en yeni kuşak (x86-64: generic, Apple silicon: apple-m1).
    static std::string defaultCpu();

    /// Modüle hedef üçlüsünü ve veri yerleşimini, fonksiyonlara hedef
    /// işlemciyi yazar; varsayılan hedefte döngülü fonksiyonları işlemciye
    /// göre seçilen iki sürüme ayırır. Diğer adımlardan önce çağrılmalı.
    void configure(llvm::Module& module);

    /// LLVM'in standart hattını çalıştırır. -O0'da optimizasyon yapılmaz,
    /// yalnızca zorunlu indirmeler (coroutine'ler) uygulanır.
    void optimize(llvm::Module& module);

    /// Modülü nesne dosyası (.o) olarak yazar.
    bool emitObject(llvm::Module& module, const std::string& path, std::string& error);

    /// Nesne dosyasını sistemin C derleyicisi (Linux/macOS'ta cc, Windows'ta
    /// clang) ile bağlayıp çalıştırılabilir dosya üretir; C çalışma zamanı ve
    /// platformun sistem kütüphaneleri böylece otomatik eklenir.
    /// `runtimeLib`: marlin çalışma zamanı kütüphanesi (runtimeLibraryName()).
    /// `needsGpu`: program GPU'da çalışan kod içeriyor (macOS'ta MoltenVK
    /// programın yanına kopyalanır).
    /// `sideLibraries`: programın çalışırken yüklediği dış C kütüphaneleri
    /// (ör. "libpq.dll"). Yalnızca Windows'ta anlamlıdır: orada sistemde
    /// bulunmazlar, derleyicinin yanındaki (paketteki) kopyaları
    /// bağımlılıklarıyla birlikte programın yanına konur.
    static bool link(const std::string& objectPath, const std::string& runtimeLib,
                     const std::string& exePath, bool needsGpu,
                     const std::vector<std::string>& sideLibraries, std::string& error);

    /// Çalışma zamanı kütüphanesinin yolunu bulur: önce MARLIN_RUNTIME ortam
    /// değişkeni, sonra derleyicinin yanındaki dosya, sonra kurulu paket
    /// (packageLibraryDir), en son (geliştirme derlemesinde) derleme sırasında
    /// gömülen yol. Bulunamazsa boş döner.
    static std::string findRuntimeLibrary(const char* argv0);

    /// Derleyici kurulu bir paketten çalışıyorsa paketin kütüphane dizini:
    /// derleyici <önek>/bin içindeyse <önek>/lib/marlin (çalışma zamanı, std,
    /// programlara bağlanan paylaşımlı kütüphaneler). Yoksa boş döner.
    static std::string packageLibraryDir();

    /// Bağlayıcı olarak kullanılan C derleyicisi sürücüsü (Linux/macOS: cc,
    /// clang, gcc; Windows: clang; PATH'te yoksa LLVM'in ve Visual Studio'nun
    /// kurulum yerleri). Bulunamazsa boş döner, `error` dolar.
    static std::string findLinker(std::string& error);

    /// Çalışma zamanı kütüphanesinin dosya adı: libmarlinrt.a (Linux, macOS,
    /// MinGW), marlinrt.lib (Windows / MSVC).
    static const char* runtimeLibraryName();

    /// -o verilmezse üretilen dosyanın adı: a.out, Windows'ta a.exe.
    static const char* defaultExecutableName();
};

} // namespace marlin

#endif //NATIVECODEGEN_H
