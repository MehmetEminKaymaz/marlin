// marlin çalışma zamanı kütüphanesi (libmarlinrt.a)
//
// Derlenen her marlin programına bağlanır. Dilin MLIR'de karşılığı olmayan
// işlemleri (çıktı, stringler ve çalışma zamanı hata mesajları) burada, C ile yazılır. Derleyici bu
// fonksiyonlara çağrı üretir (bkz. MLIRBackend/MLIRBuiltinManager.cpp);
// imzalar iki tarafta aynı olmalıdır.
//
// Argümanlar bilerek en az 32 bit genişliğindedir: daha dar tamsayıların
// çağrı sırasında nasıl genişletileceği platforma bağlıdır.
//
// İşletim sistemine dokunan her şey platform.h üzerinden gider.

#include "marlin_rt.h"
#include "platform.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// --- Çalışma zamanı hataları ---
// Program devam edemeyecek bir hata yaptığında (sınır dışı indeks gibi) mesaj
// yazıp 1 koduyla çıkar. Önce stdout boşaltılır ki o ana kadarki çıktı kaybolmasın.

// Çıkış mr_exit_now iledir (exit değil): exit, program kapanırken çalışan
// temizlik kodlarını çağırır; paralel döngülerin iş parçacığı havuzu orada
// bütün iş parçacıklarının bitmesini bekler ve hata yapan iş parçacığı hiç
// bitmeyeceği için program kilitlenebilir.
_Noreturn static void fail(void) {
    fflush(stdout);
    fflush(stderr);
    mr_exit_now(1);
}

// Her hata fonksiyonunun ilk işi. Paralel döngüde birden çok iş parçacığı aynı
// anda hata yapabilir: stderr kilitlenir ve bir daha bırakılmaz, böylece
// yalnızca ilk hatanın mesajı yazılır (diğerleri program çıkana kadar bekler).
static void begin_panic(void) {
    mr_lock_stream(stderr);
    fflush(stdout);
}

_Noreturn void marlin_panic_index(int64_t index, int64_t length, int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): liste indeksi sinir disinda (indeks %lld, uzunluk %lld)\n",
            (int)line, (long long)index, (long long)length);
    fail();
}

_Noreturn void marlin_panic_pop(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): bos listeden pop yapilamaz\n", (int)line);
    fail();
}

// Matris hata mesajlarındaki sayılar (şekiller, indeksler) boyut sayısına göre
// değişir. Derleyici onları hata fonksiyonundan hemen önce marlin_report_push
// ile tek tek bildirir; iki ayrı liste tutulur (slot 0 ve 1). Listeler iş
// parçacığına özeldir: paralel döngüde iki iş parçacığının sayıları karışmaz.
#define REPORT_MAX 16
static _Thread_local long long report_values[2][REPORT_MAX];
static _Thread_local int report_count[2];

void marlin_report_push(int64_t slot, int64_t value) {
    int s = slot != 0;
    if (report_count[s] < REPORT_MAX) report_values[s][report_count[s]++] = (long long)value;
}

// Listeyi verilen ayraçla yazar: "2x3x4" ya da "1, 2".
static void report_print(int slot, const char* separator) {
    for (int i = 0; i < report_count[slot]; ++i)
        fprintf(stderr, "%s%lld", i ? separator : "", report_values[slot][i]);
}

// slot 0: indeksler, slot 1: boyut uzunlukları
_Noreturn void marlin_panic_matrix_index(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): matris indeksi sinir disinda (indeks [", (int)line);
    report_print(0, ", ");
    fputs("], boyut ", stderr);
    report_print(1, "x");
    fputs(")\n", stderr);
    fail();
}

// slot 0 ve 1: iki matrisin şekilleri
_Noreturn void marlin_panic_shape(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): matris boyutlari uyusmuyor (", (int)line);
    report_print(0, "x");
    fputs(" ve ", stderr);
    report_print(1, "x");
    fputs(")\n", stderr);
    fail();
}

// slot 0: her boyutun [başlangıç, bitiş) çifti, slot 1: boyut uzunlukları
_Noreturn void marlin_panic_slice(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): dilim sinir disinda ([", (int)line);
    for (int i = 0; i + 1 < report_count[0]; i += 2)
        fprintf(stderr, "%s%lld:%lld", i ? ", " : "", report_values[0][i], report_values[0][i + 1]);
    fputs("], boyut ", stderr);
    report_print(1, "x");
    fputs(")\n", stderr);
    fail();
}

// slot 0: eski şekil, slot 1: istenen şekil
_Noreturn void marlin_panic_reshape(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): reshape eleman sayisini degistiremez (", (int)line);
    report_print(0, "x");
    fputs(" -> ", stderr);
    report_print(1, "x");
    fputs(")\n", stderr);
    fail();
}

_Noreturn void marlin_panic_matmul(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): matmul icin boyutlar uygun degil (", (int)line);
    report_print(0, "x");
    fputs(" ve ", stderr);
    report_print(1, "x");
    fputs("); soldakinin sutun sayisi sagdakinin satir sayisina esit olmali\n", stderr);
    fail();
}

// --- time ---
// Saniye cinsinden zaman. Başlangıç anı belirsizdir (makinenin açılışı);
// yalnızca iki çağrının farkı anlamlıdır. Saat geri gitmez (sistem saati
// değiştirilse bile), bu yüzden süre ölçmeye uygundur.
double marlin_time(void) { return mr_monotonic_seconds(); }

// --- paralel döngü derinliği (bkz. LLVMBackend/NestedParallel.h) ---
// Bu iş parçacığı şu an kaç paralel döngü gövdesinin içinde? Sıfırdan büyükse
// yeni bir paralel döngü işçileri bekletmemek için sıralı çalışır.
static _Thread_local int32_t parallel_depth;

void marlin_parallel_enter(void) { ++parallel_depth; }
void marlin_parallel_exit(void) { --parallel_depth; }
int32_t marlin_parallel_nested(void) { return parallel_depth; }

// --- print ---
//
// Bir print çağrısı birden çok parçadan oluşur (değerler, boşluklar, satır
// sonu). Paralel döngüde iki iş parçacığının parçaları birbirine girmesin diye
// derleyici her print'i marlin_print_begin / marlin_print_end arasına alır;
// stdout bu arada çağıran iş parçacığına kilitlidir. Böylece satırların sırası
// belirsiz olsa da her satır bütün çıkar.

void marlin_print_begin(void) { mr_lock_stream(stdout); }

void marlin_print_end(void) { mr_unlock_stream(stdout); }

void marlin_print_i64(int64_t value) { printf("%lld", (long long)value); }

void marlin_print_u64(uint64_t value) { printf("%llu", (unsigned long long)value); }

void marlin_print_bool(int32_t value) { fputs(value ? "true" : "false", stdout); }

void marlin_print_char(int32_t value) { putchar(value); }

// Kayan nokta değerini, geri okunduğunda aynı değeri veren EN KISA ondalık
// gösterimle `buffer`a yazar (0.1 → "0.1", 1/3 → "0.3333333333333333"). Tam
// sayı değerli sonuçlara ".0" eklenir ki tamsayıdan ayırt edilebilsin.
#define FLOAT_TEXT_MAX 48
//
// En kısa gösterim en fazla 15 (float: 6) basamaksa, değerin 15 (6) basamağa
// yuvarlanmışı tam o gösterimdir (%g sondaki sıfırları atar): normal sayıların
// göreli hatası (2^-53; float: 2^-24) o basamaktaki aralığın yarısından
// küçüktür. Bu yüzden deneme 15'ten (6'dan) başlar: tek tek 1, 2, ... basamak
// denemenin verdiği sonucun aynısı, çoğunlukla tek denemede. Alt normal
// sayılar (göreli hatası büyük) ve inf / nan bütün basamakları dener.
// Hızlı yol (double, 1e-4 <= |v| < 1e15, en fazla 15 anlamlı basamak): en
// az ondalık basamaklı p için m = yuvarla(|v| * 10^p) tamsayısı m / 10^p == |v|
// veriyorsa (iki tam sayının bölümü doğru yuvarlanır: ondalık gösterim geri
// okununca aynı değer çıkar) sonuç m'nin p ondalıkla yazılışıdır. 15 basamağa
// kadar geri okunduğunda aynı değeri veren ondalık her p için tektir (bkz.
// yukarısı), bu yüzden sonuç yavaş yolun verdiğinin aynısıdır; %g'nin bu
// aralıkta üs kullanmayan yazılışı. Olmazsa 0 döner (yavaş yol).
static int format_fixed_fast(char* buffer, double value) {
    static const double powers[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8,
                                    1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19};
    const double magnitude = value < 0 ? -value : value;
    if (!(magnitude >= 1e-4 && magnitude < 1e15)) return 0;
    for (int p = 0; p < 20; ++p) {
        const double scaled = magnitude * powers[p];
        if (scaled >= 1e15) return 0;
        const double m = (double)(int64_t)(scaled + 0.5);
        if (m / powers[p] != magnitude) continue;
        char digits[24];
        int length = 0;
        uint64_t rest = (uint64_t)m;
        do {
            digits[length++] = (char)('0' + rest % 10);
            rest /= 10;
        } while (rest);
        while (length <= p) digits[length++] = '0';  // tam kısımda en az bir basamak
        char* out = buffer;
        if (value < 0) *out++ = '-';
        for (int i = length - 1; i >= p; --i) *out++ = digits[i];
        *out++ = '.';
        if (p == 0) *out++ = '0';
        for (int i = p - 1; i >= 0; --i) *out++ = digits[i];
        *out = '\0';
        return 1;
    }
    return 0;
}

static void format_shortest(char* buffer, double value, int isSingle) {
    if (!isSingle && format_fixed_fast(buffer, value)) return;
    const int maxDigits = isSingle ? 9 : 17;
    const double magnitude = value < 0 ? -value : value;
    const int normal = magnitude >= (isSingle ? 1.17549435e-38 : 2.2250738585072014e-308) &&
                       magnitude <= (isSingle ? 3.40282347e+38 : 1.7976931348623157e+308);
    const int first = normal ? (isSingle ? 6 : 15) : 1;
    for (int digits = value == 0 ? 1 : first; digits <= maxDigits; ++digits) {
        snprintf(buffer, 40, "%.*g", digits, value);
        if (isSingle ? strtof(buffer, NULL) == (float)value
                     : strtod(buffer, NULL) == value)
            break;
    }
    // %g, basamak sayısı azsa büyük sayıları üslü yazar (4000 → "4e+03").
    // 10^16'ya kadar olan sayılar açık yazılır; üslü gösterim yalnızca çok
    // büyük ve çok küçük sayılara kalır.
    const char* exponent = strchr(buffer, 'e');
    if (exponent && atoi(exponent + 1) > 0 && atoi(exponent + 1) < 16)
        snprintf(buffer, 40, "%.0f", value);

    if (!strpbrk(buffer, ".einf")) strcat(buffer, ".0"); // inf / nan'a dokunma
}

void marlin_print_f64(double value) {
    char buffer[FLOAT_TEXT_MAX];
    format_shortest(buffer, value, 0);
    fputs(buffer, stdout);
}

void marlin_print_f32(float value) {
    char buffer[FLOAT_TEXT_MAX];
    format_shortest(buffer, value, 1);
    fputs(buffer, stdout);
}

// --- string ---
//
// String, başında bir başlık bulunan bellek bloğudur; değeri bu bloğun
// adresidir (derleyici onu 64 bitlik bir tamsayı olarak taşır):
//
//   [ refs | length | baytlar ... | \0 ]
//
//   refs    başvuru sayısı: stringi kaç yerin (değişken, liste elemanı, deyimin
//           geçicisi ...) tuttuğu. Sıfıra inince bellek geri verilir.
//           -1: kaynak koddaki bir literal (programın sabit verisidir; sayılmaz
//           ve asla bırakılmaz).
//   length  bayt sayısı (sondaki \0 hariç). Metin UTF-8'dir; uzunluk ve
//           indeksler bayt sayar.
//
// Derleyici literalleri aynı düzende üretir (bkz. MLIRGeneratorExpr.cpp,
// StringLiteral); iki taraf uyumlu olmalıdır.
//
// Stringler DEĞİŞMEZ: her işlem yeni bir string üretir, var olanı değiştirmez.
// Bu yüzden bir stringi kopyalamak adresini kopyalayıp sayacını artırmaktır.
//
// BELLEK — başvuru sayımı
//
// Sayacı derleyicinin ürettiği kod yönetir (bkz. MLIRGeneratorString.cpp):
// string bir yere yazılırken marlin_str_retain, oradan silinirken
// marlin_str_release çağrılır. Buradaki kurallar:
//
//   * String üreten her fonksiyon (birleştirme, str(x), std fonksiyonları)
//     sayacı 1 olan YENİ bir string döndürür; o başvuru çağıranındır.
//   * Fonksiyonlar argümanlarını ödünç alır: sayacı değiştirmez, saklamaz.
//   * Sayaç atomiktir: paralel döngünün yinelemeleri aynı stringi tutabilir.
//     Başka bir iş parçacığıyla aynı anda çalışamayan kod (görev başlatmayan
//     programlarda paralel döngü dışı) atomik olmayan _local sürümleri
//     kullanır (bkz. AST/SemaRefcount.cpp).
//
// 0 adresi boş string sayılır: başlangıç değeri verilmemiş değişkenler ve
// sıfırlanmış dizi elemanları böyledir.
//
// KAPASİTE — yerinde ekleme
//
// Çalışırken ayrılan her stringin bloğundan hemen önce (adresin 8 bayt
// gerisinde) kapasitesi durur: veri için ayrılmış bayt sayısı (sondaki \0
// hariç; uzunluktan büyük ya da ona eşit). marlin_str_append, stringi
// başka tutan yoksa (sayaç 1) eklenen baytları sonuna yazar; yer yetmezse
// kapasite iki katına büyür (döngüde biriktirmek toplamda doğrusal iş olur).
// Değişmezlik bozulmaz: stringi gören tek yer onu değiştirendir. Literallerin
// kapasitesi yoktur; sayaçları sayılmadığı için onlara hiç eklenmez.

typedef struct {
    int64_t refs;
    int64_t length;
    char data[];
} MarlinString;

#define STRING_LITERAL (-1)

// Derleyici bu yapının alanlarına bayt uzaklığıyla erişir: literaller
// (MLIRGeneratorExpr.cpp) ve sık çağrılan string fonksiyonlarının LLVM IR
// karşılıkları (LLVMBackend/RuntimeInline.cpp). Değişirse onlar da değişmeli.
_Static_assert(offsetof(MarlinString, refs) == 0, "RuntimeInline.cpp ile uyumlu olmali");
_Static_assert(offsetof(MarlinString, length) == 8, "RuntimeInline.cpp ile uyumlu olmali");
_Static_assert(offsetof(MarlinString, data) == 16, "RuntimeInline.cpp ile uyumlu olmali");

static const MarlinString* str_of(int64_t handle) { return (const MarlinString*)(intptr_t)handle; }
static int64_t str_length(int64_t handle) { return handle ? str_of(handle)->length : 0; }
static const char* str_data(int64_t handle) { return handle ? str_of(handle)->data : ""; }

// Yaşayan (henüz bırakılmamış) string sayısı. MARLIN_STRING_CHECK ortam
// değişkeni tanımlıysa program biterken sıfır olup olmadığı bildirilir
// (testler sızıntıyı böyle yakalar; bkz. tests/run.sh).
//
// Sayaç yalnızca denetim açıkken tutulur: her ayırma ve bırakmada bütün iş
// parçacıklarının paylaştığı tek bir değişkeni atomik olarak değiştirmek,
// paralel çalışan string kodunda çekirdekleri aynı önbellek satırı için
// yarıştırır.
static int64_t live_strings = 0;

// MARLIN_STRING_CHECK tanımlı mı? (-1: henüz bakılmadı.) İlk string
// ayrılırken bir kez okunur; aynı anda iki iş parçacığı okursa ikisi de aynı
// sonucu yazar.
static int string_check = -1;

static int string_check_enabled(void) {
    int enabled = __atomic_load_n(&string_check, __ATOMIC_RELAXED);
    if (enabled < 0) {
        char* value = mr_getenv("MARLIN_STRING_CHECK");
        enabled = value != NULL;
        free(value);
        __atomic_store_n(&string_check, enabled, __ATOMIC_RELAXED);
    }
    return enabled;
}

static void report_live_strings(void) {
    if (!string_check_enabled()) return;
    const int64_t live = __atomic_load_n(&live_strings, __ATOMIC_RELAXED);
    if (live != 0) fprintf(stderr, "string denetimi: %lld string birakilmadi\n", (long long)live);
}

__attribute__((destructor)) static void report_at_exit(void) { report_live_strings(); }

// Görev başlatan programlarda main bittiğinde süreç buradan kapanır: hâlâ
// çalışan görevler beklenmez (bkz. LLVMBackend/LLVMLowering.cpp, wrapMain).
// Sıradan çıkış (exit) kapanış kodlarını çalıştırırdı; görevlerin iş
// parçacığı havuzu orada kuyruktaki bütün görevlerin bitmesini bekler.
void marlin_rt_exit(int32_t code) {
    report_live_strings();
    fflush(stdout);
    fflush(stderr);
    mr_exit_now(code);
}

// Kapasite alanı: bloğun önündeki 8 bayt.
#define STRING_PREFIX ((size_t)sizeof(int64_t))

static int64_t* capacity_of(MarlinString* s) { return (int64_t*)(void*)((char*)s - STRING_PREFIX); }

// En az `capacity` baytlık veri için ayrılacak toplam boyut. malloc zaten 16
// baytın katlarıyla ayırır; artan kısım da kapasiteye katılır.
static size_t string_block_size(int64_t* capacity) {
    const size_t fixed = STRING_PREFIX + sizeof(MarlinString) + 1;
    const size_t total = (fixed + (size_t)*capacity + 15) & ~(size_t)15;
    *capacity = (int64_t)(total - fixed);
    return total;
}

static _Noreturn void string_out_of_memory(void) {
    begin_panic();
    fputs("calisma zamani hatasi: string icin bellek ayrilamadi\n", stderr);
    fail();
}

// `length` baytlık yeni bir string ayırır; içeriğini çağıran doldurur.
static MarlinString* str_alloc(int64_t length) {
    int64_t capacity = length;
    char* block = malloc(string_block_size(&capacity));
    if (!block) string_out_of_memory();
    MarlinString* s = (MarlinString*)(void*)(block + STRING_PREFIX);
    *capacity_of(s) = capacity;
    s->refs = 1;
    if (string_check_enabled()) __atomic_add_fetch(&live_strings, 1, __ATOMIC_RELAXED);
    s->length = length;
    s->data[length] = '\0';
    return s;
}

static int64_t str_from_bytes(const char* data, int64_t length) {
    MarlinString* s = str_alloc(length);
    memcpy(s->data, data, (size_t)length);
    return (int64_t)(intptr_t)s;
}

static int64_t str_from_text(const char* text) { return str_from_bytes(text, (int64_t)strlen(text)); }

void marlin_print_str(int64_t s) { fwrite(str_data(s), 1, (size_t)str_length(s), stdout); }

int64_t marlin_str_len(int64_t s) { return str_length(s); }

// Stringi tutan yeni bir yer daha var. (Boş string ve literaller sayılmaz.)
void marlin_str_retain(int64_t s) {
    if (!s || str_of(s)->refs == STRING_LITERAL) return;
    __atomic_add_fetch(&((MarlinString*)(intptr_t)s)->refs, 1, __ATOMIC_RELAXED);
}

// Sayacı sıfıra inmiş stringin belleği. (Derleyicinin ürettiği
// marlin_str_release karşılığı da bunu çağırır; bkz. RuntimeInline.cpp.)
void marlin_str_free(int64_t s) {
    if (string_check_enabled()) __atomic_sub_fetch(&live_strings, 1, __ATOMIC_RELAXED);
    free(capacity_of((MarlinString*)(intptr_t)s));
}

// Stringi tutan yerlerden biri onu bıraktı; kimse kalmadıysa bellek geri verilir.
void marlin_str_release(int64_t s) {
    if (!s || str_of(s)->refs == STRING_LITERAL) return;
    if (__atomic_sub_fetch(&((MarlinString*)(intptr_t)s)->refs, 1, __ATOMIC_ACQ_REL) != 0) return;
    marlin_str_free(s);
}

// Aynıları, atomik olmayan işlemlerle: başka bir iş parçacığıyla aynı anda
// çalışamayan derlenmiş kod bunları çağırır (bkz. AST/SemaRefcount.cpp; derleyici
// normalde IR karşılıklarını kullanır, LLVMBackend/RuntimeInline.cpp).
void marlin_str_retain_local(int64_t s) {
    if (!s || str_of(s)->refs == STRING_LITERAL) return;
    ++((MarlinString*)(intptr_t)s)->refs;
}

void marlin_str_release_local(int64_t s) {
    if (!s || str_of(s)->refs == STRING_LITERAL) return;
    if (--((MarlinString*)(intptr_t)s)->refs != 0) return;
    marlin_str_free(s);
}

// a + b
int64_t marlin_str_concat(int64_t a, int64_t b) {
    const int64_t la = str_length(a), lb = str_length(b);
    MarlinString* s = str_alloc(la + lb);
    memcpy(s->data, str_data(a), (size_t)la);
    memcpy(s->data + la, str_data(b), (size_t)lb);
    return (int64_t)(intptr_t)s;
}

// a + b; a'nın başvurusu bu fonksiyona devredilir, sonucun başvurusu
// çağıranındır. a'yı başka tutan yoksa b onun sonuna eklenir (bkz. KAPASİTE);
// tutan varsa (ya da a literalse) yeni bir string üretilir, a bırakılır.
// Derleyici `a + b + c` içindeki `a + b` (deyimin geçicisi) ve `s = s + x`
// (s yerel değişken) için kullanır (bkz. MLIRGeneratorString.cpp).
int64_t marlin_str_append(int64_t a, int64_t b) {
    const int64_t lb = str_length(b);
    if (lb == 0) return a;
    // (b == a: a'nın belleği taşınabilir, b'nin baytları ondan okunuyor.)
    if (a && a != b && __atomic_load_n(&str_of(a)->refs, __ATOMIC_ACQUIRE) == 1) {
        MarlinString* s = (MarlinString*)(intptr_t)a;
        const int64_t la = s->length;
        if (la + lb > *capacity_of(s)) {
            int64_t capacity = *capacity_of(s) * 2;
            if (capacity < la + lb) capacity = la + lb;
            char* block = realloc(capacity_of(s), string_block_size(&capacity));
            if (!block) string_out_of_memory();
            s = (MarlinString*)(void*)(block + STRING_PREFIX);
            *capacity_of(s) = capacity;
        }
        memcpy(s->data + la, str_data(b), (size_t)lb);
        s->length = la + lb;
        s->data[la + lb] = '\0';
        return (int64_t)(intptr_t)s;
    }
    const int64_t result = marlin_str_concat(a, b);
    marlin_str_release(a);
    return result;
}

// Sözlük sırası (bayt bayt): negatif a < b, sıfır eşit, pozitif a > b.
int32_t marlin_str_compare(int64_t a, int64_t b) {
    const int64_t la = str_length(a), lb = str_length(b);
    const int order = memcmp(str_data(a), str_data(b), (size_t)(la < lb ? la : lb));
    if (order != 0) return order < 0 ? -1 : 1;
    return la < lb ? -1 : la > lb;
}

// s[i] — i. bayt
int32_t marlin_str_at(int64_t s, int64_t index, int32_t line) {
    if (index < 0 || index >= str_length(s)) {
        begin_panic();
        fprintf(stderr, "calisma zamani hatasi (satir %d): string indeksi sinir disinda (indeks %lld, uzunluk %lld)\n",
                (int)line, (long long)index, (long long)str_length(s));
        fail();
    }
    return (unsigned char)str_data(s)[index];
}

// str(x): değerin print ile yazılan hali. Tamsayılar elle yazılır:
// snprintf her çağrıda biçim metnini çözümler ve yerel ayarlara bakar; kısa
// bir sayı için asıl işten birkaç kat uzun sürer.
static int64_t str_from_digits(uint64_t magnitude, int negative) {
    char buffer[24];
    char* const end = buffer + sizeof buffer;
    char* p = end;
    do {
        *--p = (char)('0' + magnitude % 10);
        magnitude /= 10;
    } while (magnitude != 0);
    if (negative) *--p = '-';
    return str_from_bytes(p, (int64_t)(end - p));
}

int64_t marlin_str_from_i64(int64_t value) {
    // (0 - x işaretsiz hesaplanır: en küçük int64'ün mutlak değeri de doğru çıkar.)
    return value < 0 ? str_from_digits(0 - (uint64_t)value, 1) : str_from_digits((uint64_t)value, 0);
}

int64_t marlin_str_from_u64(uint64_t value) { return str_from_digits(value, 0); }

int64_t marlin_str_from_f64(double value) {
    char buffer[FLOAT_TEXT_MAX];
    format_shortest(buffer, value, 0);
    return str_from_text(buffer);
}

int64_t marlin_str_from_f32(float value) {
    char buffer[FLOAT_TEXT_MAX];
    format_shortest(buffer, value, 1);
    return str_from_text(buffer);
}

int64_t marlin_str_from_bool(int32_t value) { return str_from_text(value ? "true" : "false"); }

int64_t marlin_str_from_char(int32_t value) {
    const char c = (char)value;
    return str_from_bytes(&c, 1);
}

// to_int(s) / to_float(s): metnin tamamı bir sayı olmalıdır (baştaki ve
// sondaki boşluklar sayılmaz); değilse program mesajla durur.
static void panic_number(int64_t s, int32_t line, const char* kind) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): \"%s\" bir %s degil\n",
            (int)line, str_data(s), kind);
    fail();
}

static int rest_is_blank(const char* text) {
    while (*text == ' ' || *text == '\t' || *text == '\n' || *text == '\r') ++text;
    return *text == '\0';
}

int64_t marlin_str_to_i64(int64_t s, int32_t line) {
    const char* text = str_data(s);
    char* end;
    const long long value = strtoll(text, &end, 10);
    if (end == text || !rest_is_blank(end)) panic_number(s, line, "tamsayi");
    return (int64_t)value;
}

double marlin_str_to_f64(int64_t s, int32_t line) {
    const char* text = str_data(s);
    char* end;
    const double value = strtod(text, &end);
    if (end == text || !rest_is_blank(end)) panic_number(s, line, "sayi");
    return value;
}

// --- scan: satırları struct'a doldurma (bkz. MLIRBackend/MLIRGeneratorScan.cpp) ---

// Veritabanlarının bool yazımları: PostgreSQL "t" / "f", SQLite 1 / 0.
int32_t marlin_str_to_bool(int64_t s, int32_t line) {
    const char* text = str_data(s);
    if (!strcmp(text, "t") || !strcmp(text, "true") || !strcmp(text, "1")) return 1;
    if (!strcmp(text, "f") || !strcmp(text, "false") || !strcmp(text, "0")) return 0;
    panic_number(s, line, "bool (t/f, true/false, 1/0)");
    return 0;
}

_Noreturn void marlin_panic_no_column(int64_t name, int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): sorgu sonucunda '%s' adinda bir sutun yok\n",
            (int)line, str_data(name));
    fail();
}

_Noreturn void marlin_panic_no_row(int32_t line) {
    begin_panic();
    fprintf(stderr, "calisma zamani hatasi (satir %d): sorgu sonucu bos; tek satir okunamadi "
                    "(birden cok satir icin: list<...> l = scan(...))\n", (int)line);
    fail();
}

// --- standart kütüphane dosyalarının (std_*.c) kullandığı yardımcılar ---
// (bkz. marlin_rt.h)

const char* marlin_rt_str_data(int64_t s) { return str_data(s); }

int64_t marlin_rt_str_new(const char* data, int64_t length) { return str_from_bytes(data, length); }

int64_t marlin_rt_str_from_text(const char* text) { return str_from_text(text); }

char* marlin_rt_str_alloc(int64_t length, int64_t* string) {
    MarlinString* s = str_alloc(length);
    *string = (int64_t)(intptr_t)s;
    return s->data;
}

_Noreturn void marlin_rt_panic(const char* format, ...) {
    begin_panic();
    fputs("calisma zamani hatasi: ", stderr);
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
    fputc('\n', stderr);
    fail();
}

// (getline POSIX'tir, Windows'ta yok; satır burada bayt bayt okunur.)
int64_t marlin_rt_read_line(FILE* stream) {
    size_t length = 0, capacity = 128;
    char* line = malloc(capacity);
    int c;
    while ((c = getc(stream)) != EOF && c != '\n') { // dosya sonu ya da hata: satır biter
        if (length + 1 == capacity) {
            capacity *= 2;
            line = realloc(line, capacity);
        }
        line[length++] = (char)c;
    }
    if (length > 0 && line[length - 1] == '\r') --length;
    const int64_t result = str_from_bytes(line, (int64_t)length);
    free(line);
    return result;
}

int32_t marlin_rt_at_eof(FILE* stream) {
    const int next = fgetc(stream);
    if (next == EOF) return 1;
    ungetc(next, stream);
    return 0;
}
