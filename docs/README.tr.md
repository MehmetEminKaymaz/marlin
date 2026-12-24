# marlin

MLIR ve LLVM üzerine kurulu küçük bir programlama dili ve derleyicisi. Uzun vadeli hedef, aynı kaynak koddan hem CPU'da hem GPU'da çalışan program üretmek. Şu an CPU için çalıştırılabilir dosya üretiyor.

Bu dosya projeyi nasıl derleyeceğini, kendi programlarını nasıl çalıştıracağını ve nasıl test edeceğini anlatır.

Lisans: MIT (bkz. `LICENSE`).

---

## 0. Hazır paket (derleyiciyi derlemeden kullanmak)

Her CI çalışması Linux, macOS ve Windows için hazır bir paket üretir (GitHub → Actions → çalışma → *Artifacts*: `marlin-<sürüm>-<sistem>-<mimari>.tar.gz` / `.zip`). Paketi istediğin dizine aç; içindeki düzen:

```
bin/marlin          derleyici (VS Code'un dil sunucusu da bu)
lib/marlin/              çalışma zamanı, standart kütüphane (std/), gerekli paylaşımlı kütüphaneler
```

`bin` dizinini PATH'e ekle ve `marlin doctor` çalıştır: kurulumu denetler (bağlayıcı, GPU, kütüphaneler), küçük programlar derleyip çalıştırır ve eksikleri kurulum komutlarıyla yazar. Derleyici programı bağlamak için sistemin C derleyicisini kullanır:

| Sistem | Gereken |
|---|---|
| Linux | `cc` (Debian/Ubuntu: `sudo apt install build-essential`) |
| macOS | Xcode Command Line Tools (`xcode-select --install`) |
| Windows | Visual Studio Build Tools ("C++ ile masaüstü geliştirme") ve PATH'te `clang` (LLVM) |

Derlenen program tek bir dosyadır: başka bir makineye kopyalanıp çalıştırılabilir (paralel döngü, görev, GPU kodu ve SQLite dahil). İstisnalar: macOS'ta GPU kullanan programın yanına `libMoltenVK.dylib`, Windows'ta `std.postgres` / `std.http.client` kullanan programın yanına `libpq.dll` / `libcurl.dll` (ve bağımlılıkları) konur. Linux ve macOS'ta bu iki modül sistemin libpq / libcurl kütüphanesini çalışırken yükler.

Paketi kendin üretmek için: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMARLIN_DEV_PATHS=OFF`, `cmake --build build`, sonra `cd build && cpack`. Kurulu paketin başka makinede çalışacağını `bash tests/paket_denetle.sh <paket dizini>` denetler.

---

## 1. En önemli bilgi: her şey WSL içinde çalışır

Proje dosyaları Windows'ta duruyor ama **derleme ve çalıştırma WSL (Ubuntu) içinde** yapılıyor. Bunun iki sonucu var:

- Komutları bir **WSL terminalinde** yazman gerekir (Başlat menüsünden "Ubuntu" ya da PowerShell'de `wsl` yazarak açabilirsin).
- Proje dizini WSL içinde şu yoldadır:

```bash
cd /mnt/c/Users/Eminf/OneDrive/Desktop/MLIRWorkspace
```

Aşağıdaki bütün komutlar bu dizinde çalıştırıldığını varsayar.

### "Bir .exe dosyası elde edebilir miyim?"

Çalıştırılabilir bir dosya elde edersin, ama bu bir **Linux programıdır**, Windows `.exe` dosyası değildir.

| | |
|---|---|
| Ürettiğimiz dosya | Linux çalıştırılabilir dosyası (ELF). Uzantısı yoktur, örneğin `program`. |
| Nerede çalışır | WSL içinde: `./program` |
| Windows'tan çalıştırmak | PowerShell'de `wsl ./program` yazabilirsin; yine WSL içinde çalışır. |
| Çift tıklayınca çalışır mı | Hayır. Windows bu dosyayı tanımaz. |

Gerçek bir Windows `.exe` üretmek mümkün, ama bunun için LLVM'in Windows hedefiyle derlenmesi ve Windows bağlayıcısı gerekir. Şu an buna ihtiyacımız yok: testler için WSL içinde çalışan dosya yeterli.

---

## 2. Derleyiciyi derlemek

"Derleyici" dediğimiz şey `marlin` adlı programdır. Kaynak kodda (C++ dosyalarında ya da `marlin.g4`'te) bir değişiklik yaptığında onu yeniden derlemen gerekir.

**CLion ile:** Her zamanki gibi Build (çekiç simgesi). CLion bunu WSL üzerinden yapar.

**Terminalden:**

```bash
cmake --build cmake-build-debug -j 6
```

İlk derleme birkaç dakika sürebilir, sonrakiler yalnızca değişen dosyaları derler. Sonunda iki dosya oluşur:

- `cmake-build-debug/marlin` — derleyici
- `cmake-build-debug/libmarlinrt.a` — derlenen programlara eklenen yardımcı kütüphane (`print` bunun içinde)

> Ekrana LLVM başlıklarından gelen çok uzun `TypeRange ... operator==` uyarıları basılır. Bunlar zararsızdır; bizim kodumuzla ilgili değildir. Asıl bakman gereken satır içinde `error` geçenlerdir.

`cmake-build-debug` dizinini silersen ya da hiç yoksa önce şunu çalıştır:

```bash
cmake -S . -B cmake-build-debug -DCMAKE_BUILD_TYPE=Debug
```

---

## 3. İlk programını çalıştırmak

Bir dosya oluştur, örneğin `deneme.marl`:

```
func main() -> void {
    int toplam = 0;
    for i in 0 .. 5 {
        toplam = toplam + i;
    }
    print("toplam =", toplam);
    print("karekok:", sqrt(toplam));
}
```

Derle ve çalıştır:

```bash
cmake-build-debug/marlin deneme.marl -o deneme
./deneme
```

Çıktı:

```
toplam = 10
karekok: 3.1622776601683795
```

`-o deneme` çıktı dosyasının adını belirler. Vermezsen dosya `a.out` adıyla oluşur.

Hiç dosya vermeden `cmake-build-debug/marlin` çalıştırırsan `main.cpp` içine gömülü örnek program derlenir.

### Derleme hatası alırsan

Hatalar dosya, satır ve sütun numarasıyla gösterilir:

```
deneme.marl:3:13: hata: tip uyusmazligi: beklenen int, bulunan bool
```

Bu "deneme.marl dosyasının 3. satırının 13. sütununda" demektir.

---

### VS Code ile yazmak

`editors/vscode/` dizinindeki eklenti şunları sağlar:
- renklendirme
- yazarken hata gösterme: derleyicinin kendisi dil sunucusu olarak çalışır, hatalar derleyicininkilerle aynıdır
- "Derle ve Çalıştır" düğmesi
- snippet'ler

Kurulum (bir kez):

1. VS Code'a **WSL** eklentisini (Microsoft) kur.
2. WSL terminalinde proje dizinine geç ve `code .` yaz. VS Code, klasörü WSL içinde açar (sol altta `WSL: Ubuntu` yazar).
3. Eklentiler panelinde `...` menüsünden **Install from VSIX...** seç ve `editors/vscode/marlin-0.1.0.vsix` dosyasını göster. WSL'e bağlıyken kurulduğu için WSL tarafına kurulur.

Kullanım:
- `.marl` dosyası açınca renkler ve hatalar kendiliğinden gelir.
- Sağ üstteki ▷ düğmesi ya da `Ctrl+Alt+R` dosyayı derleyip çalıştırır.
- `Ctrl+Shift+P` → "Marlin: Testleri Çalıştır".

Derleyiciyi yeniden derledikten sonra `Ctrl+Shift+P` → "Marlin: Dil Sunucusunu Yeniden Başlat".

Eklentiyi değiştirirsen yeniden paketlemek için (Windows PowerShell'de): `cd editors\vscode; npm install; npm run compile; npm run package`.

## 4. Derleyicinin seçenekleri

```
marlin [kaynak.marl] [secenekler]
```

| Seçenek | Ne yapar |
|---|---|
| `-o dosya` | Çıktı dosyasının adı |
| `-O0` `-O1` `-O2` `-O3` | Optimizasyon seviyesi. Varsayılan `-O2`. `-O0` optimizasyon yapmaz (derleyicide hata ayıklarken işe yarar). |
| `--cpu=ad` | Programın çalışacağı işlemci. Varsayılan, platformun her makinesinde çalışan koddur (x86-64'te `generic`: yalnızca SSE2; Apple silicon'da `apple-m1`). x86-64'te `--cpu` verilmezse (-O2 ve üstü) döngülü fonksiyonlar ayrıca `x86-64-v3` (AVX2, FMA) için derlenir ve program çalışırken işlemci destekliyorsa o kopya kullanılır: program yine her makinede çalışır, sonuçlar iki kopyada aynıdır. `--cpu=generic` bunu kapatır (tek, SSE2'li kopya); `MARLIN_CPU=generic` ortam değişkeni çalışan programda generic kopyayı seçtirir. `--cpu=native` derleyicinin çalıştığı makinenin bütün özelliklerini (AVX2, AVX-512 ...) kullanır; program özellikleri eksik bir işlemcide çalışmaz. Arada `x86-64-v2` (SSE4.2), `x86-64-v3` (AVX2, FMA) ve `x86-64-v4` (AVX-512) seçilebilir; LLVM'in tanıdığı her işlemci adı (`znver4`, `apple-m2` ...) geçerlidir. |
| `--fast-math` | Ondalıklı işlemlerin sırası ve biçimi değişebilir (birleşme, `--cpu` destekliyorsa FMA, işaretli sıfır, 1/x ile çarpma, yaklaşık matematik fonksiyonları). En büyük etkisi: `t = t + l[i]` gibi indirgeme döngüleri vektörleşir. Sonuçlar son basamaklarda değişebilir. NaN ve sonsuzluk kuralları korunur. `sum()`'ın toplama sırası değişmez (toplanan ifade, örneğin `a * 3 - 1`, FMA'lı bir işlemcide FMA ile hesaplanabilir). Varsayılan hedefte döngüler AVX2'li işlemcide daha geniş vektörle çalıştığından `--fast-math` sonuçları programın çalıştığı işlemciye göre de değişebilir. Varsayılan: kapalı, IEEE 754'e birebir uyulur. |
| `--emit=...` | Derlemeyi hangi aşamada durduracağını seçer (aşağıya bak) |
| `-I dizin` | `import` edilen modüllerin aranacağı ek dizin (birden çok kez verilebilir) |
| `--print-ast` | Programın ağaç yapısını (AST) ekrana yazar |
| `--gpu=auto` | (Varsayılan) `@GPU` fonksiyonlar GPU için de derlenir; program çalışırken GPU varsa onu (NVIDIA'da CUDA, diğerlerinde Vulkan), yoksa aynı fonksiyonun CPU kopyasını kullanır. Vulkan çekirdekleri her zaman, NVIDIA çekirdekleri derleme makinesinde CUDA araç takımı varsa üretilir. |
| `--gpu=on` | `auto` gibi; CUDA araç takımı bulunamazsa uyarır (sebebiyle). |
| `--gpu=off` | `@GPU` fonksiyonları yalnızca CPU için derler. |
| `--help` | Kısa yardım |

### Ara aşamaları görmek: `--emit`

Derleyici programı adım adım dönüştürür. `--emit` ile istediğin adımda durup o andaki hali görebilirsin. Bir şey yanlış çalışıyorsa sorunun hangi adımda başladığını bulmak için çok işe yarar.

```
.marl → AST → MLIR → LLVM'e indirilmiş MLIR → LLVM IR → nesne dosyası → çalıştırılabilir
```

| Komut | Gösterdiği |
|---|---|
| `--emit=mlir` | Üst seviye MLIR. Döngülerin `scf.for` mu yoksa `cf` bloğu mu olduğunu burada görürsün. |
| `--emit=gpu-mlir` | GPU'da çalışacak kısımlar ayrıldıktan sonraki MLIR. Her GPU çekirdeği bir `gpu.module` içinde, CPU tarafında ise onu başlatan `gpu.launch_func` çağrısı görünür. |
| `--emit=llvm-mlir` | LLVM dialect'ine indirilmiş MLIR |
| `--emit=llvm-ir` | LLVM IR (`.ll` dosyalarındaki biçim) |
| `--emit=obj` | Nesne dosyası (`.o`), henüz bağlanmamış |
| `--emit=exe` | Çalıştırılabilir dosya (varsayılan) |

Metin çıktıları `-o` verilmezse ekrana yazılır. Örnekler:

```bash
# Üretilen MLIR'e bak
cmake-build-debug/marlin deneme.marl --emit=mlir

# Optimizasyondan sonra LLVM IR'ı dosyaya yaz
cmake-build-debug/marlin deneme.marl --emit=llvm-ir -O2 -o deneme.ll

# AST'yi gör
cmake-build-debug/marlin deneme.marl --print-ast --emit=mlir
```

---

## 5. Hazır testleri çalıştırmak

`tests/` dizininde hazır test programları var. Hepsini tek komutla çalıştır:

```bash
bash tests/run.sh
```

Örnek çıktı:

```
  GECTI  break_continue.marl -O0
  GECTI  break_continue.marl -O2
  GECTI  hatalar.marl
  ...
16 gecti, 0 kaldi
```

Her program iki kez denenir: bir kez optimizasyonsuz (`-O0`), bir kez optimizasyonlu (`-O2`). İkisinde de aynı sonucu vermesi gerekir.

**Ne zaman çalıştırmalısın:** Derleyicide bir şey değiştirdikten sonra, her seferinde. Bir test `KALDI` derse az önce yaptığın değişiklik eskiden çalışan bir şeyi bozmuş demektir.

Windows PowerShell'den WSL'e girmeden çalıştırmak istersen:

```powershell
wsl -e bash -lc "cd '/mnt/c/Users/Eminf/OneDrive/Desktop/MLIRWorkspace' && bash tests/run.sh"
```

### Mevcut testler

| Dosya | Neyi dener |
|---|---|
| `yapisal_donguler.marl` | Dışarı atlamayan `for` ve `while` döngüleri |
| `break_continue.marl` | `break` ve `continue`, iç içe döngüler |
| `erken_return.marl` | Döngü ve `if` içinden `return` |
| `tipler.marl` | Tip dönüşümleri, işaretsiz sayılar, `&&` ve `\|\|` |
| `fonksiyonlar.marl` | Global değişkenler, özyineleme, lambdalar |
| `fonksiyon_degerleri.marl` | Fonksiyon değerlerinin struct alanında, listede ve struct listesinde (yönlendirme tablosu) durması, yeniden atama, fonksiyon döndüren fonksiyon |
| `print.marl` | `print` ile her tipin yazdırılması |
| `matematik.marl` | `sqrt`, `pow`, `min`, `max` ve diğerleri |
| `hatalar.marl` | Derleyicinin yakalaması gereken hatalar |
| `hatalar_yerlesik.marl` | `print` ve matematik fonksiyonlarının hatalı kullanımı |
| `listeler.marl` | `list<T>`: `push`, `pop`, `len`, başvuru davranışı, büyüme |
| `liste_buyume.marl` | Büyük listelerin büyümesi: tamsayı/ondalık/bool/char (`realloc` yolu), string ve struct (ayır-kopyala yolu), struct alanındaki liste |
| `liste_sinir_disi.marl` | Sınır dışı liste indeksinde programın mesajla durması |
| `liste_bos_pop.marl` | Boş listeden `pop` yapılınca programın mesajla durması |
| `hatalar_liste.marl` | Listelerin hatalı kullanımı |
| `matrisler.marl` | `matrix<T>`: oluşturma, eleman eleman işlemler, `matmul`, değer davranışı |
| `matris_boyut_uyusmazligi.marl` | Farklı boyutta matrisler toplanınca programın mesajla durması |
| `matris_sinir_disi.marl` | Sınır dışı matris indeksinde programın mesajla durması |
| `sinir_denetimi_kaldirma.marl`, `sinir_denetimi_baska_matris.marl`, `sinir_denetimi_degisen_sinir.marl`, `sinir_denetimi_hesaplanan_indeks.marl` | Döngü sınırı matrisin boyutu olan erişimlerde denetimin kalkması (sıralı ve paralel döngü, `zeros(n)` ile ayrılan matris, adımlı döngü, boş matris) sonuçları değiştirmez; sınır başka matrisin boyutuysa, sınır değişkeni sonradan değiştiyse ya da indeks hesaplanmışsa hata aynı turda aynı mesajla verilir |
| `matris_matmul_boyut.marl` | Boyutları uygun olmayan `matmul` |
| `hatalar_matris.marl` | Matrislerin hatalı kullanımı |
| `cok_boyutlu.marl` | `matrix<T, N>`: vektör, üç ve dört boyut, `shape`, çok seviyeli literal |
| `cok_boyutlu_calisma_hatalari.marl` | Üç boyutta sınır dışı indeks |
| `cok_boyutlu_sekil_uyusmazligi.marl` | Üç boyutta uzunlukları farklı matrislerle işlem |
| `hatalar_cok_boyutlu.marl` | Boyut sayısıyla ilgili derleme hataları |
| `paralel.marl` | `parallel for`: liste, dizi ve matrise paralel yazma, iç içe paralel döngü |
| `hatalar_paralel.marl` | Paralel döngüde yarışa yol açabilecek kullanımların reddedilmesi |
| `matris_indirgeme.marl` | `sum` / `min` / `max` / `mean` bütün elemanlarda ve bir boyut boyunca, `argmin` / `argmax`, işaretsiz tamsayılar, büyük matris, boş boyut, `reshape`, `to_matrix` / `to_list`, görevden çağrı |
| `matris_yayinlama_dilim.marl` | Yayınlama (vektör + matris, üç boyutta, büyük matriste paralel yol, yerinde atama) ve dilimler (`a:b`, `:`, tek indeks, ifade sınırları, zincir) |
| `matris_dilim_sinir.marl`, `matris_reshape_hatasi.marl` | Sınır dışı dilim ve eleman sayısını değiştiren `reshape`: çalışma zamanı mesajları |
| `hatalar_matris_islemleri.marl` | İndirgeme, dilim ve dönüşüm yerleşiklerinin hatalı kullanımı |
| `paralel_birikim.marl` | Paralel döngüde birikim: toplam, fark, `min` / `max`, tamsayı tipleri, liste / dizi / matris elemanına (histogram), boş aralık, adımlı aralık ve `continue`, iç içe paralel döngü, liste parametresi, görevden çağrılan fonksiyon, büyük hedef (paralel birleştirme), struct alanı |
| `hatalar_birikim.marl` | Birikim kurallarının ihlalleri: sayı olmayan hedef, tamsayıya ondalıklı değer, farklı işlemler, hedefin döngüde okunması, biçime uymayan atama, global değişken |
| `zaman.marl` | `time()` ile süre ölçme; çekirdeklere dağıtılan `matmul` |
| `gpu.marl` | `@GPU` fonksiyonlar: GPU'da `parallel for`, matris işlemleri, `matmul`, `sum`, CPU ↔ GPU kopyalama |
| `gpu_birikim.marl` | `@GPU` fonksiyonlarda birikim: toplam, `min` / `max` (tamsayı, `float64`, işaretsiz), küçük ve büyük histogram, tamamı GPU'da k-means, boş girdi |
| `gpu_birikim_float32.marl` | `float` (32 bit) birikim GPU'da: sayı değişkeni, küçük ve büyük hedef, `min` / `max`, çıkarma; Vulkan'da yerel atomik toplama ve karşılaştır-değiştir döngüsü |
| `gpu_matris_islemleri.marl` | `@GPU` fonksiyonlarda indirgemeler, yayınlama, dilim, `reshape`; `matmul`'ün küçük sonuç, bölünmüş iç boyut ve döşemeli yolları (CPU ile karşılaştırma) |
| `gpu_matmul.marl` | GPU'daki döşemeli `matmul`: döşeme boyutunun katı olmayan boyutlar, tamsayı / `float` / `float64` |
| `gpu_buyuk.marl` | Aygıtın tek seferde başlatabileceğinden fazla bloklu `parallel for` (17 milyon eleman; Vulkan'da parçalı başlatma) |
| `hatalar_gpu.marl` | `@GPU` fonksiyonlarda izin verilmeyen kullanımlar |
| `stringler.marl` | Stringler: birleştirme, karşılaştırma, indeksleme, `str` / `to_int` / `to_float`, string listesi ve dizisi |
| `string_bellek.marl` | Stringlerin belleğinin kendiliğinden bırakılması: ara değerler, yeniden atama, liste / dizi / struct alanı, fonksiyonlar, döngüler; program bitince bırakılmamış string kalmamalı |
| `string_sinir_disi.marl`, `string_sayi_degil.marl` | Sınır dışı string indeksi ve sayı olmayan metnin çevrilmesi: programın mesajla durması |
| `hatalar_string.marl` | Stringlerin hatalı kullanımı |
| `std_string.marl`, `std_file.marl`, `std_diger.marl` | Standart kütüphane: string fonksiyonları, dosya işlemleri, `os` / `time` / `random` / `math` / `io` |
| `std_dosya_yok.marl` | Olmayan dosyayı okumak: programın mesajla durması |
| `http_sunucu.marl` | `std.http`: yönlendirme, sorgu, gövde, başlıklar, HEAD / 204 / 404 / 405; ayrıştırıcının reddettiği geçersiz istekler |
| `http_gorev.marl` | Her isteğin ayrı bir görevde (`marl`) yanıtlanması |
| `gorevler.marl` | `marl` / `task<T>` / `await`: sonuç tipleri, görev listesi, görev içinde görev (`fib`), her biri paralel döngü çalıştıran 64 görev, kopyalanan liste argümanı, fonksiyon değeriyle görev, görevde `matmul`; sızıntı yok |
| `gorev_gpu.marl` | Dört görevin aynı anda `@GPU` fonksiyon çağırması |
| `global_struct.marl` | Global struct ve global string: okuma, bütün / alan atama, başka modülün global struct'ı |
| `liste_literal_arguman.marl` | Fonksiyona doğrudan verilen liste literalinin (ödünç alınıyorsa) bırakılması; döndürülen literalin bırakılmaması |
| `scan.marl`, `scan_sutun_yok.marl`, `hatalar_scan.marl` | `scan`: satırları struct'a doldurma (bellekte sahte bir satır kaynağıyla), NULL, tek satır; eksik sütun; hatalı kullanım |
| `sqlite.marl` | `std.sqlite`: tablo, `$n` parametreleri, NULL, kısıt hatası, `scan`, işlem, etkilenen satır |
| `postgres.marl` | `std.postgres` (sunucu gerekir): SQLSTATE kodları, `scan`, işlem, global havuzu kullanan görevler |
| `hatalar_gorev.marl` | Görev kurallarının ihlalleri: global'e yazan görev, `await` içeren fonksiyonun değer olması, paralel döngüde `marl` / `await`, desteklenmeyen sonuç tipleri |
| `hatalar_std.marl` | Kullanıcı kodunda `extern`, std'nin iç fonksiyonlarına erişim, paralel döngüden yan etkili fonksiyon |
| `struct.marl` | Struct'lar: oluşturma, kopyalama, her tipten alan, iç içe struct, fonksiyona verme ve döndürme, lambdalar, paralel döngü |
| `modul_struct.marl` | Başka modülde tanımlı struct'ların kullanılması |
| `hatalar_struct.marl` | Struct'ların hatalı kullanımı |
| `struct_liste.marl` | `list<struct>`: ekleme, çıkarma, alan okuma ve yazma, iç içe struct, struct içinde struct listesi, paralel döngü |
| `struct_liste_alanlar.marl` | Elemanı matris, dizi ve liste alanı taşıyan struct listeleri |
| `hatalar_struct_liste.marl` | Struct listelerinin hatalı kullanımı |
| `map.marl` | `map<K, V>`: ekleme, okuma, `has`, `remove`, `keys`, eklenme sırası, büyüme, struct değer ve alan, struct alanı olarak map, başvuru davranışı |
| `map_anahtar_yok.marl` | Olmayan anahtarı okumak programı durdurur |
| `hatalar_map.marl` | Map'lerin hatalı kullanımı: anahtar/değer tipleri, paralel döngüde yazma, göreve verme, global map |
| `http_chunked.marl` | Parçalı istek gövdesi: uzantılar, sondaki başlıklar, gecikmeli gelen parçalar, pipelining, `Content-Length` ile birlikte `Transfer-Encoding` (400), gövde sınırı (413) |
| `http_istemci.marl` | `std.http.client`: kendi sunucusuna GET, POST, başlıklar, 404, yönlendirme, HEAD, büyük gövde, bağlantı reddi, `file://` reddi, zaman aşımı (libcurl yoksa atlanır) |
| `tcp_yanki.marl` | `std.tcp` satır kipi: aynı anda üç bağlantı, pipelining, parça parça gelen satır, `\r\n`, boş satır, satır sonu olmadan biten son satır (`close_write`), kapanma mesajları, istemci adresi |
| `tcp_ikili.marl` | `std.tcp` ham kip: 0..255 baytları, 3 MB veri, `read` / `read_exact`, bağlantıyı kapatmayan zaman aşımı, kapalı port, geçersiz port, çözülemeyen ad, kullanılan port; `from_byte` / `byte_at` |
| `tcp_gorev.marl` | `std.tcp` ile görevler: 40 istemci × 25 tur, her mesaj ayrı görevde yanıtlanır |
| `tcp_bekleme.marl` | `tcp.next_timeout`: boş sunucuda süre dolunca `timeout` mesajı, mesaj gelince hemen dönmesi, beklerken periyodik iş |
| `tcp_ardisik.marl` | Ardışık (pipelined) istekler: tek seferde gönderilen 5000 satırın yanıtlarının sırası ve araya giren push'ların yeri, yarım satır beklenirken tamamlanmış satırların yanıtlarının hemen gönderilmesi, yazma kapatıldıktan sonra bütün yanıtların teslimi |
| `tcp_push.marl` | `tcp.push`: abonelik ve başka bağlantıdan yayın, push ile yanıtın sırası, soket tamponuna sığmayan 8 MB, olmayan ve kapanmış bağlantı, main'den ve dört görevden aynı anda aynı bağlantıya push, okumayan istemcinin çıkış sınırında kapatılması |
| `std_file_yenile.marl` | `std.file`: `flush`, `sync`, var olan dosyanın yerini alan `rename` |
| `std_gpu.marl` | `std.gpu`: arka uç, aygıt adı ve float64 cevabının tutarlılığı (cevap makineye göre değişir) |
| `tcp_hata.marl` | `std.tcp`'nin kullanım hatası programı mesajla durdurur |
| `http_keepalive.marl` | `std.http` bağlantıları: aynı bağlantıda art arda istekler, pipelining, `Connection: close`, HTTP/1.0, boştaki bağlantının zaman aşımı, geçersiz istekten sonra kapanma |
| `json.marl` | `std.json` elle okuma: iç içe değerler, `\u` kaçışları ve vekil çiftleri, olmayan değerler, yanlış tipte okuma, konumlu ayrıştırma hataları, `quote` |
| `json_tipli.marl` | `from_json` / `to_json`: iç içe struct, liste, map, gidiş-dönüş, yolu ile tip hatası, aralık denetimi |
| `hatalar_json.marl` | `from_json` / `to_json`'un hatalı kullanımı |
| `paralel_dinamik.marl` | Dinamik dağıtılan paralel döngüler: turların maliyeti çok farklı olan (üçgen) döngü, histogram birikimi, 0-3 turlu döngüler, satır başına işi farklı matris doldurma; sonuçlar sıralı hesapla aynı |
| `paralel_ic_ice.marl` | İç içe ve çağrı üzerinden iç içe paralel döngüler (az çekirdekte kilitlenmemeli) |
| `calisma_zamani_ir.marl`, `string_sinir_disi_negatif.marl` | Çalışma zamanının IR olarak üretilen parçaları C karşılıklarıyla aynı sonucu verir: string uzunluğu, karşılaştırma, indeks (negatif indeks hatası), map araması (büyüyen tablo, silinmiş yuvalar, negatif / char / uint anahtarlar), `str()` sınır değerleri |
| `map_arama.marl` | Birleşen map aramaları: arada ekleme, silme ya da tabloyu değiştiren fonksiyon çağrısı varsa arama yeniden yapılır; hiç kullanılmamış tablo, string anahtar, satır kayması, büyüyen tablo |
| `map_tablo.marl` | Map tablosu: defalarca büyüme, yalnızca yüksek ya da yalnızca düşük bitleri farklı tamsayı anahtarlar (negatifler de), silme sonrası arama ve yeniden ekleme, string anahtarlarda büyüme/silme ve eklenme sırası |
| `string_sayac_paralel.marl` | Atomik olmayan sayaç: paralel döngüden (ve sıralı koddan da) çağrılan fonksiyonlarda bütün çekirdekler aynı stringlerin sayacını değiştirir; sonuçlar ve sızıntı denetimi |
| `string_ekleme.marl` | Yerinde ekleme ve sayaçsız okuma: başka yerin tuttuğu string değişmez (değişken, parametre, liste elemanı, struct kopyası), `s = s + s`, aynı deyimde eleman çıkaran çağrı, paralel döngüde okuma; sızıntı yok |
| `tamsayi_sinirlari.marl`, `hatalar_tamsayi_sabiti.marl` | Tamsayı sabitlerinin sınırları: uint64'ün en büyüğü, int64'ün en küçüğü / en büyüğü, int64'e sığmayan sabitin varsayılan tipi (uint64), küçük tiplerin sınırları; sığmayan ya da 2^64'ten büyük sabitte derleme hatası |
| `bilimsel_gosterim.marl`, `hatalar_bilimsel_gosterim.marl` | Üslü ondalık sabitler (`1.5e3`, `2.5E-3`, `2e10`, `1e300`, `1.5e-300`): değerleri, sıfıra yuvarlanan çok küçük sabit; `float64`'e sığmayan sabitte, dizi boyutu ve matris boyut sayısı olarak üslü sabitte derleme hatası |
| `nan_karsilastirma.marl` | IEEE 754 karşılaştırmaları: NaN ile `!=` true, diğerleri false (`float64` ve `float`), sonsuzluk, `a != b` ile `!(a == b)` aynı, döngü koşulunda `x != x` |
| `fast_math.marl` | `--fast-math` ile (`// flags:`): vektörleşen indirgeme döngüsü, NaN / sonsuzluk karşılaştırmaları, `sum()`'ın `--fast-math` olmadan çıkan sonucun bitlerine eşit olması |
| `cpu_surumleri.marl` | İşlemciye göre seçilen fonksiyon kopyaları (`// cpu: generic`): vektörleşen tamsayı ve ondalık döngüleri (ondalık toplamın son basamağı dahil), matris işlemleri, özyinelemeli döngülü fonksiyon, fonksiyon değeri olarak dağıtıcı; generic ve x86-64-v3 kopyaları aynı çıktıyı vermeli |
| `matris_toplam_sirasi.marl` | `sum()`'ın toplama sırası: elle yazılmış bloklu toplamla bit bit aynı (tek blok, kalan elemanlar, çok blok, ifade toplamı, paralel döngü içinde); soldan sağa toplamdan farklı; tamsayı ve üç boyutlu toplam |
| `matris_paralel.marl` | Çekirdeklere bölünen büyük matris işlemleri: parça katı olmayan eleman sayısı, yeni matris ve yerinde atama, `fill`, üç boyutlu tamsayı matris, sıralı kalan transpose, paralel döngüden (çağrıyla ve doğrudan) matris işlemi |
| `matris_yerinde.marl`, `matris_yerinde_boyut.marl` | Matrise yerinde atama: değişken kendi girdisi (`x = x * 0.5 + b`), değişkenin kendi elemanı skaler olarak, transpose / matmul girdisi, değer semantiği (kopya etkilenmez), şekli değişen hedef, parametrenin kopyası, farklı eleman tipi, döngü gövdesindeki ve üç boyutlu matris; boyut uyuşmazlığında hesaplamadan önce hata |
| `dongu_surumleme.marl`, `dongu_surumleme_sinir.marl`, `dongu_surumleme_negatif.marl` | Döngü sürümleme: hızlı sürümün sonuçları (takma ad, `step`, `continue`, struct listesi, boş aralık, işaretsiz döngü değişkeni), listeyi kısaltan fonksiyon çağıran döngünün sürümlenmemesi; sınır dışı ve negatif indekste hatanın aynı turda verilmesi |
| `modul_import.marl` | `import`, `as`, `from`: başka dosyalardaki fonksiyon ve globaller, alt dizin, birbirini import eden modüller |
| `modul_gpu.marl` | Başka modüldeki `@GPU` fonksiyonların CPU'dan, GPU'dan ve çekirdek içinden çağrılması |
| `hatalar_modul*.marl` | Bulunamayan modül, modülde olmayan isim, isim çakışması, private tanımın import edilmesi, modüldeki sözdizimi hatası, paralel döngüden güvensiz modül fonksiyonu |

`tests/moduller/` dizinindeki dosyalar test değil, bu testlerin import ettiği modüllerdir (`run.sh` yalnızca `tests/` içindeki `.marl` dosyalarını çalıştırır).

`@GPU` içeren testler üç biçimde çalıştırılır: olduğu gibi (NVIDIA kart varsa CUDA'da), `MARLIN_GPU=vulkan` ile (Vulkan aygıtı varsa onda; ayrıca ayrık kartın bellek düzeniyle ve yerel ondalıklı atomik toplama kapalıyken) ve `MARLIN_GPU=cpu` ile (`@GPU` fonksiyonların CPU kopyalarıyla). Hepsi aynı çıktıyı vermelidir. Ekran kartı olmayan makinede hepsi CPU'da çalışır. Ekran kartı olmadan Vulkan yolunu sınamak için Mesa'nın yazılımla çalışan sürücüsü (lavapipe: `mesa-vulkan-drivers`) yeterlidir; `MARLIN_TEST_VULKAN=1 bash tests/run.sh` Vulkan çalışmasının gerçekten Vulkan'da olduğunu da denetler (CI'da Linux böyle çalışır).

---

## 6. Kendi testini yazmak

Yeni bir test eklemek için `tests/` dizinine `.marl` uzantılı bir dosya koyman yeterli; `run.sh` onu kendiliğinden bulur. Testin ne beklediğini dosyanın başındaki özel yorum satırlarıyla söylersin.

### Çıktıyı denetleyen test

Programın ekrana yazması gereken satırları `// output:` ile sırayla yaz:

```
// output: 10
// output: merhaba
func main() -> void {
    print(4 + 6);
    print("merhaba");
}
```

Programın çıktısı bu satırlarla **birebir aynı** olmalıdır; fazladan ya da eksik satır testi bozar. Boş bir satır bekliyorsan yalnızca `// output:` yaz.

### Dönüş değerini denetleyen test

`main` bir `int` döndürüyorsa o değeri `// expect:` ile denetleyebilirsin:

```
// expect: 42
func main() -> int {
    return 40 + 2;
}
```

Dikkat: bu değer işletim sisteminin "çıkış kodu"dur ve yalnızca **0 ile 255 arasında** olabilir. Daha büyük sayıları denetlemek için `print` ve `// output:` kullan. `// expect:` yazmazsan 0 beklenir.

İkisini aynı dosyada birlikte kullanabilirsin.

### Derleme hatası bekleyen test

Derleyicinin bir hatayı yakaladığını denemek için `// error:` kullan. Yazdığın metin hata mesajının içinde geçmelidir:

```
// error: tanimsiz isim: 'y'
func main() -> void {
    y = 3;
}
```

Bir dosyada `// error:` satırı varsa program çalıştırılmaz; yalnızca derlemenin başarısız olduğuna ve mesajların çıktığına bakılır. Bir dosyaya birden çok `// error:` satırı yazabilirsin.

### Çalışma zamanı hatası bekleyen test

Program derlenir ama çalışırken hata verip durması gerekiyorsa (sınır dışı liste indeksi gibi), beklenen hata mesajını `// stderr:` ile yaz. Program bu durumda 1 koduyla çıkar, bu yüzden `// expect: 1` de eklenir:

```
// expect: 1
// output: once
// stderr: liste indeksi sinir disinda (indeks 5, uzunluk 3)
func main() -> void {
    list<int> l = [1, 2, 3];
    print("once");
    int i = 5;
    print(l[i]);
}
```

`// output:` satırları hatadan önce yazılanları denetler.

### String sızıntısını denetleyen test

Stringlerin belleğini derleyici yönetir. Bir programın hiç string sızdırmadığını denetlemek için dosyanın başına `// leaks: 0` yaz; program biterken bırakılmamış string kalırsa test kalır:

```
// leaks: 0
// output: ab
func main() -> void {
    list<string> l = ["a" + "b"];
    print(l[0]);
    free(l);        // listeler elle bırakılır; içindeki stringler de onunla
}
```

Kendi programında aynı denetimi `MARLIN_STRING_CHECK=1 ./program` ile yapabilirsin: sızıntı varsa program biterken sayısını hata çıktısına yazar.

### Derleyici seçeneğiyle çalışan test

Test belirli bir derleyici seçeneğiyle derlenmeliyse (`--fast-math` gibi) `// flags:` satırına yaz; seçenek `-O0` ve `-O2` derlemelerinin ikisine de eklenir:

```
// flags: --fast-math
// output: 6.0
func main() -> void {
    print(1.5 + 4.5);
}
```

### İşlemci kopyalarını sınayan test

x86-64'te döngülü fonksiyonların generic ve x86-64-v3 kopyaları vardır; AVX2'li bir makinede testler v3 kopyasını çalıştırır. `// cpu: generic` satırı olan test bir de `-O2 @generic` yapılandırmasıyla çalışır: program `MARLIN_CPU=generic` ile başlatılır ve generic kopyalar kullanılır. Beklenen çıktı aynıdır; iki kopyanın aynı sonucu verdiği böylece sınanır (bkz. `cpu_surumleri.marl`). Bütün testleri generic kopyalarla çalıştırmak için: `MARLIN_CPU=generic bash tests/run.sh`.

### HTTP sunucusu testi

Program bir sunucuysa `// http: PORT` yaz. `run.sh` programı arka planda başlatır, `// send:` satırlarındaki istekleri sırayla o porta gönderir ve gelen yanıtları `// reply:` satırlarıyla karşılaştırır. İstekler ham olarak gönderilir (`\r\n` yazılabilir), böylece bozuk istekler de denenebilir. Yanıtlardaki satır sonları `\n`'e çevrilir. Program, beklediği istekleri işledikten sonra kendisi bitmelidir (`http.handle` ile sayılı döngü):

```
// http: 18500
// output: bitti
// send: GET / HTTP/1.1\r\nHost: a\r\n\r\n
// reply: HTTP/1.1 200 OK
// reply: Content-Type: text/plain; charset=utf-8
// reply: Content-Length: 3
// reply: Connection: close
// reply:
// reply: ok
import std.http as http;

func kok(http.Request req) -> http.Response { return http.text(200, "ok\n"); }

func main() -> void {
    list<http.Route> rotalar = [];
    push(rotalar, http.get("/", kok));
    http.Server s = http.listen(18500);
    http.handle(s, rotalar);
    http.close(s);
    free(rotalar);
    print("bitti");
}
```

İstemci `tests/http_gonder.py`'dir (`python3` gerekir). Her test farklı bir port kullanmalıdır.

### PostgreSQL testi

`// requires: postgres` yazan testler bir PostgreSQL sunucusu ister. Bağlantı bilgisi `MARLIN_PG_TEST` ortam değişkeninden okunur; tanımlı değilse test atlanır (`ATLANDI`). Yerel bir test sunucusu (yönetici izni gerekmez):

```bash
bash tests/pg_test_sunucu.sh
export MARLIN_PG_TEST="host=localhost port=54329 dbname=marlin_test user=marlin password=marlin"
bash tests/run.sh
bash tests/pg_test_sunucu.sh dur     # işin bitince
```

### Bir test kaldığında

`run.sh` neyin farklı olduğunu gösterir:

```
  KALDI  deneme.marl -O0: cikti farkli:
           -10
           +11
```

`-` ile başlayan satır beklenen, `+` ile başlayan satır programın gerçekte yazdığıdır.

Sorunu aramak için o tek dosyayı elle derleyip çalıştır:

```bash
cmake-build-debug/marlin tests/deneme.marl -o /tmp/deneme && /tmp/deneme
echo "cikis kodu: $?"
```

Sonuç yalnızca `-O2` ile yanlışsa (ya da yalnızca `-O0` ile), `--emit=mlir` ve `--emit=llvm-ir` çıktılarına bakmak iyi bir başlangıçtır.

---

## 7. Başka neler denenebilir

**Üretilen MLIR'i incelemek.** Bir döngünün yapısal (`scf.for`, `scf.while`) mı yoksa bloklu (`cf.br`) mı üretildiğini görmek için:

```bash
cmake-build-debug/marlin tests/break_continue.marl --emit=mlir | grep -E 'scf\.|cf\.'
```

Kural: gövdesinde `break` ya da `return` olmayan döngüler `scf` olarak üretilir. Bu, ileride GPU'ya göndereceğimiz döngülerin tanınabilmesi için önemlidir.

**MLIR araçlarıyla oynamak.** LLVM derlemenle birlikte gelen araçlar `/home/emin/llvm-project/build/bin` dizinindedir. Örneğin ürettiğimiz MLIR'i `mlir-opt` ile kendin dönüştürebilirsin:

```bash
cmake-build-debug/marlin deneme.marl --emit=mlir -o deneme.mlir
/home/emin/llvm-project/build/bin/mlir-opt deneme.mlir --convert-scf-to-cf
```

Yeni bir MLIR pass'ini derleyiciye eklemeden önce etkisini görmek için kullanışlıdır.

**Optimizasyonun etkisini görmek.** Aynı programın `-O0` ve `-O2` LLVM IR'ını karşılaştır:

```bash
cmake-build-debug/marlin deneme.marl --emit=llvm-ir -O0 -o o0.ll
cmake-build-debug/marlin deneme.marl --emit=llvm-ir -O2 -o o2.ll
```

**Derleyicinin CPU'da hız için yaptıkları.** LLVM'in kendi optimizasyonlarına ek olarak derleyici, dilin bildiği ama LLVM'in IR'dan çıkaramayacağı şeyleri ona söyler:

| Ne | Nerede | Etkisi |
|---|---|---|
| Hata fonksiyonları (`marlin_panic_*`) `noreturn` + `cold` | `LLVMLowering.cpp`, `annotateForOptimization` | Sınır denetimi döngü dışına çıkabilir ya da tümüyle kalkar |
| Bütün fonksiyonlar `nounwind`, `main` dışındakiler `internal` | aynı yer | Program tek modül: kullanılmayan silinir, fonksiyonlar içselleştirilir, sabitler yayılır |
| Bellek erişimlerinin sınıfı (TBAA): memref tanımlayıcısı / eleman verisi | `LLVMLowering.cpp`, `tagMemoryAccesses` | Elemana yazmak listenin hücresini (veri adresi, uzunluk) değiştirmez; hücre döngüde yeniden okunmaz |
| Döngü sürümleme | `AST/SemaVersion.cpp`, `MLIRGeneratorStmt.cpp` (`emitVersionedLoop`) | Uzunluğu değişmeyen listelere `l[i]` ile erişen en içteki döngüler, bütün indeksler sınır içindeyse denetimsiz (vektörleşebilen) sürümle çalışır; değilse denetimli sürümle, hata aynı turda aynı mesajla |
| Çalışma zamanının sık çağrılan parçaları LLVM IR olarak | `LLVMBackend/RuntimeInline.cpp` | `len(s)`, string sayacı, `s[i]`, string karşılaştırması, tamsayı anahtarlı map araması programın içine alınır; yavaş yollar C'deki fonksiyonlara gider. C yapılarının yerleşimi `_Static_assert` ile denetlenir |
| Map araması "yalnızca okur" | `LLVMBackend/RuntimeInline.cpp` (`markReadOnly`), `marlin_map_find` | Arada tablo değişmiyorsa aynı tabloda aynı anahtarın aramaları birleşir: `if has(m, k) { m[k] = m[k] + 1 }` üç yerine bir arama yapar |
| Sayaçsız eleman okuma | `AST/SemaRefcount.cpp`, `MLIRGeneratorList.cpp` (`borrowElement`) | Deyimde eleman bırakabilen bir işlem (çağrı, `push` / `pop` / `free` / `remove` ...) yoksa listeden / map'ten okunan string için sayaç (atomik) artırılmaz; paralel döngüde çekirdekler sayaç için yarışmaz |
| Atomik olmayan sayaç | `AST/SemaRefcount.cpp`, `MLIRGeneratorString.cpp` (`retainString`) | Görev başlatmayan programlarda, paralel döngülerden ulaşılmayan kod stringin sayacını sıradan işlemlerle değiştirir; LLVM birbirini götüren artırma / azaltmaları siler. Paralel döngü gövdeleri ve oradan çağrılan fonksiyonlar atomik kalır |
| Yerinde ekleme | `AST/SemaRefcount.cpp`, `MLIRGeneratorString.cpp`, `marlin_str_append` | `s = s + x` (s yerel) ve `a + b + c` içindeki geçici: stringi başka tutan yoksa eklenen baytlar onun belleğine yazılır, kapasite iki katına büyür (döngüde biriktirmek doğrusal iş) |
| Matrise yerinde atama | `MLIRGeneratorMatrix.cpp` (`emitMatrixElementwiseInto`), `MLIRMatrixManager::elementwiseInto` | `x = x * 0.5 + b` ya da `y = x * 2` (x, y bu fonksiyonun matris değişkeni): sonuç yeni matrise değil değişkenin kendi belleğine yazılır; şekil değiştiyse yeni bellek ayrılır. Büyük matrislerde her deyimde ayrılan belleğin sayfa hataları kalkar |
| Paralel eleman eleman işlemler | `LLVMBackend/ParallelElementwise.cpp` | Eleman eleman ifadeler, kopya ve `fill` matris tek boyutlu görülerek tek döngü olur; 2^20 elemandan (1024x1024) büyük matrislerde 64K'lık parçalar çekirdeklere dağıtılır. Küçük matrisler sıralı kalır (görev açmak onlarca mikrosaniye sürer). Büyük matrislerde iş bellek hızıyla sınırlıdır: kazanç makinenin bellek bant genişliğine bağlıdır |
| Tekrarlanabilir paralel `sum` | `LLVMBackend/ReproducibleSum.cpp` | Matris toplamı 4096'lık bloklara bölünür, bloklar çekirdeklere dağıtılır; blok içinde 8 kanallı vektörle toplanır. Toplama sırası sabittir (bkz. matrisler bölümü, "`sum` her zaman aynı sonucu verir"): sonuç iş parçacığı sayısından ve işlemciden bağımsız, her çalıştırmada aynıdır |
| Tekrarlanabilir paralel birikim | `LLVMBackend/ParallelAccumulate.cpp` | Paralel döngüdeki birikimler (`toplam = toplam + ...`, histogram) atomik işlemle değil parçalara özel kopyalarla yapılır: yinelemeler en çok 256 parçaya bölünür, kopyalar parça sırasıyla birleşir (16384 elemandan büyük hedeflerde birleştirme de paraleldir). Sonuç çekirdek sayısından bağımsızdır ve atomik işlemin çekirdekler arası beklemesi yoktur |
| Paralel döngülerin dinamik dağıtımı | `LLVMBackend/DynamicParallelFor.cpp` (MLIR'in async-parallel-for'unun değiştirilmiş kopyası) | Döngü iş parçacığı sayısının 16 katı bloğa bölünür; iş parçacığı sayısı kadar görev açılır ve her görev sıradaki bloğu ortak bir sayaçtan alır (OpenMP'nin `schedule(dynamic)`'i gibi). Turların maliyeti farklıysa (Mandelbrot'un orta satırları) işini bitiren iş parçacığı boş beklemez; güçlü ve verimli çekirdekli işlemcilerde yavaş çekirdekler geride kalmaz. MLIR'in özgünü 17-32 iş parçacığında iş parçacığı başına tek eşit blok açıyordu; blok sayısını artırmak da her blok ayrı görev olduğu için kısa döngüleri 2.5 kat yavaşlatıyordu. mandel_par 62 → 35 ms. Birikim kopyaları ayrı önbellek satırlarına (64 bayt) yerleşir; sonuçlar yine her çalıştırmada aynıdır |
| Döngü sınırından belli matris denetimleri | `LLVMBackend/BoundsCheckElim.cpp` | `for i in 0 .. rows(x)` (ya da `n = rows(x)`, `a = zeros(n)` ile `0 .. n`) içindeki `x[i, ...]` / `a[i]` erişimlerinde indeks denetimi kalkar. Sıralı döngülerde bunu LLVM de çoğu zaman yapar; paralel döngünün gövdesi ayrı fonksiyona taşındığı için orada yapamaz: k-means'in paralel atama adımı ~%30 hızlandı. Başka matrisin boyutuyla sınırlı, hesaplanan ya da veriden gelen indeksler denetlenmeye devam eder |
| Küçük map yuvası, ucuz hash | `runtime/marlin_map.c`, `LLVMBackend/RuntimeInline.cpp` | Anahtar tablosunun yuvası 16 bayt (anahtar, satır; satır alanı boş/silinmiş durumunu da taşır); string anahtarların hash'leri ayrı dizide. Tamsayı hash'i tek çarpma (`x ^= x>>32; x *= C; x ^= x>>32`). Tablo yarı boyutta: daha az önbellek kaçırması ve büyürken daha az sayfa (map benchmark'ında sayfa hatası ~6900 → ~2200, süre 1.5 kat kısa) |
| Liste büyütme | `MLIRListManager::push`, `LLVMBackend/ListRealloc.cpp` | Dolu liste iki katına C'nin `realloc`'u ile büyür: blok çoğu zaman yerinde büyür, büyük bloklar kopyalanmadan taşınır (MLIR'in açılımı her seferinde ayır-kopyala-bırak yapardı). Doluluk denetimi `(n ^ (n-1)) > n-1` biçimindedir; `(n & (n-1)) == 0` LLVM'de bit sayımına çevrilir ve popcnt'siz genel x86-64'te her `push`'ta ~20 komut olurdu. Liste hücresi hizalanmış adres hesabı (inttoptr) olmadan ayrılır; LLVM hücrenin nereden geldiğini görür ve döngüdeki `push`'un uzunluk yazmasını döngü dışına alabilir |
| Blok birleştirmeyen vector → llvm | `LLVMBackend/VectorToLLVM.cpp` | MLIR'in pass'inin aynısı, yalnızca "özdeş blokları birleştir" kapalı. Birleştirme `if c { lo = i } else { hi = j }` dallarını seçilmiş adrese yazan tek bloğa indiriyor, LLVM de bu değişkenleri yazmaca alamıyordu |
| `--fast-math` (isteğe bağlı) | `LLVMLowering.cpp` (`relaxFloatingPoint`) | Kullanıcının ondalıklı işlemlerine `reassoc`, `contract`, `nsz`, `arcp`, `afn` bayrakları (NaN / sonsuzluk bayrakları hariç): indirgeme döngüleri vektörleşir. Bayraklar indirme pass'lerinden önce konur; `sum()`'ın sonradan üretilen toplamaları bayraksız kalır, sırası değişmez |
| İşlemciye göre fonksiyon seçimi | `LLVMBackend/CpuDispatch.cpp`, `runtime/marlin_cpu.c` | x86-64'te `--cpu` verilmezse döngülü fonksiyonların generic ve x86-64-v3 kopyaları derlenir; adlarıyla çağrılan fonksiyon, program açılırken cpuid ile yazılan bayrağa göre birini çağıran küçük bir dağıtıcıdır. Kopyalar birbirini doğrudan çağırır (dağıtıcı sıcak döngüye girmez, içine alma bozulmaz). Ölçüm: `kucuk_matris` 1.7x, `matris_dongu` 1.3x, `matmul` 1.16x; program kodu %10-50 büyür |
| Kayan noktanın kısa yazılışı | `runtime/marlin_rt.c` (`format_fixed_fast`, `format_shortest`) | `str(x)` / `print(x)` geri okununca aynı değeri veren en kısa gösterimi verir. 1e-4 ile 1e15 arasında en fazla 15 anlamlı basamaklı değerler (koordinatlar, fiyatlar) snprintf yerine tamsayı aritmetiğiyle yazılır; geri kalanında deneme 15 basamaktan başlar. Çıktı eskisinin aynısı (33 milyon rastgele ve sınır değerde karşılaştırıldı); koordinat yazmak ~8 kat hızlı |
| TCP yanıtlarının birleştirilmesi | `runtime/std_tcp.c` (`marlin_tcp_reply`, `wake_if_polling`) | Sırada mesajı bekleyen bağlantının yanıtı çıkış tamponunda birikir, son yanıtla tek `send` gider; next poll'da beklemiyorsa uyandırma baytı yazılmaz. MadyaDB'de art arda gelen PING 113 binden 920 bin/sn'ye, SET 61 binden 350 bin/sn'ye (kayan nokta yazılışıyla birlikte) çıktı |
| `--cpu` | `NativeCodegen.cpp` | Varsayılan taşınabilir; `native` / `x86-64-v3` daha geniş vektör komutları (o işlemcide ve sonrakilerde çalışır) |

Bir döngünün sürümlenip sürümlenmediği `--emit=mlir` çıktısında görünür: sürümlenen döngü `scf.if` ile iki kez üretilir, ilk kopyasında `marlin_panic_index` çağrısı yoktur. Sürümlemeyi engelleyen şeyler (gövdede `push` / `pop` / `free` / `remove`, iç içe döngü, `break` / `return`, dolaylı çağrı, listeyi değiştiren bir fonksiyonun çağrılması ...) `SemaVersion.cpp`'nin başında yazılıdır.

**Çalışma süresini ölçmek.**

```bash
time ./deneme
```

C karşılıklarıyla karşılaştırmalı ölçüm için bkz. "CPU ölçümleri" (`bench/cpu/`).

**Bellek hatalarını aramak.** Program beklenmedik şekilde çöküyorsa (ör. dizi sınırı dışına yazma):

```bash
valgrind ./deneme        # gerekirse: sudo apt install valgrind
```

Sabit boyutlu dizilerin (`int[5]`) indeksleri çalışma zamanında denetlenmez; yalnızca sabit indeksler (`d[7]` gibi) derleme sırasında denetlenir. Listelerde (`list<int>`) ise her erişim denetlenir: sınır dışı indekste program mesajla durur.

---

## 8. Dilin kısa özeti

```
// Global değişkenler (başlangıç değeri sabit olmalı)
int sayac = 0;
float oran = 0.5;
// Başlangıç değeri olmadan (sıfır / boş string): dizi, string ve alanları
// sayı / bool / char / string olan struct. Değerleri fonksiyonlarda atanır.
string son_mesaj;
Ayar ayar;            // ayar.ad, ayar.deger ...

func topla(int a, int b) -> int {
    return a + b;
}

func main() -> void {
    // Değişkenler
    int x = 5;
    let y = 2.5;                  // tip başlangıç değerinden çıkarılır (float64)
    bool tamam = x > 3 && y < 10;
    string mesaj = "merhaba";
    int[4] dizi = [1, 2, 3, 4];
    dizi[0] = 10;

    // Koşullar
    if x > 10 {
        print("buyuk");
    } else if x > 3 {
        print("orta");
    } else {
        print("kucuk");
    }

    // Döngüler
    for i in 0 .. 10 { }              // 0'dan 9'a
    for i in 0 .. 10 step 2 { }       // 0, 2, 4, 6, 8
    for eleman in dizi { }            // dizinin her elemanı
    while x > 0 { x = x - 1; }
    parallel for i in 0 .. 4 { dizi[i] = i * i; }   // yinelemeler çekirdeklere dağıtılır
    // break ve continue döngülerin içinde kullanılabilir

    // Lambdalar
    let kare = (int n) -> int | n * n;
    print(kare(4), topla(2, 3));

    // Listeler: büyüyebilen diziler
    list<int> l = [1, 2, 3];
    list<float> bos = [];             // boş liste (tipi yazmak şart)
    push(l, 4);                       // sona ekle
    int son = pop(l);                 // sondan çıkar ve döndür
    l[0] = 10;
    print(len(l), l[0], son);
    for eleman in l { }

    // Matrisler
    matrix<float> a = [[1, 2], [3, 4]];
    matrix<float> b = ones(2, 2);     // zeros(r, c), ones(r, c), fill(r, c, deger)
    matrix<float> c = a + b * 2;      // eleman eleman; sayıyla işlem her elemana uygulanır
    matrix<float> d = matmul(a, b);   // matris çarpımı
    c[0, 1] = 7;                      // eleman erişimi: [satır, sütun]
    print(rows(c), cols(c), sum(c));
    print(transpose(a));              // matris tek başına yazdırılır, her satır ayrı satırda

    // Boyut sayısı: matrix<T, N>.  matrix<T> ile matrix<T, 2> aynı tiptir.
    matrix<int, 1> v = [1, 2, 3];             // tek boyut (vektör)
    matrix<float, 3> t = zeros(4, 8, 8);      // üç boyut
    t[0, 2, 5] = 1;
    print(shape(t, 0), shape(t, 2));          // 4 8
}
```

**Tipler:** `int8` `int16` `int` `int64`, `uint8` `uint16` `uint` `uint64`, `float` (32 bit) `float64`, `bool`, `char`, `string`, sabit boyutlu diziler (`int[5]`), listeler (`list<int>`), map'ler (`map<string, int>`), matrisler (`matrix<float>`), fonksiyon tipleri (`(int) -> int`), struct'lar (`struct Nokta { ... }`).

**Sayı sabitleri:** `42` tamsayıdır (`int`; sığmazsa `int64` / `uint64`). Nokta ya da üs içeren sabit `float64`'tür: `3.14`, `1.5e-3` (= 0.0015), `2E10`, `1e300`. Üslü yazımda nokta gerekmez; `1e3` de ondalıktır (1000.0), bu yüzden dizi boyutu olarak kullanılamaz. `float64`'ün sınırını (yaklaşık 1.8e308) aşan sabit derleme hatasıdır; çok küçük sabit (`1e-400`) 0.0 olur.

**Dizi mi, liste mi?**

| | Dizi `int[5]` | Liste `list<int>` |
|---|---|---|
| Boyut | Kaynak kodda sabit | Çalışırken değişir (`push`, `pop`) |
| Fonksiyona verme | Boyut tipin parçası: `int[5]` alan fonksiyon yalnızca 5 elemanlı dizi alır | Her uzunlukta liste alır |
| Fonksiyondan döndürme | Yok | Var |
| Sınır denetimi | Yalnızca sabit indekste, derlerken | Her erişimde, çalışırken |
| `[1, 2, 3]` yazınca | `let a = [1, 2, 3];` dizi oluşturur | Tipi yazarsan liste olur: `list<int> l = [1, 2, 3];` |

Listeler **başvuru** olarak dolaşır: `list<int> b = a;` listeyi kopyalamaz, `a` ve `b` aynı listeyi gösterir; birine eklenen eleman diğerinde de görünür. Fonksiyona verilen liste de aynı listedir, fonksiyon onu değiştirebilir.

Listelerin belleği kendiliğinden geri verilmez; program bitene kadar yaşar. Uzun çalışan bir programda işi biten listeyi `free(l)` ile bırakabilirsin (bıraktıktan sonra o listeyi kullanma). Liste elemanları sayı, `bool`, `char`, `string`, fonksiyon, görev (`task<T>`) ya da struct olabilir.

Bir istisna: fonksiyona **doğrudan verilen liste literali** (`toplam([1, 2, 3])`, `pg.query(db, sql, [pg.arg_int(5)])`) çağrının deyimi bitince kendiliğinden bırakılır. Literalin adı olmadığı için onu `free` edemezdin. Bunun koşulu, fonksiyonun listeyi yalnızca **ödünç alması**: listeyi okuması, üzerinde dönmesi, uzunluğunu sorması ya da yine ödünç alan bir fonksiyona vermesi. Listeyi döndüren, bir yere saklayan ya da `free` eden fonksiyona verilen literal bırakılmaz. Derleyici bunu kendisi çıkarır.

**Matrisler**

`matrix<T, N>` N boyutlu bir sayı tablosudur. Eleman tipi sayısal olmalıdır (`int`, `float64` ...).

| Yazım | Anlamı |
|---|---|
| `matrix<int, 1>` | Tek boyut: vektör |
| `matrix<int>` ya da `matrix<int, 2>` | İki boyut: matris (ikisi aynı tiptir) |
| `matrix<float, 3>` | Üç boyut |

- **Boyut sayısı kaynak kodda sabit bir sayı olmalıdır** (`matrix<int, n>` olmaz) ve tipin parçasıdır: `matrix<int, 2>` ile `matrix<int, 3>` farklı tiplerdir, birbirine atanamaz. (Aralarındaki eleman eleman işlemler için bkz. yayınlama.)
- **Her boyutun uzunluğu ise çalışırken belli olur:** `zeros(n, m, k)` yazılabilir.
- **İndeksleme boyut sayısı kadar indeks ister:** `v[i]`, `m[i, j]`, `t[i, j, k]`.
- **`matmul`, `transpose`, `rows`, `cols` yalnızca iki boyutlu matrislerde çalışır.** Diğer her şey (eleman eleman işlemler, `sum`, `print`, `shape`) her boyut sayısında çalışır.
- **`shape(m, i)`** i. boyutun uzunluğunu verir; `i` sabit bir sayı olmalıdır (`shape(t, 0)`).
- Tek boyutlu matris ile liste farklı şeylerdir: `list<float>` büyüyen bir kaptır ve başvurudur; `matrix<float, 1>` sabit uzunlukta bir vektördür ve değerdir.

- **`+ - * /` eleman eleman çalışır.** `a * b` karşılıklı elemanları çarpar; matris çarpımı için `matmul(a, b)` kullanılır. Karşı taraf bir sayıysa her elemana uygulanır (`a * 2`, `a + 1`).
- **Yayınlama:** boyut sayıları farklı iki matris arasında az boyutlu olan, çok boyutlunun son boyutları boyunca tekrarlanır. Az boyutlunun boyutları çok boyutlunun SON boyutlarıyla aynı uzunlukta olmalıdır: `(n x d) - (d)` her satırdan aynı vektörü çıkarır (`x - mean(x, 0)` sütunları ortalar), `(2 x 3 x 4) * (3 x 4)` her dilimi aynı matrisle çarpar. Sonuç çok boyutlunun şeklindedir. NumPy'den farklı olarak uzunluğu 1 olan boyut yayınlanmaz: satırlara ayrı ayrı işlem için `transpose(transpose(x) / s)` yazılabilir.
- **Matrisler değer olarak davranır.** `matrix<int> b = a;` bir kopya oluşturur; `b`'yi değiştirmek `a`'yı etkilemez. (Listelerde durum tersidir: onlar başvurudur.) Bir işlemin sonucu her zaman yeni bir matristir: `a = a + b` yazınca `a` yeni sonucu gösterir.
- **Fonksiyona verilen matris kopyalanmaz ama fonksiyon onu değiştiremez.** Değiştirmek gerekiyorsa içeride bir kopya alınır: `matrix<int> m = parametre;`.
- **Bir ifadedeki eleman eleman işlemler tek seferde hesaplanır.** `a + b * 2 - c` üç ayrı döngü ve iki geçici matris yerine tek döngü olur. `sum(a * b)` de çarpım için matris ayırmaz. Bu yüzden işlemi tek ifadede yazmak, ara değişkenlere bölmekten daha hızlıdır. Sonuç bir değişkene atanırken (`x = x * 0.5 + b`) yeni matris ayrılmaz; değişkenin kendi belleğine yazılır.
- **Belleği derleyici yönetir.** Matrisler kendiliğinden bırakılır; `free` gerekmez.
- **`sum` her zaman aynı sonucu verir.** Ondalıklı sayılarda toplama sırası son basamakları etkiler; `sum`'ın sırası sabittir ve programın kaç çekirdekte, hangi işlemcide çalıştığına bağlı değildir. Elemanlar (satır satır) 4096'lık bloklara bölünür; blokta 8 kısmi toplam vardır (k numaralı kısmi toplam, blok içindeki konumu 8'e bölününce k kalanını veren elemanları toplar), bunlar `((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7))` olarak birleşir, bloğun 8'li gruba sığmayan son elemanları sırayla eklenir; blok toplamları soldan sağa toplanır. Sonuç, elemanları bir döngüde soldan sağa toplamaktan son basamaklarda farklı olabilir (yuvarlama hatası ise genellikle daha küçüktür). Büyük matrislerde bloklar çekirdeklere dağıtılır.

- **Boyutlar ve indeksler çalışırken denetlenir.** Farklı boyutta iki matrisi toplamak, sınır dışı bir elemana erişmek ya da boyutları uymayan `matmul` programı açıklayıcı bir mesajla durdurur.
- Matris tanımlarken başlangıç değeri şarttır (`zeros(3, 4)` gibi). `[[1, 2], [3, 4]]` yazımı yalnızca tip belliyken matris olur; iç içelik derinliği boyut sayısı kadar olmalıdır.
- `print` son boyutu bir satır olarak yazar: vektör tek satır, matris satır satır, üç ve üstü boyutta iki boyutlu dilimler aralarında boş satırla.

**İndirgemeler:**

```
matrix<float64> x = ...;            // n x d
float64 toplam = sum(x);            // bütün elemanlar: sum, min, max, mean
matrix<float64, 1> s = sum(x, 0);   // 0. boyut boyunca: sütun toplamları (d)
matrix<float64, 1> r = max(x, 1);   // 1. boyut boyunca: satırların en büyüğü (n)
matrix<int64, 1> a = argmin(x, 1);  // her satırın en küçük elemanının sütunu
int64 i = argmax(v);                // vektörde en büyük elemanın indeksi
```

- `sum`, `min`, `max`, `mean`: tek argümanla bütün elemanlar (sayı döner), ikinci argümanla o boyut boyunca (bir boyut eksik matris döner). Boyut numarası sabit olmalıdır. `mean` tamsayı matriste `float64` döner.
- `argmin` / `argmax`: tek argümanlısı yalnızca vektörde; matriste boyut verilir (`argmin(d, 1)`: k-means'te her noktanın en yakın merkezi). Sonuç `int64`; eşitlikte en küçük indeks; boş boyutta -1.
- Boş boyutun toplamı 0, ortalaması NaN; en küçüğü +sonsuz (tamsayıda tipin en büyük değeri), en büyüğü -sonsuz.
- Sonuç her çalıştırmada aynıdır (GPU'da da): büyük matrislerde boyut parçalara bölünür, parçalar sabit sırayla birleşir.

**Dilim, şekil ve listeye dönüşüm:**

```
matrix<float64> ust = x[0:10, :];           // ilk 10 satır (yeni matris)
matrix<float64, 1> sutun = x[:, 2];         // 2. sütun: tek indeks o boyutu düşürür
matrix<float64, 1> satir = x[i, 1:];        // i. satırın 1. sütundan sonrası
matrix<float64> m = reshape(v, 3, 4);       // aynı elemanlar (satır sırasıyla), yeni şekil
matrix<float64, 1> w = to_matrix(liste);    // list<sayı> → vektör
list<float64> l = to_list(w);               // vektör → yeni liste (free ile bırakılır)
```

- Dilim her boyut için bir öğe ister: `a:b` (`a` dahil, `b` hariç; `a` yazılmazsa 0, `b` yazılmazsa boyutun sonu), `:` bütün boyut, tek indeks o boyutu sonuçtan çıkarır. Sınırlar çalışırken denetlenir. Sonuç her zaman yeni bir matristir (dilime atama, `x[0:2, :] = ...`, şimdilik yok).
- `reshape` eleman sayısını değiştiremez; değişirse program mesajla durur.
- `to_matrix` / `to_list` CPU'da çalışır (`@GPU` fonksiyonda listeler yoktur).

**Stringler**

```
string ad = "dunya";
string selam = "merhaba " + ad;       // birleştirme: yeni bir string üretir
print(selam, len(selam));             // merhaba dunya 13
print(selam[0]);                      // m   (s[i] bir char'dır)

if ad == "dunya" && "abc" < "abd" { } // içeriğe göre, sözlük sırasıyla

string metin = "x = " + str(42);      // str: sayı, bool ya da char → string
int64 n = to_int("40") + 2;           // to_int / to_float: string → sayı
float64 f = to_float("2.5");

list<string> isimler = ["ali", "veli"];
push(isimler, "ayse");
```

- **Stringler değişmez.** `s[0] = 'a'` yazılamaz; her işlem (`+`, `str`) yeni bir string üretir. Bu yüzden atama ve fonksiyona verme kopyalamaz: `string b = a;` aynı metni gösterir ve bu güvenlidir.
- **Belleği derleyici yönetir.** Stringler kendiliğinden bırakılır; `free` gerekmez. Her stringin onu kaç yerin (değişken, liste ya da dizi elemanı, struct alanı) tuttuğunu sayan bir sayacı vardır; tutan kalmayınca bellek geri verilir. `a + b + c` ya da `print("x" + str(n))` gibi ifadelerdeki ara değerler deyim bitince bırakılır; `s = s + "x"` eski değeri bırakır.
  - Bir string listeye konduğunda liste de onu tutar. Listeler elle bırakıldığı için içindeki stringler `free(l)` çağrılınca (ya da eleman çıkarılınca, üzerine yazılınca) bırakılır.
  - `free(s)` hâlâ yazılabilir ama hiçbir şey yapmaz.
- **Uzunluk ve indeks bayt sayar.** Metin UTF-8'dir: Türkçe harfler (ş, ğ, ı ...) iki bayt tutar, yani `len("ş")` 2'dir ve `s[i]` böyle bir harfin yarısını verebilir.
- **Karşılaştırma** bayt bayt, sözlük sırasıyladır (`"Z" < "a"`: büyük harfler önce gelir).
- **`to_int` ve `to_float`** metnin tamamı bir sayı değilse programı mesajla durdurur (baştaki ve sondaki boşluklar sayılmaz).
- `+` yalnızca iki string arasında çalışır; sayıyı eklemek için `str(...)` kullan.
- Başlangıç değeri verilmeyen string boştur. String; listede, dizide ve struct alanında tutulabilir. Global string değişkeni ve `@GPU` fonksiyonlarda string yoktur.
- Sınır dışı indeks (`s[100]`) programı mesajla durdurur.

**Struct'lar**

Struct, adlandırılmış alanlardan oluşan kendi tipindir.

```
struct Nokta {
    float64 x;
    float64 y;
}

struct Cember {
    Nokta merkez;                 // alan başka bir struct olabilir
    float64 r;
    list<int> etiketler;
}

func otele(Nokta p, float64 dx) -> Nokta {
    p.x = p.x + dx;
    return p;
}

func main() -> void {
    Nokta a = Nokta(1, 2);        // alanlar tanım sırasıyla verilir
    Nokta b = a;                  // kopya
    b.x = 10;                     // a.x hâlâ 1
    Nokta c;                      // başlangıç değeri yok: sayılar 0, liste boş
    c = otele(a, 5);
    print(c.x, otele(a, 1).x);

    Cember cm = Cember(Nokta(0, 0), 2.5, [1, 2]);
    cm.merkez.x = 7;
    push(cm.etiketler, 3);
}
```

- **Alan tipleri:** sayılar, `bool`, `char`, `string`, dizi (`int[3]`), liste, matris, fonksiyon (`(int) -> int f;`) ve başka bir struct. Bir struct kendisini içeremez.
- **Oluşturma:** `Nokta(1, 2)`. Argümanlar alanların tanım sırasıyladır ve hepsi verilmelidir.
- **Struct üzerindeki her işlem, alanlarına tek tek uygulanan işlemdir.** Bu yüzden her alan kendi tipinin kuralına uyar:

  | Alan tipi | `b = a` ile | Fonksiyona verilince |
  |---|---|---|
  | Sayı, `bool`, `char`, `string`, fonksiyon | Kopyalanır | Kopyalanır |
  | Dizi | Kopyalanır | Aynı dizi verilir: fonksiyon elemanlarını değiştirirse çağıran da görür |
  | Matris | Kopyalanır | Kopyalanmaz ama fonksiyon değiştiremez |
  | Liste | Paylaşılır: ikisi aynı listeyi gösterir | Aynı liste verilir |

- Fonksiyonlar struct alabilir ve döndürebilir; lambdalar da. Dönen struct'ın alanına doğrudan erişilebilir: `otele(a, 1).x`.
- `public struct` başka modüllerden kullanılabilir (`s.Nokta p = s.Nokta(1, 2);` ya da `from sekil import Nokta;`). Yazılmazsa struct private'tır.
- Matris ya da fonksiyon alanı olan struct başlangıç değeri olmadan tanımlanamaz.
- **Fonksiyon alanı** çağrılarak kullanılır; struct listesiyle bir yönlendirme tablosu kurulabilir:

  ```
  struct Komut {
      string ad;
      (int) -> int isle;
  }

  list<Komut> komutlar = [Komut("kare", (int x) -> int | x * x), Komut("ikikat", (int x) -> int | x * 2)];
  for i in 0 .. len(komutlar) {
      if komutlar[i].ad == "kare" { print(komutlar[i].isle(5)); }   // 25
  }
  ```
- Struct'lar `+`, `==` gibi işleçlerle kullanılamaz ve `print` ile bütün olarak yazdırılamaz; alanları tek tek kullanılır.
- **Global struct:** alanları sayı, `bool`, `char` ya da string olan struct global olarak tanımlanabilir (başlangıç değeri olmadan; alanlar sıfır ve boş string başlar). Bütün olarak (`ayar = Ayar("hiz", 7);`) ya da alan alan (`ayar.deger = 8;`) atanır; başka modülden `m.ayar.deger` ile okunur. Görevler okuyabilir ama yazamaz.
- **Henüz olmayanlar:** struct dizisi (`Nokta[3]`), liste / matris / fonksiyon alanlı global struct, `@GPU` fonksiyonlarda struct.

**Struct listesi (`list<Nokta>`)**

```
list<Nokta> l = [Nokta(1, 2), Nokta(3, 4)];   // ya da: list<Nokta> l;  (boş)
push(l, Nokta(5, 6));

print(len(l), l[0].x);       // alan okuma
l[1].x = 30.0;               // tek alana yazma
l[2] = Nokta(7, 8);          // elemanı bütün olarak değiştirme
Nokta p = l[0];              // eleman okunur: p bir kopyadır
Nokta son = pop(l);

for q in l {                 // q her yinelemede elemanın kopyasıdır
    print(q.x, q.y);
}
```

- Liste yine **başvurudur** (`list<Nokta> b = l;` aynı listeyi gösterir), elemanları ise **değerdir**: `Nokta p = l[0];` bir kopya verir, `p.x = 9` listeyi değiştirmez. Listedeki elemanı değiştirmek için indeksle yazılır: `l[0].x = 9`.
- Eleman struct'ı her tipten alan taşıyabilir. Alanlar yukarıdaki tablodaki kurallara uyar:
  - **Matris ve dizi alanı elemana aittir.** `push(l, k)` ve `l[i] = k` bunları kopyalar; `l[i].m[0, 0] = 1.0` ve `l[i].puanlar[2] = 5` listedeki elemanı yerinde değiştirir.
  - **Liste alanı paylaşılır.** `Kayit k = l[i];` sonrasında `k.etiketler` ile `l[i].etiketler` aynı listedir.
- `free(l)` listeyi, elemanlarının matris ve dizilerini bırakır; elemanların tuttuğu stringler de bırakılır. Elemanların içindeki listeler bırakılmaz (başka yerden de gösteriliyor olabilirler); gerekiyorsa önce onlar bırakılır: `free(l[i].etiketler)`.
- Struct'ın alanı da struct listesi olabilir (`struct Sekil { list<Nokta> noktalar; }`), bunların listesi de (`list<Sekil>`): `sekiller[1].noktalar[0].x = 2.0`.
- `for p in l` döngü değişkeni değiştirilemez (`p.x = 1` hatadır).
- `parallel for` içinde her yineleme yalnızca kendi elemanına yazabilir: `l[i].x = l[i].x * 2` geçerlidir, `l[0].x = ...` ve `push(l, ...)` değildir. Elemanların içindeki listelere (`l[i].etiketler[0] = ...`) paralel döngüde yazılamaz: iki eleman aynı listeyi paylaşıyor olabilir.
- Literal yalnızca tipi belli olan yerde yazılabilir: `let l = [Nokta(1, 2)];` hatadır, `list<Nokta> l = [Nokta(1, 2)];` yazılır.
- Bir struct, kendi listesini içeremez (`struct Dugum { list<Dugum> cocuklar; }` hatadır). Bunun sebebi saklama biçimidir: `list<Nokta>` bellekte alan başına bir liste olarak durur (bütün `x`'ler bir arada, bütün `y`'ler bir arada), kendisini içeren bir yapı sonsuza açılırdı.
- Global struct listesi ve `@GPU` fonksiyonlarda struct listesi yoktur.

**Map (`map<K, V>`)**

Anahtardan değere eşleme. Anahtarlar **eklenme sırasını korur**: `for k in m` ve `keys(m)` anahtarları eklendikleri sırayla verir.

```
map<string, int> fiyat = [];          // boş map (ya da: map<string, int> fiyat;)
fiyat["elma"] = 3;                    // anahtar yoksa eklenir
fiyat["elma"] = 5;                    // varsa değeri değişir (sırası değişmez)
print(fiyat["elma"], len(fiyat));     // 5 1
if has(fiyat, "armut") { ... }        // anahtar var mı?
bool silindi = remove(fiyat, "elma"); // vardıysa siler, true döner
for k in fiyat { print(k, fiyat[k]); }
list<string> ks = keys(fiyat);        // anahtarların yeni bir listesi (free ile bırakılır)
free(fiyat);
```

- Anahtar: tamsayılar, `char`, `bool` ya da `string`. Değer: liste elemanı olabilen her şey (sayı, `bool`, `char`, `string`, fonksiyon, görev, struct).
- Olmayan bir anahtarı **okumak** programı mesajla durdurur (`map'te "x" anahtari yok`); önce `has` ile bakılır.
- Değer struct ise alanı yerinde değiştirilebilir: `yer["a"].x = 3.0` (anahtar olmalıdır).
- Map de listeler gibi **başvurudur**: `map<string, int> b = a;` aynı map'i gösterir, fonksiyona verilen map'i fonksiyon değiştirebilir. Belleği kendiliğinden bırakılmaz: `free(m)`.
- Struct alanı olabilir (`struct Depo { map<string, int> stok; }`), fonksiyondan döndürülebilir.
- `remove` sonraki anahtarları bir öne kaydırır (sıra korunsun diye); bu yüzden map'in büyüklüğüyle orantılı sürer. `for k in m` döngüsünün içinde map'ten anahtar silinmemelidir.
- `parallel for` içinde map yalnızca okunur (`m[k]`, `has`, `len`); yazma ve `remove` yasaktır.
- Şimdilik yok: global map, `@GPU` fonksiyonlarda map, map'i göreve (`marl`) verme, `list<map<...>>`, dolu map literali (`["a": 1]`).

**Modüller (`import`)**

Her `.marl` dosyası bir modüldür. Bir dosya, başka bir dosyanın fonksiyonlarını ve global değişkenlerini `import` ile kullanır. `import` satırları dosyanın en başında durur.

```
import araclar.vektor;                         // araclar/vektor.marl
import araclar.vektor as v;                    // kısa ad vererek
from araclar.vektor import norm, ic as nokta;  // isimleri doğrudan alarak

func main() -> void {
    print(araclar.vektor.norm(3.0, 4.0));
    print(v.norm(3.0, 4.0));
    print(norm(3.0, 4.0), nokta(1.0, 2.0));
    v.sayac = 0;                               // modülün global değişkeni
}
```

- **Modül yolu dizin ayırıcısı yerine nokta ile yazılır:** `araclar.vektor`, `araclar/vektor.marl` dosyasıdır. Dosya önce import eden dosyanın dizininde, sonra `-I` ile verilen dizinlerde aranır.
- **Bir modül yalnızca kendi tanımlarını ve import ettiklerini görür.** `a`, `b`'yi; `b` de `c`'yi import ediyorsa `a`, `c`'nin isimlerini göremez (kendisi import etmelidir).
- **Farklı modüllerdeki aynı adlı fonksiyonlar çakışmaz.** `from` ile alınan isim dosyadaki bir tanımla çakışıyorsa `as` ile başka ad verilir.
- **Modüller birbirini import edebilir** (`a` → `b` → `a`).
- **Program derlenen dosyanın `main`inden başlar.** Import edilen dosyalardaki `main` sıradan bir fonksiyondur.
- **Yalnızca `public` tanımlar import edilebilir.** Fonksiyonun ya da global değişkenin başına `public` yazılmazsa tanım private'tır: yalnızca kendi dosyasında kullanılır. `private` yazmak isteğe bağlıdır, yazmamakla aynıdır.

  ```
  public int sayac = 0;                  // başka modüller okuyup yazabilir
  float64 PI = 3.14159;                  // private

  public func alan(float64 r) -> float64 { return PI * r * r; }
  private func yardimci() -> int { return 1; }     // `func yardimci()` ile aynı

  @GPU
  public func olcekle(matrix<float64> a, float64 k) -> matrix<float64> { return a * k; }
  ```

  `@GPU` / `@CPU` en üstte, `public` ondan sonra yazılır. Public bir fonksiyon kendi dosyasındaki private fonksiyonları çağırabilir.
- `@CPU` / `@GPU` ve `parallel for` kuralları modüller arasında da aynen geçerlidir.
- `std` ile başlayan modül adları standart kütüphaneye ayrılmıştır (aşağıda); kendi dosyalarına bu adı veremezsin.
- Yerleşik fonksiyonlar (`print`, `sqrt`, `zeros` ...) import gerektirmez.

**Standart kütüphane (`std`)**

Derleyiciyle birlikte gelen modüller. Diğer modüller gibi `import` ile kullanılır:

```
import std.string as str;
import std.file as file;

func main() -> void {
    file.write_text("sayilar.txt", "3,5,8\n");
    list<string> parcalar = str.split(str.trim(file.read_text("sayilar.txt")), ",");
    int64 toplam = 0;
    for p in parcalar {
        toplam = toplam + to_int(p);
    }
    print(toplam);      // 16
}
```

| Modül | Fonksiyonlar |
|---|---|
| `std.string` | `substr(s, start, length)` `find(s, part)` `find_from(s, part, start)` `contains(s, part)` `starts_with(s, prefix)` `ends_with(s, suffix)` `replace(s, old, new)` `trim(s)` `upper(s)` `lower(s)` `split(s, sep)` `join(parts, sep)`; baytlar: `from_byte(b)` `byte_at(s, i)` |
| `std.file` | `exists(path)` `read_text(path)` `write_text(path, text)` `append_text(path, text)` `read_lines(path)` `remove(path)`; satır satır: `open(path, mode)` `read_line(f)` `eof(f)` `write(f, text)` `flush(f)` `sync(f)` `close(f)`; `rename(old_path, new_path)` |
| `std.io` | `read_line()` `eof()` — klavyeden okuma; `write(text)` — satır sonu eklemeden yazma; `flush()` — tamponda bekleyen çıktıyı hemen yazma (çıktı dosyaya ya da boruya giderken) |
| `std.os` | `args()` — komut satırı argümanları; `env(name)`; `exit(code)` |
| `std.time` | `now()` — 1970'ten beri geçen saniye; `sleep(seconds)` |
| `std.random` | `seed(n)` `random()` — [0, 1); `rand_int(low, high)` — [low, high); `rand_matrix(rows, cols)` |
| `std.math` | `PI` `E` sabitleri |
| `std.gpu` | `backend()` — `@GPU` fonksiyonların çalışacağı arka uç: `"cuda"`, `"vulkan"` ya da `"cpu"`; `device()` — aygıtın adı; `has_float64()` — aygıt float64 de yapabiliyor mu (aşağıda, GPU) |
| `std.postgres` | PostgreSQL: `connect` `close` `query(db, sql, params)` `exec(db, sql)` `begin` `commit` `rollback`; havuz `pool` `pool_query` `pool_exec` `acquire` `release`; parametreler `arg_text` `arg_int` `arg_float` `arg_bool` `arg_null`; sonuç `row_count` `column` `get_text` `get_int` `get_float` `get_bool` `is_null` `affected` `clear`; satırları struct'a: `scan(r.rows)` (aşağıda) |
| `std.sqlite` | SQLite (tek dosya, sunucusuz): `open(path)` (`":memory:"` bellekte); geri kalanı `std.postgres` ile aynı |
| `std.db` | Sürücülerin ortak satır kaynağı tipi `Rows` (kendi satır kaynağını yazmak için) |
| `std.tcp` | TCP istemcisi: `connect` `connect_timeout` `send` `read` `read_line` `read_line_max` `read_exact` `set_timeout` `ok` `closed` `error` `peer` `close_write` `close`; çok bağlantılı sunucu: `serve(port, f)` `serve_concurrent`; alt seviye `listen` `listen_on` `local_port` `set_raw` `set_max_line` `set_idle_timeout` `next` `next_timeout` `reply` `done` `drop` `remote` `close_server`; mesaj beklemeden gönderme `push(s, conn, veri)` `set_max_output` (aşağıda) |
| `std.http` | HTTP/1.1 sunucusu: `serve(port, rotalar)`; rotalar `get` `post` `put` `delete` `route(method, path, f)`; yanıtlar `text` `html` `json` `response` `redirect` `add_header`; istekten `header` `query_param` `form_value` `url_decode`; alt seviye `listen` `next` `respond` `handle` `dispatch` `close` (aşağıda) |

Bilinmesi gerekenler:

- **Hatalar iki türlüdür.** Tek adımlı fonksiyonlar işi yapamazsa programı mesajla durdurur: olmayan dosyada `read_text`, sınır dışı `substr`. Önceden denetlemek için `file.exists` var. `file.open` ise durdurmaz; döndürdüğü `File`'ın `ok` alanı açılıp açılmadığını söyler:

  ```
  file.File f = file.open("veri.txt", "r");      // "r" oku, "w" yaz, "a" sonuna ekle
  if f.ok {
      while !file.eof(f) {
          print(file.read_line(f));
      }
      file.close(f);
  }
  ```

- **String fonksiyonları yeni string döndürür**; bellekleri diğer stringler gibi kendiliğinden bırakılır. Konumlar bayt sayar; `find` bulamazsa -1 döner. `upper` / `lower` yalnızca İngilizce harfleri çevirir.
- **Dosyalar metin olarak okunur ve yazılır** (ikili dosya desteği yok). `read_line` satır sonunu atar.
- **Yazılanlar tamponlanır:** `close` ya da `flush(f)` ile dosyaya geçer; `sync(f)` ayrıca diske inmesini bekler (bilgisayar kapansa da kalır; yavaştır, ör. saniyede bir çağrılır). Bir dosyayı güvenle yenilemek için geçici dosyaya yazılır, `sync` edilir, sonra `rename(gecici, asil)`: okuyan yarım dosya görmez.
- **`random`**: tohum verilmezse program her çalıştığında aynı sayılar gelir (ölçümler tekrarlanabilsin diye). Farklı sayılar için `random.seed(...)`.
- **`parallel for` içinde** yalnızca `std.string` fonksiyonlarının çoğu çağrılabilir (`split` ve `join` hariç: liste değiştirirler). Dosya, girdi, zaman ve rastgele sayı fonksiyonları yan etkilidir; derleyici paralel döngüde reddeder.
- **`@GPU` fonksiyonlarda kullanılamaz** (sabitler dahil): hepsi CPU'da çalışır.
- Süre ölçmek için `std.time.now()` değil, dile gömülü `time()` kullan (saati geri gitmez).

**HTTP sunucusu (`std.http`)**

```
import std.http as http;

func anasayfa(http.Request req) -> http.Response {
    return http.html(200, "<h1>merhaba</h1>\n");
}

func selam(http.Request req) -> http.Response {
    return http.text(200, "merhaba " + http.query_param(req, "ad") + "\n");   // /selam?ad=Ayse
}

func kaydet(http.Request req) -> http.Response {
    http.Response res = http.json(201, "{\"uzunluk\": " + str(len(req.body)) + "}");
    http.add_header(res, "X-Sunucu", "marlin");
    return res;
}

func main() -> void {
    list<http.Route> rotalar = [];
    push(rotalar, http.get("/", anasayfa));
    push(rotalar, http.get("/selam", selam));
    push(rotalar, http.post("/kayit", kaydet));
    push(rotalar, http.get("/dosyalar/*", (http.Request req) -> http.Response | http.text(200, req.path)));
    http.serve(8080, rotalar);       // hiç dönmez; Ctrl+C ile durur
}
```

Tarayıcıdan `http://localhost:8080/` ya da `curl -i localhost:8080/selam?ad=Ayse` ile denenebilir.

- **İstek** (`http.Request`): `method`, `path`, `query` (`?` sonrası), `headers` (`list<http.Header>`, her biri `name` / `value`), `body`. `path` ve `query` yüzde kodlu ham haldedir; değerleri `query_param` çözer, yol için `url_decode` var. `header(req, ad)` büyük/küçük harf ayrımı yapmaz.
- **Yanıt** (`http.Response`): `status`, `headers`, `body`. `text` / `html` / `json` uygun `Content-Type` ile yanıt kurar. `Content-Length` ve `Connection` otomatik eklenir; elle verilemez. Başlık değerinde satır sonu varsa program durur (yanıta başka başlık sokulmasın diye).
- **Yönlendirme:** istek, yolu ve yöntemi uyan ilk rotaya gider. Yol birebir karşılaştırılır; `/dosyalar/*` önektir. Yöntemi `""` olan rota (`http.route("", yol, f)`) her yönteme uyar; GET rotası HEAD'e de yanıt verir. Yol uyup yöntem uymazsa 405, hiçbiri uymazsa 404.
- **Geçersiz istekler işleyiciye ulaşmaz:** sunucu kendisi 400 (bozuk istek, HTTP/1.1'de `Host` yok), 408 (istemci 10 saniyede isteği bitirmedi), 413 (gövde 8 MB'tan büyük), 431 (başlık 64 KB'tan büyük ya da 100'den fazla satır), 501 (`Transfer-Encoding` / chunked gövde), 505 (HTTP/1.x değil) döner.
- **Kendi döngün:** `serve` port dinlenemezse programı durdurur. Durumu kendin denetlemek ya da belli sayıda istekten sonra durmak için:

  ```
  http.Server s = http.listen(8080);
  if !s.ok { print(s.error); return; }
  for i in 0 .. 100 {
      http.handle(s, rotalar);                 // bir istek: next + dispatch + respond
  }
  http.close(s);
  ```

  `next(s)` sıradaki isteği bekler, `respond(req, res)` yanıtı gönderir ve yanıtın başlık listesini bırakır. İsteğin başlık listesi isteği alanındır: işin bitince `free(req.headers)` (`handle` ve `serve` bunu kendileri yapar).
- **Eşzamanlı sunucu:** `serve` istekleri sırayla işler. `http.serve_concurrent(port, rotalar)` her isteği ayrı bir görevde (`marl`, aşağıda) işler: yavaş bir işleyici diğer istekleri bekletmez, istekler çekirdeklere dağılır. Görev kuralları geçerlidir: işleyiciler global değişkene yazamaz ve paralel döngü içeremez (derleyici denetler). Kendi döngünde de aynısı yapılabilir:

  ```
  func cevapla(http.Request req, list<http.Route> rotalar) -> void {
      http.respond(req, http.dispatch(rotalar, req));
  }
  ...
  while true {
      http.Request req = http.next(s);
      marl cevapla(req, rotalar);     // istek ve rotalar göreve kopyalanır
      free(req.headers);
  }
  ```
- **Bağlantılar (keep-alive):** bir bağlantıdan art arda birçok istek gelebilir; HTTP/1.1'de bağlantı yanıttan sonra açık kalır, istemci `Connection: close` derse kapanır (HTTP/1.0'da yalnızca `Connection: keep-alive` isterse açık kalır). Yanıtı beklemeden gönderilen istekler (pipelining) sırayla yanıtlanır. Sunucu bütün bağlantıları aynı anda bekler (`poll`; Windows'ta `WSAPoll`): yavaş ya da boşta bekleyen bir istemci diğerlerini bekletmez. Yarım istek 10 saniye beklenir (sonra 408), boştaki bağlantı 5 saniye sonra kapanır.
- **Şimdilik:** Ağır bir işi hızlandırmak için işleyicinin içinde `parallel for` ya da `@GPU` fonksiyon kullanılabilir (sıralı `serve` ile). Parçalı (`Transfer-Encoding: chunked`) istek gövdesi çözülür, işleyici `req.body`'de düz metni görür; başka aktarım kodlamaları (gzip) 501 ile reddedilir. HTTPS yok; gerekirse sunucunun önüne nginx / caddy konur.

**HTTP istemcisi (`std.http.client`)**

```
import std.http as http;
import std.http.client as web;

web.Reply r = web.get("https://api.ornek.com/kullanicilar/7");
if !r.ok {
    print("istek gonderilemedi: " + r.error);   // adres, baglanti, TLS, zaman asimi
} else {
    print(r.status, web.header(r, "content-type"), r.body);
}
free(r.headers);

web.Reply p = web.post(url, to_json(k), "application/json");
web.Reply q = web.request("PUT", url, [http.Header("Authorization", "Bearer abc")], govde);
web.Reply z = web.request_timeout("GET", url, [], "", 2.0);   // 2 saniye
```

- `ok` yanıtın geldiğini söyler; sunucu 404 ya da 500 dese de `ok` doğrudur, kod `status`'tadır. Ağ hataları programı durdurmaz: `ok` yanlış, sebebi `error`'da.
- HTTPS sertifikası doğrulanır (süresi geçmiş ya da sahte sertifika reddedilir). Yalnızca `http://` ve `https://` adresleri kabul edilir. Yönlendirmeler en fazla 10 kez izlenir; sıkıştırılmış ve parçalı yanıtlar kendiliğinden açılır. Varsayılan zaman aşımı 30 saniye, yanıt en fazla 64 MB.
- Yanıtın başlık listesi çağıranındır: `free(r.headers)`. İstek gönderen fonksiyon yanıtı bekler; birçok isteği aynı anda göndermek için görevler (`marl`) kullanılır.
- libcurl ile çalışır. Program ona bağlanmaz, ilk istekte yükler: libcurl'ü olmayan makinede de açılır, istekler `ok` yanlış ve sebebiyle döner. Linux'ta sistemin `libcurl.so.4`'ü (`libcurl4` paketi), macOS'ta sistemin libcurl'ü kullanılır; Windows'ta derleyici `libcurl.dll`'i programın yanına koyar. Başka bir kopyayı kullanmak için: `MARLIN_CURL_LIBRARY=<dosya yolu>`.
- Ayrıştırıcının kaynağı `runtime/http_parser.c`'dir: soket kullanmaz, her kuralın yanında ilgili RFC maddesi yazar.

**TCP (`std.tcp`)**

Kendi protokolünü konuşan sunucular ve istemciler için (ör. satır satır komut alan bir veritabanı). İstemci:

```
import std.tcp as tcp;

tcp.Conn c = tcp.connect("127.0.0.1", 6380);     // ya da bir ad / IPv6; en fazla 10 sn bekler
if !c.ok { print(c.error); return; }
tcp.set_timeout(c, 5.0);                          // okumalar en fazla 5 sn bekler (varsayılan: sınırsız)
tcp.send(c, "GET anahtar\n");
string satir = tcp.read_line(c);                  // satır sonu olmadan
if !tcp.ok(c) { print(tcp.error(c)); }            // zaman aşımı, kapandı, hata
string blok = tcp.read_exact(c, 128);             // tam 128 bayt
tcp.close(c);
```

Sunucu (satır kipi: her satır bir mesaj, işleyicinin döndürdüğü yanıt olduğu gibi gönderilir):

```
func komut(tcp.Message m) -> string {
    if m.data == "PING" {
        return "PONG\n";
    }
    return "ERR bilinmeyen komut\n";
}

func main() -> void {
    tcp.serve(6380, komut);                       // hiç dönmez; serve_concurrent: her mesaj ayrı görevde
}
```

- **Okumalar tamponludur.** `read_line` bir satır (sonundaki `\n` ve `\r` atılır), `read_exact(c, n)` tam n bayt, `read` o an gelmiş baytları (en fazla 64 KB) döndürür; fazlası sonraki okumaya kalır. Okuma veri gelene kadar bekler; `set_timeout` ile sınırlanır.
- **Hatalar programı durdurmaz.** Başarısız okuma `""` döndürür; ayırmak için `tcp.ok(c)` (son işlem başarılı mı; boş satır da geçerli bir satırdır), `tcp.closed(c)` (karşı taraf kapattı ya da hata: bağlantı kullanılamaz) ve `tcp.error(c)`. Zaman aşımı bağlantıyı kapatmaz: okuma yeniden denenebilir. Karşı taraf kapattığında satır sonu olmadan kalan baytlar son satır olarak döner. Programı yalnızca kullanım hatası durdurur (`read_exact(c, -1)` gibi).
- **`close_write(c)`** yalnızca gönderme yönünü kapatır: karşı taraf verinin bittiğini görür, yanıt okunmaya devam edilir.
- **Sunucu bütün bağlantıları aynı anda bekler** (`poll`; Windows'ta `WSAPoll`): yavaş ya da boştaki bir istemci diğerlerini bekletmez. Gelen baytlar mesajlara bölünür: satır kipinde her satır (en fazla 1 MB, `set_max_line`; aşan bağlantı kapanır), ham kipte (`set_raw`) o an gelmiş baytların tamamı (en fazla 64 KB; çerçevelemeyi program yapar). Bir bağlantının mesajları sırayla işlenir: mesaj bitirilmeden aynı bağlantının sonraki mesajı verilmez.
- **Kendi döngün:**

  ```
  tcp.Server s = tcp.listen_on("127.0.0.1", 6380);   // listen(port): bütün arayüzler; port 0: boş bir port (local_port)
  if !s.ok { print(s.error); return; }
  while true {
      tcp.Message m = tcp.next(s);
      if m.closed {
          tcp.done(m);                 // m.conn numaralı bağlantı kapandı: ona ait durum bırakılabilir
      } else {
          tcp.reply(m, "tamam\n");     // ya da done(m): yanıtsız; drop(m): bağlantıyı kapat
      }
  }
  ```

  Beklerken periyodik iş yapan sunucu (süresi dolan kayıtları silmek, diske yazmak) `tcp.next_timeout(s, saniye)` kullanır: o sürede mesaj gelmezse `m.timeout` doğru olan boş bir mesaj döner (bitirilmesi gerekmez).

  **Mesaj beklemeden gönderme (bildirimler, abonelikler):** `tcp.push(s, conn, veri)` `conn` numaralı bağlantıya gönderir; bağlantı açık değilse `false` döner. Bağlantı numarası bir mesajdan öğrenilir (`m.conn`), bağlantı kapanınca (`m.closed`) bırakılır:

  ```
  if m.data == "SUBSCRIBE" {
      push(aboneler, m.conn);
      tcp.reply(m, "tamam\n");
  }
  ...
  for a in aboneler {
      tcp.push(s, a, "olay\n");
  }
  ```

  `push` her durumdaki bağlantıya (beklerken ya da mesajı işlenirken) ve herhangi bir görevden çağrılabilir; bir bağlantının yanıtları ve push'ları çağrı sırasıyla gider. `reply` ve `push` beklemez: istemci okumuyorsa baytlar bağlantının çıkış tamponunda bekler, `next` gönderir. Böylece yavaş bir istemci sunucuyu bekletmez. İstemci yanıt beklemeden art arda mesaj gönderdiyse (pipelining) yanıtlar birikir ve sıradaki son mesajın yanıtıyla tek gönderimde gider (Redis'teki gibi); tek tek gelen mesajın yanıtı hemen gönderilir. Tek iş parçacıklı `next` döngüsünde mesaj başına uyandırma da yapılmaz: art arda gelen küçük mesajlarda sistem çağrısı sayısı birkaç kat azalır. Çıkışında 256 KB'tan fazlası bekleyen bağlantının yeni mesajları verilmez. Çıkış tamponu 32 MB'ı (`set_max_output(s, bayt)`) aşan bağlantı kapanır.

  `next`'in döndürdüğü her mesaj tam bir kez `reply`, `done` ya da `drop` ile bitirilir. `m.conn` bağlantının sunucudaki numarasıdır (ham kipte mesajları bağlantıya göre birleştirmek için), `remote(m)` istemcinin adresi. Her bağlantı kapanınca bir kez `m.closed` mesajı gelir (sebebi önemsiz: istemci kapattı, hata, zaman aşımı, `drop`). `reply` başka bir iş parçacığından, örneğin bir görevden çağrılabilir: `marl isle(m)`. Ama dikkat: `await`'in aksine TCP çağrıları beklerken iş parçacığını tutar. Görev havuzunda çekirdek sayısı kadar iş parçacığı vardır; görevlerde uzun süre bekleyen okumalar (ör. her istemci için bir görev) havuzu doldurabilir. Bağlantıları beklemek için `next` döngüsü, işi dağıtmak için görevler kullanılır.
- **Sınırlar:** aynı anda en fazla 10000 bağlantı; boştaki bağlantı kapanmaz (`set_idle_timeout(s, saniye)` ile kapanır); gönderilenleri 30 saniye boyunca hiç okumayan istemcinin bağlantısı kapanır. Sunucu IPv4 adreslerinde dinler, istemci IPv4 ve IPv6'ya bağlanır. TLS yok.
- **İkili veri:** stringler bayt dizisidir; `std.string`'in `from_byte(b)` ve `byte_at(s, i)` fonksiyonları baytları kurar ve okur (ör. uzunluk önekli bir protokol).

**JSON (`std.json`, `from_json`, `to_json`)**

```
import std.json as json;

struct Kullanici {
    string ad;
    int yas;
    list<string> etiketler;
}

func kaydet(http.Request req) -> http.Response {
    json.Doc d = json.parse(req.body);
    if !d.ok {
        return http.text(400, "gecersiz JSON: " + d.error);   // "satir 1, sutun 9: ..."
    }
    Kullanici k = from_json(d.root);                       // tip bağlamdan gelir
    string hata = json.decode_error(d);                    // "$.yas: int32 tamsayi bekleniyordu, string bulundu"
    json.free(d);
    if hata != "" {
        return http.text(422, hata);
    }
    return http.json(200, to_json(k));                     // {"ad":"Ayse","yas":30,"etiketler":[...]}
}
```

- **Tipli:** `from_json(v)` bir JSON değerini bağlamın istediği tipe doldurur: sayılar, `bool`, `string`, struct (alanlar anahtarlara adlarıyla eşlenir, fazla anahtarlar yok sayılır), `list<T>`, `map<string, T>`, iç içe hepsi. `to_json(x)` bunlara ek olarak `char`, sabit diziler, her anahtarlı map ve `json.Value` yazar.
- **Güvenilmeyen girdi programı durdurmaz:** geçersiz JSON'da `d.ok` yanlıştır; olmayan alan ve `null` sıfır değer olur; yanlış tipteki değer de sıfır değer olur ama ilk hata yolu ile `json.decode_error(d)`'de durur (her `from_json` başında silinir). `int8` alana 300 gibi sınır dışı sayılar da hatadır.
- **Elle okuma** (şekli bilinmeyen veri): `json.get(v, "ad")`, `json.at(v, i)`, `json.length(v)`, `json.keys(v)`, `json.kind(v)` (`"null"`, `"bool"`, `"number"`, `"string"`, `"array"`, `"object"`, `"missing"`), `json.as_string` / `as_int` / `as_float` / `as_bool`. Olmayan anahtar `"missing"` döner, onun üzerinde de okumaya devam edilebilir.
- Belge değişmezdir ve görevler arasında paylaşılabilir; işi bitince `json.free(d)`. Tek istisna: aynı belge aynı anda iki görevde `from_json` ile çözülmemeli (hata belgeye kaydedilir); paralel döngüde `from_json` yoktur.
- Ayrıştırıcı katıdır (RFC 8259): sondaki virgül, yorum, tek tırnak, `NaN` yok; UTF-8 doğrulanır; iç içelik en fazla 256 seviye. Kaynağı `runtime/json_parser.c`.

**Veritabanı (`std.postgres`, `std.sqlite`)**

```
import std.postgres as pg;

struct Kullanici {
    int64 id;
    string ad;
    int yas;
}

func main() -> void {
    pg.Conn db = pg.connect("host=localhost dbname=uygulama user=marlin password=gizli");
    if !db.ok { print(db.error); return; }

    pg.Result r = pg.query(db, "INSERT INTO kullanici (ad, yas) VALUES ($1, $2) RETURNING id",
                           [pg.arg_text("Ayse"), pg.arg_int(31)]);
    if !r.ok { print(r.error, r.code); }        // code: SQLSTATE, ör. 23505
    else { print("yeni id:", pg.get_int(r, 0, 0)); }
    pg.clear(r);

    r = pg.query(db, "SELECT id, ad, yas FROM kullanici WHERE yas > $1", [pg.arg_int(18)]);
    list<Kullanici> l = scan(r.rows);           // her satır bir Kullanici
    pg.clear(r);
    for k in l { print(k.id, k.ad, k.yas); }
    free(l);

    pg.close(db);
}
```

`std.sqlite` aynı biçimdedir; yalnızca bağlantı `sql.open("veri.db")` ile açılır (`":memory:"` bellekte, geçici).

- **Parametreler** `$1`, `$2` ... ile verilir. Değerler SQL metnine hiç eklenmez, bu yüzden SQL injection olmaz. Değerleri SQL metnine `+` ile ekleme. NULL için `arg_null()`.
- **`scan(r.rows)`** satırları, adları sütun adlarıyla aynı olan struct alanlarına doldurur. Doldurulacak tip bağlamdan anlaşılır: `list<Kullanici> l = scan(r.rows);` bütün satırlar, `Kullanici k = scan(r.rows);` ilk satır (sonuç boşsa program durur). Sütun sırası önemli değildir, fazla sütunlar yok sayılır; eksik sütun programı durdurur (`AS` ile ad verilebilir). Alanlar sayı, `bool` ya da string olabilir. NULL değer alanın sıfır değeri olur (0, `false`, `""`); ayırt etmek gerekiyorsa `is_null`.
- **Satır / sütun numarasıyla da okunur:** `get_int(r, satir, sutun)`, `get_text`, `get_float`, `get_bool`, `is_null`, `column(r, "ad")`. NULL bir değere `get_int` programı durdurur.
- **Hatalar:** bağlanılamazsa `connect` durmaz (`ok` / `error`). Sorgu hataları da durdurmaz (`r.ok`, `r.error`, `r.code`). Programı yalnızca kullanım hataları durdurur (sınır dışı satır / sütun gibi).
- **Bellek:** her sonuç işi bitince `pg.clear(r)` ile bırakılır, bağlantı `pg.close(db)` ile kapatılır.
- **İşlem:** `pg.begin(db)`, `pg.commit(db)`, `pg.rollback(db)`. Başarısızsa `false` döner, sebebi `pg.last_error(db)`.
- **Görevler ve sunucular:** bir bağlantı aynı anda tek sorgu çalıştırır; aynı bağlantıyı kullanan görevlerin sorguları sıraya girer (bozulmaz). Sorguların aynı anda çalışması için havuz kullan ve onu global yap; görevler ve `serve_concurrent` işleyicileri global'i okuyabilir:

  ```
  pg.Pool havuz;

  func urunler(http.Request req) -> http.Response {
      pg.Result r = pg.pool_query(havuz, "SELECT ad, adet FROM urun WHERE adet >= $1",
                                  [pg.arg_int(to_int(http.query_param(req, "en_az")))]);
      list<Urun> l = scan(r.rows);
      pg.clear(r);
      ...
  }

  func main() -> void {
      havuz = pg.pool("host=localhost dbname=uygulama user=marlin password=gizli", 8);
      ...
      http.serve_concurrent(8080, rotalar);
  }
  ```

  İşlem (transaction) için havuzdan bir bağlantı ayrılır: `pg.Conn c = pg.acquire(havuz); ... pg.release(havuz, c);`
- **SQLite** derleyicinin çalışma zamanına gömülüdür; hiçbir şey kurmak gerekmez.
- PostgreSQL sürücüsü PostgreSQL'in resmi C kütüphanesi **libpq**'yu kullanır. Program ona bağlanmaz, ilk bağlantıda yükler: bulunamazsa `connect` / `pool` başarısız olur ve sebebi (kurulum önerisiyle) `error`'dadır. Kurulum: Linux `sudo apt install libpq5`, macOS `brew install libpq`; Windows'ta derleyici `libpq.dll`'i programın yanına koyar. Başka bir kopyayı kullanmak için: `MARLIN_PQ_LIBRARY=<dosya yolu>`.

Kütüphanenin kaynağı `std/` dizinindedir ve okunabilir. Her modül, C ile yazılmış küçük bir çekirdeğin (`runtime/std_*.c`) üzerine marlin ile yazılmıştır; C fonksiyonları `extern func` ile bildirilir. `extern` yalnızca bu dizindeki dosyalarda yazılabilir.

**Paralel döngü**

```
parallel for i in 0 .. n {
    sonuc[i] = agir_hesap(veri[i]);
}
```

`parallel for`, yinelemeleri işlemcinin çekirdeklerine dağıtır; ağır bir hesabı çok çekirdekli makinede birkaç kat hızlandırır. Yinelemeler aynı anda çalıştığı için iki yinelemenin aynı veriye yazmaması gerekir. Derleyici bunu denetler ve uygun olmayan döngüyü derlemez:

- **Döngü dışındaki bir değişkene atama yapılamaz** (`toplam = i` olmaz); yalnızca birikim yapılabilir (aşağıda).
- **Dışarıdaki dizi, liste ya da matrisin elemanına yalnızca döngü değişkeniyle indekslenerek yazılabilir:** `a[i] = ...`, `m[i, j] = ...` olur; `a[0] = ...` ya da `a[i + 1] = ...` olmaz (birikim hariç).
- **Döngüde yazılan bir dizi, aynı döngüde yalnızca aynı indeksle okunabilir:** `a[i] = a[i] + 1` olur; `a[i] = a[i - 1]` olmaz (başka bir yinelemenin yazdığı eleman).
- **`push`, `pop`, `free`, `break` ve `return` kullanılamaz.** `continue` serbesttir.
- **Çağrılan fonksiyonlar paylaşılan veriyi değiştirmemelidir:** global değişkene yazan, parametre olarak aldığı diziyi/listeyi değiştiren ya da böyle bir fonksiyonu çağıran fonksiyonlar paralel döngüden çağrılamaz. Lambda ve fonksiyon değişkenleri de çağrılamaz.

**Birikim:** toplam, en küçük, en büyük ve histogram gibi her yinelemenin katkı yaptığı sonuçlar doğrudan yazılabilir:

```
float64 toplam = 0.0;
int64 enKucuk = 1000000;
matrix<float64> merkez = zeros(k, 2);      // k-means: kümelere göre toplam
parallel for i in 0 .. n {
    toplam = toplam + x[i, 0] * x[i, 0];
    enKucuk = min(enKucuk, uzunluk[i]);
    int j = atama[i];
    merkez[j, 0] = merkez[j, 0] + x[i, 0];
    say[j] = say[j] + 1;
}
```

- Biçimler: `x = x + e` (ya da `x = x + a - b ...`, `x = e + x`), `x = x - e`, `x = min(x, e)`, `x = max(x, e)` (argümanlar yer değiştirebilir). Hedef döngünün dışında tanımlı bir sayı değişkeni ya da dışarıdaki dizi / liste / matrisin herhangi bir elemanıdır (`a[j]`, `m[j, 0]`; indeks yan etkisiz olmalı). `e` hedefi içermemelidir.
- Hedef döngüde başka biçimde okunamaz ya da yazılamaz ve hep aynı işlemle biriktirilir (`+`/`-`, `min` ya da `max`); değeri döngüden sonra kullanılır. Tamsayı hedefe ondalıklı değer eklenemez. Global değişkene birikim yapılamaz.
- **CPU'da sonuç her zaman aynıdır:** yinelemeler en çok 256 parçaya bölünür (sayı çekirdek sayısına değil yineleme sayısına bağlıdır), her parça kendi kopyasında biriktirir, kopyalar sabit sırayla birleşir. Ondalıklı toplamlar da her makinede ve her çalıştırmada bit bit aynıdır (sıralı döngüden farklı sırayla toplandığı için son basamakları sıralı döngüden farklı olabilir).

Döngünün içinde tanımlanan değişkenler her yinelemeye özeldir; onlarla her şey yapılabilir. Yazılmayan dış veriler serbestçe okunabilir. Yalnızca aralık döngüsü paralel olabilir (`parallel for x in liste` yok). Paralel döngüler iç içe yazılabilir.

Bu kurallar katıdır: aslında güvenli olan bazı döngüleri de reddeder. Karşılığında, derlenen her paralel döngünün doğru sonuç vereceği garantidir. Paralel döngüde `print` çağrılabilir: her satır bütün olarak yazılır, ama satırların sırası belirsizdir ve her çalıştırmada değişebilir. Döngünün gerçekten paralel çalıştığını görmenin en kolay yolu da budur: `parallel for i in 0 .. 20 { print(i); }` sayıları karışık sırada yazar.

Küçük ve hafif döngülerde paralellik fayda sağlamaz, hatta yavaşlatabilir (işi dağıtmanın da bir maliyeti var); ağır hesaplarda kullan.

**Görevler (`marl`)**

```
func parca(int bas, int son) -> int64 { ... }

func fib(int n) -> int64 {
    if n < 20 { return fib_sirali(n); }
    task<int64> a = marl fib(n - 1);     // yeni görev
    int64 b = fib(n - 2);                // bu görevde devam
    return await(a) + b;                 // a'nın sonucunu bekle
}

func main() -> void {
    task<int64> t = marl fib(35);
    marl logla("basladi");               // başlat ve bırak

    list<task<int64>> isler = [];
    for k in 0 .. 8 { push(isler, marl parca(k * 1000, (k + 1) * 1000)); }
    int64 toplam = 0;
    for g in isler { toplam = toplam + await(g); }
    free(isler);

    print(await(t), toplam);
}
```

- `marl f(a, b)` f'yi yeni bir görevde başlatır ve hemen bir `task<T>` döner (T, f'nin dönüş tipi). Görevler işlemcinin çekirdeklerine dağılır. `await(t)` görev bitene kadar bekler ve sonucunu verir; aynı görev birden çok kez beklenebilir. Deyim olarak yazılan `marl f();` görevi başlatıp bırakır.
- **`main` bitince program biter;** hâlâ çalışan görevler beklenmez. Sonucu gereken görevi `await` ile bekle.
- **Argümanlar kopyalanır.** Görev başlamadan sayılar, stringler, matrisler, diziler ve listeler kopyalanır: görev ile onu başlatan aynı listeyi asla görmez. Kopyalar görev bitince kendiliğinden bırakılır (görev listeyi sonuç olarak döndürürse o liste artık sonucundur).
- **Görev global değişkene yazamaz;** sonucu yalnızca `await` ile verir. Görevin çağırdığı fonksiyonlar da yazamaz. Görevin içinden fonksiyon değeriyle (lambda, fonksiyon değişkeni) çağrılabilecek fonksiyonlar da bu kurala uymalı ve paralel döngü içermemelidir. Derleyici denetler.
- **`await` içeren bir fonksiyon değer olarak kullanılamaz** (yalnızca adıyla çağrılır). `parallel for` içinde `marl` ve `await` kullanılamaz.
- `task<T>`'nin sonucu olarak şimdilik sayı, `bool`, `char`, string, fonksiyon, `void` ya da bunların listesi olabilir; struct ve matris sonuçlar sonra. Görev, struct alanında tutulamaz; listede tutulabilir.
- Görevler MLIR'in `async` dialect'i ile üretilir ve iş parçacığı havuzunda çalışır (paralel döngülerle aynı havuz). Bir görevde başka bir görevi `await` ile beklemek ya da paralel döngü çalıştırmak iş parçacığını tutmaz: derleyici bu fonksiyonları coroutine olarak üretir, bekleme sırasında iş parçacığı başka işe geçer. Bu yüzden havuzdakinden çok daha fazla görev aynı anda bekleyebilir, program kilitlenmez.

**GPU'da çalışan fonksiyonlar (`@GPU`):**

Bir fonksiyonun nerede çalışacağını başına yazılan işaret belirler: `@CPU` ya da `@GPU`. İşaret yazılmazsa `@CPU` sayılır.

```
@GPU
func adim(matrix<float64> a, matrix<float64> b, int n) -> matrix<float64> {
    matrix<float64> x = a;
    for k in 0 .. n {          // bu döngü CPU'da döner, her turda GPU'ya iş verir
        x = x * 0.5 + b;       // GPU'da çalışır
    }
    return x;
}

func main() -> void {
    matrix<float64> a = ones(2000, 2000);
    matrix<float64> b = ones(2000, 2000);
    matrix<float64> c = adim(a, b, 100);   // a ve b GPU'ya, sonuç CPU'ya kopyalanır
    print(sum(c));
}
```

`@GPU` fonksiyonda:

- **Matrisler ekran kartının belleğinde yaşar.** Fonksiyon `@CPU` tarafından çağrıldığında matris parametreleri GPU'ya kopyalanır, dönen matris CPU'ya geri kopyalanır. Çağıran, sonuç hazır olana kadar bekler. Bir `@GPU` fonksiyon başka bir `@GPU` fonksiyonu çağırdığında kopyalama olmaz.
- **`parallel for` ve matris işlemleri GPU'da çalışır** (`a + b`, `matmul`, `transpose`, `zeros`, `sum` ...). `parallel for`un her yinelemesi ayrı bir GPU iş parçacığıdır.
- **Birikim GPU'da da çalışır** (`toplam = toplam + ...`, `merkez[j, 0] = merkez[j, 0] + ...`, `min`, `max`; bkz. paralel döngü). Hedef en çok 128 elemanlıysa her iş parçacığı birden çok yinelemeyi kendi kopyasında biriktirir, kopyalar blokta birleşir ve blokun sonucu hedefe tek atomik işlemle eklenir; daha büyük hedeflere iş parçacıkları doğrudan atomik olarak ekler. Böylece k-means gibi algoritmaların tamamı GPU'da çalışabilir.
- **İndirgemeler, yayınlama, dilim ve `reshape` de GPU'da çalışır** (`sum(x, 0)`, `argmin(d, 1)`, `x - mean(x, 0)`, `x[a:b, :]`).
- **`matmul` GPU'da kendi döşemeli çekirdeğiyle çalışır:** matrisler parça parça GPU'nun hızlı paylaşımlı belleğine alınır, her iş parçacığı sonucun 4x4'lük bir parçasını hesaplar. Aynı çarpımı `parallel for` ile elle yazmaktan çok daha hızlıdır (RTX 4060'ta 4096x4096 `float` çarpımı: `matmul` 35 ms, elle yazılmış düz döngü 270 ms). Sonucu az elemanlı çarpımlarda başka yollar kullanılır: sonuç en çok 4096 elemanlıysa (ör. `(8 x 1M) * (1M x 4)`) her eleman iç boyut boyunca parçalara bölünen bir toplamdır (döşeme işlemlerin çoğunu boşa harcardı: 39 ms → 2.3 ms); döşeme sayısı azsa iç boyut bloklar arasında bölünür. İkisinde de ara sonuçlar sabit sırayla toplanır.
- **Geri kalan sıralı kod CPU'da çalışır** ve yalnızca GPU'ya sırayla iş verir. Yukarıdaki `for k` döngüsü böyledir: veri 100 tur boyunca GPU'da kalır.

Kurallar (derleyici denetler):

- Yalnızca sayısal / `bool` / `char` değerler ve matrisler kullanılabilir. Dizi, liste, string, lambda, global değişken ve `print` kullanılamaz.
- Yalnızca `@GPU` fonksiyonlar çağrılabilir. `@GPU` fonksiyon bir değişkene konamaz; adıyla çağrılır.
- Matris elemanına (`m[i, j]`) yalnızca `parallel for` içinde erişilebilir. Döngünün dışındaki kod CPU'da çalışır, veri ise GPU'dadır.
- `parallel for` gövdesinde matris işlemi (`a + b`, `zeros`, `sum` ...), iç içe `parallel for` ve bunları yapan fonksiyonlara çağrı olamaz. Gövdeden çağrılan fonksiyonlar yalnızca sayılarla çalışmalıdır (`@GPU func kare(float64 v) -> float64` gibi).
- `main` `@GPU` olamaz.

Bilinmesi gerekenler:

- **Her GPU'da, GPU'su olmayan makinede de çalışır.** Derleyici her `@GPU` fonksiyonun çekirdeklerini iki biçimde programa gömer: NVIDIA kartlar için PTX (CUDA), diğerleri için SPIR-V (Vulkan: AMD, Intel; macOS'ta MoltenVK). Ayrıca fonksiyonun bir de CPU kopyasını üretir. Program `@GPU` fonksiyonu çağırırken sırayla NVIDIA sürücüsünü, sonra Vulkan'ı dener; uygun GPU yoksa CPU kopyasını kullanır. Sonuç her durumda aynıdır.
- **GPU'nun yapamadığı iş CPU'da çalışır.** Bazı GPU'lar çift duyarlıklı (`float64`) hesap yapamaz (Apple GPU'ları, bazı Intel kartlar). Böyle bir GPU'da `float64` kullanan `@GPU` fonksiyon CPU kopyasıyla çalışır, `float` (32 bit) kullanan fonksiyon GPU'da çalışır. Karar her fonksiyon için ayrı verilir. Aynı biçimde: `float64` toplama birikimi Pascal'dan (2016) eski NVIDIA kartlarında, 64 bitlik birikim (`int64`, `float64`) de 64 bitlik atomik işlem yapamayan Vulkan aygıtlarında CPU kopyasıyla çalışır.
- **Ondalıklı birikim Vulkan'da:** aygıt destekliyorsa toplama tek komutla yapılır (`VK_EXT_shader_atomic_float`; ör. NVIDIA'da `float` ve `float64`, Intel'de ve lavapipe'ta `float`). Desteklemiyorsa ve `min` / `max` için karşılaştır-değiştir döngüsü kullanılır: değer okunur, yenisi hesaplanır, adreste hâlâ okunan değer varsa yenisi yazılır, yoksa yeniden denenir. Derleyici bu tür çekirdeklerin iki sürümünü de programa gömer, program çalışırken aygıta uygun olanı seçer. `MARLIN_GPU_REPORT=1` hangisinin kullanıldığını da yazar.
- **Vulkan'da bellek:** ayrık kartta (NVIDIA, AMD) veri kartın kendi belleğindedir; CPU ile kart arasındaki kopyalar CPU'nun önbelleğinin kullanabildiği (`HOST_CACHED`) bir ara tampondan geçer. Tümleşik GPU'da (Intel, Apple) tamponlar iki tarafın da gördüğü bellektedir, önbellekli tipi varsa o seçilir. CPU'nun önbelleksiz bellekten okuması çok yavaştır: RTX 4060'ta 16 MB'lık sonucu kartın CPU'ya açılan belleğinden okumak 761 ms, önbellekli ara tampondan 7 ms sürer.
- **macOS:** Vulkan, Metal üzerinde çalışan MoltenVK ile sağlanır. Derleyici GPU kullanan programın yanına `libMoltenVK.dylib`'i (ve onun yanında aradığı kütüphaneleri) kopyalar; programı dağıtırken bu dosyalar birlikte taşınmalıdır. MoltenVK derleme makinesinde şuralarda aranır: `MARLIN_MOLTENVK` (dosya yolu), Vulkan SDK (`$VULKAN_SDK/lib`), conda ortamı (`moltenvk` paketi), Homebrew (`brew install molten-vk`). Bulunamazsa program sisteme kurulu Vulkan'ı, o da yoksa CPU'yu kullanır. Bazı sanal makinelerin Metal aygıtında (ör. GitHub'ın macOS 14 makineleri) MoltenVK başlatılamaz; program çökmez, CPU'da çalışır. GitHub'ın macOS 15 makinelerinde ("Apple Paravirtual device") başlatılır; CI'da GPU testleri orada Vulkan'da çalışır.
- **Program arka ucu sorabilir:** `std.gpu.backend()` int64 kullanan bir `@GPU` fonksiyonun şu an nerede çalışacağını (`"cuda"`, `"vulkan"`, `"cpu"`), `device()` aygıtın adını, `has_float64()` aynı aygıtın float64 de yapıp yapamadığını söyler. Küçük işi CPU'da, büyüğünü GPU'da yapmak isteyen program böyle karar verir (MadyaDB'nin toplu sorguları gibi). Tüketici kartlarında float64 yapılabilse de float32'den onlarca kat yavaştır (RTX 4060 Laptop'ta sin/cos ve karşılaştırma döngülerinde 17-30 kat): hız gereken çekirdekte float32 düşünülmeli.
- Ortam değişkenleri: `MARLIN_VULKAN_LIBRARY` kullanılacak Vulkan kütüphanesinin yolunu verir. `MARLIN_GPU=cpu` GPU olsa da CPU'yu kullandırır (karşılaştırmak ve hata ayıklamak için). `MARLIN_GPU=cuda` / `MARLIN_GPU=vulkan` yalnızca o arka ucu kullandırır. `MARLIN_GPU_REPORT=1` hangi arka ucun ve hangi aygıtın kullanıldığını yazar. Test için: `MARLIN_VULKAN_NO_ATOMIC_FLOAT=1` Vulkan aygıtını yerel ondalıklı atomik toplaması yokmuş gibi (karşılaştır-değiştir döngüsüyle), `MARLIN_VULKAN_NO_INT64_ATOMICS=1` 64 bitlik atomik işlemi yokmuş gibi çalıştırır. `MARLIN_DEBUG_SPIRV_DIR=<dizin>` derleyicinin ürettiği SPIR-V'leri `spirv-val` ile denetlemek için dosyalara yazar (`<çekirdek>.spv`; yanında parametre tablosu `<çekirdek>.tablo`).
- **NVIDIA çekirdeklerini derlemek için derleme makinesinde CUDA araç takımı gerekir** (libdevice; `CUDA_PATH` / `CUDA_HOME` / `CUDA_ROOT`). Yoksa yalnızca Vulkan çekirdekleri üretilir: program NVIDIA kartta da Vulkan'la çalışır (sürücü Vulkan'ı destekliyorsa). Programı çalıştıracak makinede araç takımı gerekmez; yalnızca ekran kartının sürücüsü gerekir.
- **Vulkan'da büyük tampon sınırı:** aygıtın tek tamponda izin verdiği boyuttan büyük matris (kartlarda genelde 1-4 GB, yazılımla çalışan lavapipe'ta 128 MB) program durdurulur. Vulkan arka ucunda veri, CPU'nun da görebildiği bellekte durur. Bu, tümleşik GPU'larda ve Apple'da en hızlı yoldur; ayrık kartlarda kopyalama CUDA'daki kadar hızlı değildir.
- **GPU'da çalışan `parallel for` içinde indeks sınırı denetlenmez.** CPU'da sınır dışı indeks programı mesajla durdurur; GPU'da durdurmaz, sonuç tanımsızdır. Emin olmak için programı önce `MARLIN_GPU=cpu` ile çalıştır: orada denetim vardır.
- **Kayan noktalı toplamlar son basamaklarda farklı çıkabilir.** `sum` GPU'da elemanları CPU'dakinden farklı sırayla toplar. Özellikle `float` (32 bit) ile milyonlarca eleman toplanınca fark belirginleşir. Paralel döngüdeki ondalıklı birikimin toplama sırası GPU'da her çalıştırmada değişir (blokların sonuçları geldikleri sırayla eklenir): son basamaklar çalıştırmadan çalıştırmaya farklı olabilir. Tamsayı birikimi, `min` ve `max` her zaman aynıdır. GPU'da `a * b + c` ayrıca tek komutla (FMA, ara yuvarlama yapmadan) hesaplanabilir; CUDA derleyicisinin de varsayılanı budur.
- **GPU her işte hızlı değildir.** Program GPU'yu ilk kullandığında yarım saniye kadar bir başlatma süresi vardır ve her kopyalamanın bir maliyeti olur. Küçük işlerde CPU daha hızlıdır; kazanç büyük matrislerde ve veri GPU'da kalırken yapılan çok sayıda işlemde gelir.
- Aynı program CPU'da (`MARLIN_GPU=cpu` ile ya da GPU'suz makinede) aynı sonucu verir (yukarıdaki toplama farkı dışında).
- `--emit=gpu-mlir` ile hangi kısımların GPU çekirdeği olduğunu görebilirsin.

**GPU ölçümleri (`bench/`):** `bash bench/olc.sh` ölçüm programlarını `-O2` ile derleyip CUDA'da ve CPU'da çalıştırır, her birinin en iyi süresini ve sağlama değerini yazar (`bash bench/olc.sh <derleyici> "cuda vulkan cpu"` ile arka uçlar seçilir). Programlar aynı çağrıyı az ve çok turla ölçüp farkı alır: kopyalama düşülmüş, tur başına GPU süresi. RTX 4060 Laptop (WSL) ölçümleri:

| Program | Ölçülen | CUDA | CPU (20 çekirdek) |
|---|---|---|---|
| `eleman` | 4096² `float`, `x * 0.5 + b`, tur başına | ~0.7 ms (bant genişliği sınırında) | ~16 ms |
| `toplam` | 4096² `float`, `sum`, toplam başına | ~0.4 ms | ~8 ms |
| `indeks` | 16 milyon `int64`, bölme/kalanlı `parallel for`, tur başına | ~0.6 ms | ~10 ms |
| `carpim` | 2048² `float` `matmul` × 5 (kopyalama dahil) | ~30 ms | ~350 ms |
| `kucuk` | 1024 elemanlı küçük `@GPU` çağrısı, çağrı başına | ~70 µs | ~0.1 µs |

Küçük `@GPU` çağrıların sabit bir maliyeti vardır (GPU'ya ve geri kopyalama, bekleme): küçük işlerde CPU çok daha hızlıdır. GPU çalışma zamanı bu maliyeti düşük tutmak için çekirdek modüllerini bir kez yükler, GPU belleğini havuzda tutar (CUDA'nın akış sıralı ayırıcısı) ve akışları yeniden kullanır.

**CPU ölçümleri (`bench/cpu/`):** `bash bench/cpu/olc.sh` her ölçüm programını ve aynı işi yapan C karşılığını (`*.c`, varsayılan `clang -O3`) derleyip çalıştırır; en iyi süreleri, oranı (Marlin / C; 1.00 = C ile aynı, küçük daha iyi) ve sağlama değerlerinin aynı olup olmadığını yazar. Derleyicide bir optimizasyon denerken önce ve sonra ölçmek için: `SONUC=once.txt bash bench/cpu/olc.sh`, değişiklikten sonra `KARSILASTIR=once.txt bash bench/cpu/olc.sh` (her program için hızlanmayı da yazar). Belirli programlar: `bash bench/cpu/olc.sh <derleyici> saxpy toplam`. Çalışma zamanı, derleyici Debug derlense de optimizasyonlu derlenir (aksi halde string ve map ölçümleri dağıtılan paketten çok yavaş çıkardı). Hedef işlemci iki tarafta aynı olmalıdır: `MARLIN_FLAGS="-O2 --cpu=native" CFLAGS="-O3 -march=native" bash bench/cpu/olc.sh`. (Varsayılan ölçümde C tarafı generic derlenir, Marlin ise AVX2'li işlemcide x86-64-v3 kopyalarını kullanır; yalnızca derleyicinin kod kalitesini karşılaştırmak için `MARLIN_FLAGS="-O2 --cpu=generic"`.) `--fast-math` ile ölçerken C tarafına karşılığı verilir: `MARLIN_FLAGS="-O2 --fast-math" CFLAGS="-O3 -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -ffp-contract=fast" bash bench/cpu/olc.sh`.

**Komut sayısıyla karşılaştırma:** `bash bench/cpu/profil.sh <derleyici> map elek` programın Marlin ve C sürümünü callgrind (valgrind) altında çalıştırır ve toplam komut sayısını, en çok komut harcayan fonksiyonlarla birlikte yan yana yazar. Süre bu makinede gürültülüdür; komut sayısı değildir. İki sürüm aynı sayıda komut çalıştırdığı hâlde süreleri farklıysa fark derleyicinin ürettiği koddan değil, işlemcinin davranışından gelir. Örnek: `fib`'te iki taraf aynı komutları çalıştırır (302 milyon); C'nin daha hızlı görünmesi, `fib` fonksiyonunun bellekte şanslı bir adrese düşmesindendir (aynı C kodu, fonksiyon başka bir adrese hizalanınca Marlin'in süresini verir).

| Program | Ölçtüğü |
|---|---|
| `fib` | Özyineleme, çağrı maliyeti |
| `toplam` | Listede okuma döngüsü ve indirgeme (önbelleğe sığan veri) |
| `saxpy` | Listeye yazan döngü: aliasing bilgisinin etkisi |
| `elek` | Tamsayı listesi, iç içe döngüler, sınır denetimi |
| `mandel` | Saf skaler `float64` hesap |
| `matris_dongu` | Elle yazılmış matris çarpımı: iki boyutlu indeksleme |
| `eleman` | CPU'da eleman eleman matris ifadesi, sonuç aynı değişkene (`x = x * 0.5 + b`; C tarafı: sıralı, yerinde) |
| `matris_ifade` | Eleman eleman ifadeler, sonuç başka bir değişkene (C tarafı: OpenMP) |
| `matris_toplam` | `sum(a * b + k)`: matris indirgemesi (C tarafı: OpenMP `parallel for simd reduction`) |
| `kucuk_matris` | 32x32 matrislerde ifade ve `sum`: işlem başına sabit maliyet (C tarafı: sıralı) |
| `matmul` | Yerleşik `matmul` (C tarafı: OpenMP ile basit çarpım) |
| `paralel` | `parallel for` (C tarafı: OpenMP) |
| `sirala` | Hızlı sıralama: liste parametresi, takas |
| `parcacik` | Struct listesinde alan okuma / yazma |
| `string` | `str`, birleştirme, karşılaştırma: ayırma ve referans sayma |
| `string_biriktir` | Döngüde string biriktirme (`s = s + parca`; C tarafı: büyüyen tampon) |
| `paralel_string` | `parallel for` içinde paylaşılan stringleri okuma: başvuru sayacının çok çekirdekteki maliyeti |
| `string_cagri` | String parametreli fonksiyon çağrısı ve string listesine yazma: sıralı koddaki sayaç işlemleri |
| `map` | `map<int64, int64>` ekleme / okuma (C tarafı: basit açık adresli tablo) |

**Yerleşik fonksiyonlar:**

| | |
|---|---|
| Çıktı | `print(a, b, ...)` — değerleri boşlukla ayırıp yazar, satır sonu ekler |
| Zaman | `time()` — saniye cinsinden zaman (`float64`). Tek başına anlamı yoktur; iki çağrının farkı aradaki süreyi verir. |
| Matematik | `sqrt sin cos tan atan atan2 tanh exp log log2 log10 pow` |
| Yuvarlama | `floor ceil round trunc` (sonuç kayan noktadır: `floor(2.7)` → `2.0`) |
| Diğer | `abs min max` (tamsayıda tamsayı, kayan noktada kayan nokta döner) |
| Listeler | `push(l, x)` `pop(l)` `free(l)` |
| Stringler | `str(x)` — değeri metne çevirir; `to_int(s)` (`int64`), `to_float(s)` (`float64`) |
| Uzunluk | `len(x)` — liste, dizi ya da string; sonuç `int64` |
| Matris oluşturma | `zeros(d1, ..., dn)` `ones(d1, ..., dn)` `fill(d1, ..., dn, deger)` — her boyut için bir uzunluk |
| Matris işlemleri | `sum(a)` `shape(a, i)` — her boyut sayısında |
| İndirgemeler | `sum min max mean` (`f(a)` bütün elemanlar, `f(a, k)` k. boyut boyunca), `argmin argmax` |
| Şekil ve dönüşüm | `a[i:j, :]` (dilim), `reshape(a, d1, ..., dn)`, `to_matrix(liste)`, `to_list(v)` |
| Yalnızca iki boyutta | `matmul(a, b)` `transpose(a)` `rows(a)` `cols(a)` |

**Süre ölçmek:**

```
float64 once = time();
matrix<float64> c = matmul(a, b);
print("sure:", time() - once, "saniye");
```

`matmul` CPU'da işlemcinin çekirdeklerine dağıtılır (`parallel for` ile aynı yoldan). Eleman eleman işlemler ve `fill` 2^20 elemandan (1024x1024) büyük matrislerde, `sum` 4096 elemandan büyük matrislerde çekirdeklere dağıtılır; daha küçükleri tek çekirdekte çalışır. `transpose` tek çekirdekte çalışır. `@GPU` fonksiyonda `time()` yalnızca `parallel for` dışında kullanılabilir. Bir programda GPU ilk kullanıldığında yarım saniye kadar başlatma süresi olur; GPU'daki bir işi ölçerken ilk çağrıyı değil sonrakileri ölç.

**Bilinmesi gereken kurallar:**

- Her programda parametresiz bir `main` olmalı; `void` ya da `int` döndürmeli.
- Sayısal tipler birbirine kendiliğinden dönüşür (`int h = 7.5;` → 7).
- Koşullar `bool` olmalı; `if x { }` yerine `if x != 0 { }` yazılır.
- Ondalıklı sayı karşılaştırmaları IEEE 754'e uyar: NaN hiçbir şeye (kendisine de) eşit değildir; `x != x` yalnızca x NaN ise true'dur, NaN ile `==`, `<`, `<=`, `>`, `>=` false verir.
- `for` döngüsünün değişkeni döngü içinde değiştirilemez; `step` pozitif olmalı.
- Lambdalar dışarıdaki yerel değişkenleri kullanamaz; gerekeni parametre olarak ver.

**Henüz olmayanlar:** farklı boyut sayıları arasında işlem (matrise vektör eklemek gibi), dilimleme (`m[0]` ile satır almak), eksen boyunca toplam, matris karşılaştırma, global matris, iç içe listeler, global liste, başlangıç değeri verilen global string, dizi döndüren fonksiyonlar, dizi ve listelerin doğrudan `print` ile yazdırılması, azalan `for` aralıkları, ikili dosyalar.

---

## 9. Sık karşılaşılan sorunlar

| Belirti | Sebep ve çözüm |
|---|---|
| `marlin: No such file or directory` | Derleyici henüz derlenmemiş ya da yanlış dizindesin. Proje dizinine geç ve 2. bölümdeki derleme komutunu çalıştır. |
| `bash: ./deneme: cannot execute` ya da Windows'ta açılmıyor | Dosya bir Linux programı. WSL terminalinde `./deneme` ile çalıştır. |
| `run.sh: $'\r': command not found` | Dosya Windows satır sonlarıyla kaydedilmiş. Düzelt: `sed -i 's/\r$//' tests/run.sh` |
| `Calisma zamani kutuphanesi (libmarlinrt.a) bulunamadi` | Derleyiciyi `cmake-build-debug` dışına kopyaladıysan kütüphaneyi bulamaz. Yolunu ver: `export MARLIN_RUNTIME=/mnt/c/Users/Eminf/OneDrive/Desktop/MLIRWorkspace/cmake-build-debug/libmarlinrt.a` |
| Program çalışırken `... failed with 'CUDA_ERROR_...'` yazıyor | GPU'da hata oldu. GPU belleği yetmiyor olabilir; ya da `parallel for` içinde sınır dışı indeks vardır. `MARLIN_GPU=cpu` ile çalıştırıp dene. |
| `@GPU` program GPU'yu kullanmıyor (CPU kadar yavaş) | `MARLIN_GPU_REPORT=1` ile çalıştır: hangi arka ucun seçildiğini yazar. `cpu` yazıyorsa makinede NVIDIA sürücüsü (`nvidia-smi`) ve Vulkan sürücüsü bulunamamıştır, ya da GPU fonksiyonun istediğini (ör. `float64`) yapamıyordur. NVIDIA kartta `vulkan` yazıyorsa derleme makinesinde CUDA araç takımı yoktu (`--gpu=on` ile derle: sebebi yazar). |
| `Vulkan: ... baytlik GPU tamponu aygitin sinirini asiyor` | Matris, Vulkan aygıtının tek tamponda izin verdiği boyuttan büyük. Daha küçük parçalarla çalış ya da `MARLIN_GPU=cpu` kullan. |
| `... hata: sozdizimi hatasi: ...` | Yazım hatası. Mesajın başında dosya, satır ve sütun yazar (`deneme.marl:3:6`); açıklaması ANTLR'dan geldiği için İngilizcedir. |
| `'std.x' adinda bir standart modul yok` | Modül adı yanlış ya da derleyici `std/` dizinini bulamıyor. Derleyiciyi başka yere kopyaladıysan yolunu ver: `export MARLIN_STD=/mnt/c/Users/Eminf/OneDrive/Desktop/MLIRWorkspace/std` |
| `modul bulunamadi: 'a.b'` | `a/b.marl` dosyası import eden dosyanın dizininde yok. Yolu denetle ya da dizini `-I` ile ver. |
| Gramerde (`marlin.g4`) yaptığın değişiklik etkisiz | Derleyiciyi yeniden derle; ayrıştırıcı dosyaları gramerden otomatik üretilir. |
| `git` komutu PowerShell'de bulunamıyor | git yalnızca WSL içinde kurulu. WSL terminalinde kullan. |

---

## 10. Proje yapısı

```
marlin.g4            Dilin grameri (ANTLR)
main.cpp            Derleyicinin giriş noktası: aşamaları sırayla çağırır

AST/                Ağaç yapısı ve semantik analiz
  ASTBuilder.h        Ayrıştırma ağacından AST kurar
  ModuleLoader.*      import edilen dosyaları bulur, ayrıştırır, tek programda birleştirir
  Sema.*              Tip denetimi, isim çözümleme, akış analizi
  SemaParallel.cpp    Paralel döngülerin güvenlik denetimi
  SemaGpu.cpp         @GPU fonksiyonların kuralları
  SemaStruct.cpp      Struct tipleri, kurucu çağrıları, alan erişimi
  SemaTask.cpp        Görevler (marl, await): kurallar ve coroutine renklendirmesi
  SemaBorrow.cpp      Fonksiyona verilen liste literalinin ödünç alınıp alınmadığı
  SemType.h           Çözülmüş tipler
  Builtins.h          Yerleşik fonksiyonların listesi

MLIRBackend/        AST → MLIR
  MLIRGenerator*      Ana üretici (program, ifadeler, deyimler)
  MLIRControlFlowManager.*   if ve döngüler (scf ve cf)
  MLIRArithManager.*         Aritmetik ve tip dönüşümleri
  MLIRBuiltinManager.*       print ve matematik
  MLIRListManager.*          list<T>: oluşturma, erişim, push / pop
  MLIRMatrixManager.*        matrix<T>: tensor üzerinde işlemler
  MLIRGeneratorMatrix.cpp    matris ifadeleri, füzyon, bellek sahipliği
  MLIRGeneratorStruct.cpp    struct değerleri (alanlarına ayrılarak üretilir)
  MLIRGeneratorList.cpp      liste elemanları ve struct listeleri (alan başına bir liste)
  MLIRGeneratorString.cpp    stringlerin ve görevlerin belleği (başvuru sayımı)
  MLIRGeneratorTask.cpp      görevler: marl → async.execute, await, coroutine fonksiyonlar
  MLIRGeneratorScan.cpp      scan: sorgu satırlarını struct'lara doldurma
  MLIRRuntime.h              runtime kütüphanesine çağrılar

LLVMBackend/        MLIR → çalıştırılabilir dosya
  LLVMLowering.*      MLIR'i LLVM IR'a indirir
  GpuOffload.*        @GPU fonksiyonlardaki paralel işleri GPU çekirdeğine çevirir
  GpuSpirv.*          çekirdeklerin Vulkan (SPIR-V) sürümü; PTX ile birlikte programa gömülen paket
  ParallelMatmul.*    CPU'da matris çarpımını çekirdeklere dağıtır
  ParallelAccumulate.* CPU'da paralel döngü birikimlerini parçalara özel kopyalarla yapar
  BoundsCheckElim.*   döngü sınırından belli olan matris indeks denetimlerini kaldırır
  DynamicParallelFor.* paralel döngüleri bloklara böler, blokları iş parçacıklarına dinamik dağıtır
  NativeCodegen.*     Optimizasyon, nesne dosyası, bağlama

Lsp/                Dil sunucusu (marlin --lsp; editör eklentisi kullanır)
  MarlinLsp.cpp       LSP mesajları (MLIR'in LSP altyapısı üzerinde)
  MarlinCheck.cpp     belgeyi derleyicinin ön ucuyla (ModuleLoader + Sema) denetler

editors/vscode/     VS Code eklentisi: gramer (syntaxes/), snippet'ler, dil sunucusu istemcisi (src/)

runtime/            Derlenen programlara eklenen C kütüphanesi (libmarlinrt.a)
  marlin_rt.c          print, stringler, hata mesajları
  std_*.c             standart kütüphane modüllerinin C ile yazılmış kısmı
  http_parser.*       HTTP/1.1 istek ayrıştırıcısı (soket kullanmaz; std_http.c kullanır)
  marlin_task.c       görev handle'ı (task<T>): async çalışma zamanının değerini sarar
  marlin_async.c      MLIR async dialect'inin çalışma zamanı: iş parçacığı havuzu, token / value / group
  marlin_gpu.c        @GPU çalışma zamanı: arka ucu seçer (CUDA / Vulkan / CPU), CUDA arka ucu
  marlin_gpu_vulkan.c Vulkan arka ucu (bellek, çekirdek hatları, başlatma)
  gpu_package.h       derleyicinin gömdüğü çekirdek paketinin biçimi
  std_postgres.c      PostgreSQL sürücüsü (libpq), bağlantı havuzu
  std_sqlite.c        SQLite sürücüsü
std/                Standart kütüphane modülleri (import std.file → std/file.marl)
tests/              Test programları ve run.sh
bench/              GPU ölçüm programları ve olc.sh (bkz. "GPU ölçümleri")
bench/cpu/          CPU ölçüm programları, C karşılıkları ve olc.sh (bkz. "CPU ölçümleri")
```

**Gereksinimler** (WSL içinde kurulu olanlar): LLVM/MLIR 19.1.7 (`/home/emin/llvm-project/build-gpu`; X86 ve NVPTX hedefleriyle derlenmiş), ANTLR 4.10 (`/home/emin/antlr-4.10-complete.jar` ve `libantlr4-runtime-dev`), Java, CMake, bir C/C++ derleyicisi. `@GPU` için: NVIDIA çekirdekleri CUDA araç takımıyla (`/usr/local/cuda-12.9`) derlenir; Vulkan arka ucu için Vulkan başlıkları gerekir (`libvulkan-dev`; yoksa CMake `~/marlin-deps` altında da arar). Vulkan yolunu ekran kartı olmadan denemek için `mesa-vulkan-drivers` (lavapipe). `std.postgres` ve `std.http.client` için yalnızca başlıklar: `libpq-dev`, `libcurl4-openssl-dev` (isteğe bağlı; yoksa CMake bunları `~/marlin-deps` altında da arar, bkz. `tests/pg_test_sunucu.sh`). SQLite'ın kaynağı CMake yapılandırılırken indirilir. Bu yollar `CMakeLists.txt` içinde sabit yazılıdır; başka bir makinede derlemek için orada değiştirmek gerekir.



mkaymaz : 

Dört adım. Hepsini WSL terminalinde yapacaksın.

1. WSL terminalini aç ve proje dizinine geç

Başlat menüsünden "Ubuntu"yu aç (ya da PowerShell'de wsl yaz), sonra:

cd /mnt/c/Users/Eminf/OneDrive/Desktop/MLIRWorkspace

2. Bir .marl dosyası oluştur

Proje dizininde deneme.marl adında bir dosya oluştur (CLion'da ya da Not Defteri'nde, fark etmez) ve içine şunu yaz:

func main() -> void {
    int toplam = 0;
    for i in 0 .. 5 {
        toplam = toplam + i;
    }
    print("toplam =", toplam);
}

3. Derle (ELF dosyasına çevir)

cmake-build-debug/marlin deneme.marl -o deneme

Hata yoksa ekrana hiçbir şey yazmaz ve dizinde deneme adında bir dosya oluşur. Bu senin çalıştırılabilir ELF dosyan.

4. Çalıştır

./deneme

Ekranda şunu görürsün:

toplam = 10

Programı değiştirdiğinde 3. ve 4. adımı tekrarlarsın. İkisini tek satırda yapmak istersen:

cmake-build-debug/marlin deneme.marl -o deneme && ./deneme

3. adımda No such file or directory hatası alırsan derleyicinin kendisi henüz derlenmemiş demektir; önce CLion'da Build'e bas ya da şunu çalıştır: