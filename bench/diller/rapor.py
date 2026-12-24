#!/usr/bin/env python3
"""sonuclar.tsv (olc.sh çıktısı) -> rapor.html

Kullanım: python3 bench/diller/rapor.py [sonuclar.tsv] [rapor.html]
Aynı dizinde yorum.html varsa raporun "Değerlendirme" bölümüne olduğu gibi eklenir.
Aynı dizinde sonuclar.onceki.tsv varsa (önceki bir ölçüm) Marlin'in o ölçüme göre değişimi gösterilir.
Ölçülen programların kaynakları rapora gömülür: iş yükü adına tıklanınca açılır.
"""
import html
import json
import math
import os
import re
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
GIRDI = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DIR, "sonuclar.tsv")
CIKTI = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DIR, "rapor.html")
ONCEKI = os.path.join(DIR, "sonuclar.onceki.tsv")

# Dil -> (görünen ad, renk yuvası). Renk dili izler, sırayı değil.
DILLER = {
    "marlin": ("Marlin", 1),
    "c": ("C", 2),
    "cpp": ("C++", 3),
    "mojo": ("Mojo", 4),
    "mojo_ayarli": ("Mojo (ayarlı)", 7),
    "cuda": ("CUDA C", 5),
    "cublas": ("cuBLAS", 6),
}

# Dil -> kaynak dosyasının uzantısı (iş yükü adına eklenir)
UZANTI = {"marlin": ".marl", "c": ".c", "cpp": ".cpp", "mojo": ".mojo", "mojo_ayarli": ".ayarli.mojo",
          "cuda": ".cu", "cublas": ".cublas.cu"}

GRUPLAR = [
    ("tek", "Tek çekirdek", "c",
     "Aynı algoritma, tek iş parçacığı. Çizgi C'nin süresi (1×); solda kalan C'den hızlı, sağda kalan yavaş.",
     ["fib", "mandel", "nbody", "parcacik", "matmul_dongu", "kmeans", "elek", "sirala", "map", "string"]),
    ("paralel", "Çok çekirdek", "c",
     "Marlin: parallel for ve matris işlemleri. C: OpenMP. C++: standart kütüphane (std::thread). "
     "Mojo: max.algorithm.parallelize (Mojo 1.0'da std'den max paketine taşındı).",
     ["mandel_par", "kmeans_par", "matmul", "eleman_par"]),
    ("gpu", "GPU", "cuda",
     "Marlin: @GPU fonksiyonlar (aynı dil, CUDA arka ucu). CUDA C: elle yazılmış çekirdekler. "
     "Mojo: max.gpu ile CUDA C'dekiyle aynı çekirdekler, elle yazılmış. "
     "cuBLAS: NVIDIA'nın ayarlanmış kütüphanesi (yalnızca matris çarpımı, referans). Kopyalama süreleri dahil.",
     ["kmeans_gpu", "matmul_gpu"]),
]

ACIKLAMA = {
    "fib": "Özyinelemeli fib(40): fonksiyon çağrısı maliyeti",
    "mandel": "Mandelbrot 1000×1000, 200 tur: skaler float64",
    "nbody": "N cisim, 3000 cisim × 10 adım: sqrt, bölme, struct listesi",
    "parcacik": "1M parçacık × 100 adım: struct listesinde alan okuma / yazma",
    "matmul_dongu": "Elle yazılmış matris çarpımı 1024³ float64 (i-k-j)",
    "kmeans": "k-means 1M × 4, 8 küme, 20 tur, düz döngüler",
    "elek": "Eratosthenes eleği 20M × 3: büyüyen tamsayı listesi",
    "sirala": "Hızlı sıralama, 2M int64",
    "map": "Sözlük: 10M sayma işlemi, 100K anahtar",
    "string": "3M string: sayıdan metne, birleştirme, karşılaştırma",
    "mandel_par": "Mandelbrot 2000×2000, 200 tur, paralel, sayaç birikimi",
    "kmeans_par": "k-means 2M × 4, 8 küme, 20 tur, paralel atama + birikim",
    "matmul": "Matris çarpımı 1024³ float64 (Marlin: yerleşik matmul)",
    "eleman_par": "Vektör ifadesi y = 1.5x + 0.5y + 0.25, 16M float64 × 20",
    "kmeans_gpu": "k-means 2M × 4, 8 küme, 20 tur, GPU",
    "matmul_gpu": "Matris çarpımı 2048³ float32, GPU",
}

# Ayarlı Mojo sürümlerinde neyin değiştiği (HTML)
AYARLAMA = {
    "matmul_dongu": "İç döngü <code>vectorize</code> ile açıkça SIMD.",
    "kmeans": "Boyutlar derleme anında sabit (<code>comptime</code>); merkezler devrik, 8 uzaklık tek SIMD "
              "vektöründe, en yakın merkez dalsız seçiliyor.",
    "kmeans_par": "kmeans'teki ayarlamanın aynısı, paralel sürümde.",
    "matmul": "MAX çekirdek kütüphanesinin <code>matmul</code>'u (linalg): Marlin'in yerleşik "
              "<code>matmul</code>'unun karşılığı.",
    "matmul_gpu": "MAX çekirdek kütüphanesinin GPU <code>matmul</code>'u. Bu GPU'da yalnızca TF32 tensör "
                  "çekirdekli yolu var (ara hassasiyet daha düşük); bu girdilerde sonuç aynı.",
}

# Önceki ölçümden bu yana Marlin'de ne değişti (HTML; "önceki ölçüme göre" bölümü)
GELISIM_NOTU = {
    "mandel_par": "Paralel döngünün blokları iş parçacıklarına dinamik dağıtılıyor (ortak sayaçtan).",
    "kmeans_par": "Döngü sınırından belli matris indeks denetimleri kalktı; bloklar dinamik dağıtılıyor; "
                  "birikim kopyaları ayrı önbellek satırlarında.",
}

# GPU'ya özgü API adları (kod miktarı bölümü için)
GPU_KAVRAM = {
    "marlin": ["@GPU"],
    "cuda": ["__global__", "__shared__", "__syncthreads", "atomicAdd", "threadIdx", "blockIdx", "blockDim",
             "gridDim", "dim3", "<<<", "cudaMalloc", "cudaMemcpy", "cudaMemset", "cudaFree"],
    "cublas": ["cublasHandle_t", "cublasCreate", "cublasSgemm", "cublasDestroy", "cudaMalloc", "cudaMemcpy",
               "cudaFree"],
    "mojo": ["DeviceContext", "enqueue_create_buffer", "enqueue_copy", "enqueue_memset", "enqueue_function",
             "synchronize", "thread_idx", "block_idx", "block_dim", "grid_dim", "barrier", "stack_allocation",
             "AddressSpace", "Atomic", "Ordering"],
}
GPU_KAVRAM["mojo_ayarli"] = GPU_KAVRAM["mojo"] + ["TileTensor", "row_major"]


def oku(yol):
    meta, satirlar, baslik = {}, [], None
    with open(yol, encoding="utf-8") as f:
        for ham in f:
            ham = ham.rstrip("\n")
            if not ham:
                continue
            if ham.startswith("#"):
                k, _, v = ham[1:].partition("\t")
                meta[k] = v
                continue
            alanlar = ham.split("\t")
            if baslik is None:
                baslik = alanlar
                continue
            satirlar.append(dict(zip(baslik, alanlar)))
    return meta, satirlar


def sayi(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def sagla_ayni(a, b, tol=1e-6):
    x, y = a.split(), b.split()
    if len(x) != len(y):
        return False
    for p, q in zip(x, y):
        if p == q:
            continue
        fp, fq = sayi(p), sayi(q)
        if fp is None or fq is None:
            return False
        if abs(fp - fq) > tol * max(abs(fp), abs(fq), 1e-300):
            return False
    return True


def ms_yaz(v):
    if v is None:
        return "–"
    if v >= 100:
        return f"{v:,.0f}".replace(",", ".")
    if v >= 10:
        return f"{v:.1f}".replace(".", ",")
    return f"{v:.2f}".replace(".", ",")


def oran_yaz(r):
    if r is None:
        return "–"
    if r >= 10:
        return f"{r:.0f}×"
    return f"{r:.2f}×".replace(".", ",")


def geo(oranlar):
    oranlar = [r for r in oranlar if r and r > 0]
    if not oranlar:
        return None
    return math.exp(sum(math.log(r) for r in oranlar) / len(oranlar))


def yorum_satiri_mi(satir, dil):
    s = satir.strip()
    return s.startswith("#") if dil in ("mojo", "mojo_ayarli") else s.startswith("//")


def kod_satiri(metin, dil):
    """Boş ve yalnızca yorum olan satırlar dışındaki satırlar."""
    return sum(1 for l in metin.splitlines() if l.strip() and not yorum_satiri_mi(l, dil))


def gpu_kavramlari(metin, dil):
    """Koddaki (yorum satırları hariç) GPU'ya özgü API adları: {ad: kaç kez}."""
    kod = "\n".join(l for l in metin.splitlines() if not yorum_satiri_mi(l, dil))
    sonuc = {}
    for k in GPU_KAVRAM.get(dil, []):
        if k[0].isalnum() or k[0] == "_":
            n = len(re.findall(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", kod))
        else:
            n = kod.count(k)
        if n:
            sonuc[k] = n
    return sonuc


meta, satirlar = oku(GIRDI)
veri = {}  # ad -> dil -> satır
for s in satirlar:
    veri.setdefault(s["ad"], {})[s["dil"]] = s

TUM_ADLAR = [ad for _, _, _, _, adlar in GRUPLAR for ad in adlar]
KOD, SATIR = {}, {}  # ad -> dil -> kaynak metni / kod satırı sayısı
for ad in TUM_ADLAR:
    for d in DILLER:
        yol = os.path.join(DIR, ad + UZANTI[d])
        if os.path.exists(yol):
            with open(yol, encoding="utf-8") as f:
                KOD.setdefault(ad, {})[d] = f.read()
            SATIR.setdefault(ad, {})[d] = kod_satiri(KOD[ad][d], d)

e = html.escape


def kod_dugmesi(ad):
    return (f'<button type="button" class="kodac" data-ad="{e(ad)}" '
            f'aria-label="{e(ad)}: bütün dillerdeki kodu göster">{e(ad)}</button>')


def grafik(grup_id, adlar, taban):
    """Yatay, log ölçekli oran çubukları: her iş yükü bir satır, her dil bir çubuk."""
    satir_listesi = [(ad, veri.get(ad, {})) for ad in adlar if ad in veri]
    # Taban dilin çubuğu her zaman 1× olurdu: onu 1× çizgisi gösterir.
    diller = [d for d in DILLER if d != taban and any(d in v for _, v in satir_listesi)]
    oranlar = []
    for ad, v in satir_listesi:
        t = sayi(v.get(taban, {}).get("en_iyi_ms"))
        for d in diller:
            m = sayi(v.get(d, {}).get("en_iyi_ms"))
            if t and m:
                oranlar.append(m / t)
    if not oranlar:
        return ""
    lo = min(0.5, min(oranlar))
    hi = max(2.0, max(oranlar))
    lo_e = math.floor(math.log2(lo))
    hi_e = math.ceil(math.log2(hi))
    sol, sag, ust = 168, 64, 26
    W = 760
    cubuk, aralik, grup_bosluk = 9, 2, 14
    # Bir iş yükünde ölçülen dil sayısı satıra göre değişir: satır yüksekliği o satırdaki dillere göre.
    def satir_dilleri(v):
        return [d for d in diller if d in v or d == "mojo"]
    H = ust + sum(len(satir_dilleri(v)) * (cubuk + aralik) - aralik + grup_bosluk for _, v in satir_listesi) + 26
    pw = W - sol - sag

    def x(r):
        return sol + (math.log2(r) - lo_e) / (hi_e - lo_e) * pw

    p = [f'<svg class="grafik" viewBox="0 0 {W} {H}" role="img" aria-label="{e(grup_id)} oran grafiği">']
    # ızgara ve eksen etiketleri
    for k in range(lo_e, hi_e + 1):
        r = 2.0 ** k
        xx = x(r)
        etiket = (f"{r:g}×" if r >= 1 else f"1/{int(round(1 / r))}×")
        cls = "taban" if k == 0 else "izgara"
        p.append(f'<line class="{cls}" x1="{xx:.1f}" x2="{xx:.1f}" y1="{ust - 6}" y2="{H - 22}"/>')
        p.append(f'<text class="eksen" x="{xx:.1f}" y="{H - 6}" text-anchor="middle">{etiket}</text>')
    p.append(f'<text class="eksen" x="{x(1.0) - 6:.1f}" y="{ust - 12}" text-anchor="end">← daha hızlı</text>')
    p.append(f'<text class="eksen" x="{x(1.0) + 6:.1f}" y="{ust - 12}">daha yavaş →</text>')
    y = ust
    for ad, v in satir_listesi:
        t = sayi(v.get(taban, {}).get("en_iyi_ms"))
        sd = satir_dilleri(v)
        p.append(f'<text class="satir kodac" data-ad="{e(ad)}" role="button" tabindex="0" x="{sol - 10}" '
                 f'y="{y + (len(sd) * (cubuk + aralik)) / 2 + 3:.1f}" text-anchor="end">{e(ad)}</text>')
        for i, d in enumerate(sd):
            yy = y + i * (cubuk + aralik)
            m = sayi(v.get(d, {}).get("en_iyi_ms"))
            if not (t and m):
                p.append(f'<text class="yok" x="{x(1.0) + 4:.1f}" y="{yy + cubuk - 1}">{e(DILLER[d][0])}: {e(v.get(d, {}).get("durum", "yok"))}</text>')
                continue
            r = m / t
            x0, x1 = sorted((x(1.0), x(r)))
            w = max(x1 - x0, 2.0)
            if r < 1:
                x0 = x1 - w
            ipucu = f"{ad} · {DILLER[d][0]}: {ms_yaz(m)} ms, {oran_yaz(r)} ({DILLER[taban][0]} = 1×)"
            p.append(f'<g class="cubuk"><title>{e(ipucu)}</title>'
                     f'<rect class="isabet" x="{sol}" y="{yy - 1}" width="{pw}" height="{cubuk + 2}"/>'
                     f'<rect class="s{DILLER[d][1]}" x="{x0:.1f}" y="{yy}" width="{w:.1f}" height="{cubuk}" rx="2"/></g>')
            if d == "marlin":
                lx = x(r) + (6 if r >= 1 else -6)
                anchor = "start" if r >= 1 else "end"
                p.append(f'<text class="deger" x="{lx:.1f}" y="{yy + cubuk - 1}" text-anchor="{anchor}">{oran_yaz(r)}</text>')
        y += len(sd) * (cubuk + aralik) - aralik + grup_bosluk
    p.append("</svg>")
    lejant = "".join(f'<span class="lej"><i class="s{DILLER[d][1]}"></i>{e(DILLER[d][0])}</span>' for d in diller)
    lejant += f'<span class="lej"><i class="cizgi"></i>{e(DILLER[taban][0])} = 1× (dikey çizgi)</span>'
    return f'<div class="lejant">{lejant}</div><div class="scroll">' + "".join(p) + "</div>"


def tablo(adlar, taban):
    diller = [d for d in DILLER if any(d in veri.get(ad, {}) for ad in adlar)]
    bas = "".join(f"<th>{e(DILLER[d][0])}</th>" for d in diller)
    out = [f'<table><thead><tr><th class="sol">İş yükü</th>{bas}<th>Marlin / {e(DILLER[taban][0])}</th><th>Sağlama</th></tr></thead><tbody>']
    for ad in adlar:
        v = veri.get(ad)
        if not v:
            continue
        hucre = []
        enIyi = min((sayi(v[d]["en_iyi_ms"]) for d in diller if d in v and sayi(v[d]["en_iyi_ms"])), default=None)
        for d in diller:
            if d not in v:
                hucre.append('<td class="bos">–</td>')
                continue
            m = sayi(v[d]["en_iyi_ms"])
            if m is None:
                hucre.append(f'<td class="bos">{e(v[d]["durum"])}</td>')
                continue
            ort = sayi(v[d]["ortanca_ms"])
            cls = ' class="enhizli"' if enIyi and m == enIyi else ""
            n = SATIR.get(ad, {}).get(d)
            alt = f'<br><small>{n} satır</small>' if n else ""
            hucre.append(f'<td{cls} title="ortanca {ms_yaz(ort)} ms">{ms_yaz(m)}{alt}</td>')
        t = sayi(v.get(taban, {}).get("en_iyi_ms"))
        mm = sayi(v.get("marlin", {}).get("en_iyi_ms"))
        oran = oran_yaz(mm / t) if t and mm else "–"
        referans = v.get(taban, {}).get("sagla") or v.get("marlin", {}).get("sagla", "")
        farkli = [DILLER[d][0] for d in diller if d in v and v[d].get("sagla", "-") not in ("-", "")
                  and not sagla_ayni(v[d]["sagla"], referans)]
        sagla = ('<span class="iyi">✓ aynı</span>' if not farkli
                 else f'<span class="kotu">✗ farklı: {e(", ".join(farkli))}</span>')
        out.append(f'<tr><td class="sol">{kod_dugmesi(ad)}<br><small>{e(ACIKLAMA.get(ad, ""))}</small></td>'
                   f'{"".join(hucre)}<td><b>{oran}</b></td><td>{sagla}</td></tr>')
    out.append("</tbody></table>")
    return '<div class="scroll">' + "".join(out) + "</div>"


def ozet():
    kutular = []
    for gid, baslik, taban, _, adlar in GRUPLAR:
        rs = []
        for ad in adlar:
            v = veri.get(ad, {})
            t, m = sayi(v.get(taban, {}).get("en_iyi_ms")), sayi(v.get("marlin", {}).get("en_iyi_ms"))
            if t and m:
                rs.append(m / t)
        g = geo(rs)
        if g is None:
            continue
        yorum = ("Marlin daha hızlı" if g < 0.97 else "Marlin daha yavaş" if g > 1.03 else "başa baş")
        kutular.append(f'<div class="kutu"><div class="kbas">{e(baslik)}, {e(DILLER[taban][0])}\'ye göre</div><div class="kdeger">{oran_yaz(g)}</div>'
                       f'<div class="kalt">Marlin / {e(DILLER[taban][0])}, {len(rs)} iş yükünün geometrik ortalaması · {yorum}</div></div>')
        # Aynı grupta Mojo ile (düz programlar)
        rs = []
        for ad in adlar:
            v = veri.get(ad, {})
            t, m = sayi(v.get("mojo", {}).get("en_iyi_ms")), sayi(v.get("marlin", {}).get("en_iyi_ms"))
            if t and m:
                rs.append(m / t)
        g = geo(rs)
        if g:
            yorum = ("Marlin daha hızlı" if g < 0.97 else "Marlin daha yavaş" if g > 1.03 else "başa baş")
            kutular.append(f'<div class="kutu"><div class="kbas">{e(baslik)}, Mojo\'ya göre</div><div class="kdeger">{oran_yaz(g)}</div>'
                           f'<div class="kalt">Marlin / Mojo (düz programlar), {len(rs)} iş yükünün geometrik ortalaması · {yorum}</div></div>')
    return '<div class="kutular">' + "".join(kutular) + "</div>"


def ayarli_bolumu():
    """Düz ve ayarlı Mojo programlarının yan yana karşılaştırması."""
    adlar = [ad for ad in TUM_ADLAR if "mojo_ayarli" in veri.get(ad, {})]
    if not adlar:
        return ""
    satir, rs = [], []
    for ad in adlar:
        v = veri[ad]
        taban = "cuda" if "cuda" in v else "c"
        m = sayi(v.get("marlin", {}).get("en_iyi_ms"))
        md = sayi(v.get("mojo", {}).get("en_iyi_ms"))
        ma = sayi(v["mojo_ayarli"].get("en_iyi_ms"))
        t = sayi(v.get(taban, {}).get("en_iyi_ms"))
        if m and ma:
            rs.append(m / ma)
        satir.append(
            f'<tr><td class="sol">{kod_dugmesi(ad)}<br><small>{e(ACIKLAMA.get(ad, ""))}</small></td>'
            f'<td>{ms_yaz(m)}</td><td>{ms_yaz(md)}</td><td><b>{ms_yaz(ma)}</b></td>'
            f'<td>{ms_yaz(t)} <small>{e(DILLER[taban][0])}</small></td>'
            f'<td><b>{oran_yaz(m / ma) if m and ma else "–"}</b></td>'
            f'<td class="sol aciklama">{AYARLAMA.get(ad, "")}</td></tr>')
    g = geo(rs)
    ozet_cumle = (f"Bu {len(rs)} iş yükünde Marlin / ayarlı Mojo geometrik ortalaması <b>{oran_yaz(g)}</b>."
                  if g else "")
    return (
        '<section><h2>Adil karşılaştırma: ayarlı Mojo</h2>'
        '<p class="not">Yukarıdaki Mojo programları diğer dillerle aynı düz döngülerle yazıldı. Mojo, '
        'vektörleştirmeyi ve ayarlı kütüphaneleri programcıya bırakır; bu bölüm, Mojo bilen birinin aynı işi '
        'nasıl yazacağını ölçer. Grafiklerde ve tablolarda "Mojo (ayarlı)" olarak da görünür. '
        f'{ozet_cumle}</p>'
        '<div class="scroll"><table><thead><tr><th class="sol">İş yükü</th><th>Marlin</th><th>Mojo (düz)</th>'
        '<th>Mojo (ayarlı)</th><th>Taban</th><th>Marlin / ayarlı Mojo</th><th class="sol">Ayarlı sürümde ne değişti</th>'
        '</tr></thead><tbody>' + "".join(satir) + '</tbody></table></div></section>')


def kod_miktari_bolumu():
    # 1. Her grupta, grubun bütün iş yüklerinde bulunan dillerin toplam satırı
    parcalar = []
    for gid, baslik, taban, _, adlar in GRUPLAR:
        diller = [d for d in DILLER if all(d in SATIR.get(ad, {}) for ad in adlar)]
        toplam = {d: sum(SATIR[ad][d] for ad in adlar) for d in diller}
        if not toplam:
            continue
        enbuyuk = max(toplam.values())
        satir = "".join(
            f'<div class="cs"><span class="cad">{e(DILLER[d][0])}</span>'
            f'<span class="cbar"><i class="s{DILLER[d][1]}" style="width:{100 * n / enbuyuk:.1f}%"></i></span>'
            f'<span class="cn">{n}</span></div>' for d, n in toplam.items())
        parcalar.append(f'<div class="cgrup"><h3>{e(baslik)} <small>({len(adlar)} iş yükü, toplam satır)</small></h3>{satir}</div>')
    # 2. GPU işlerinde GPU'ya özgü kavramlar
    gpu_satir = []
    for ad in GRUPLAR[2][4]:
        for d in DILLER:
            metin = KOD.get(ad, {}).get(d)
            if metin is None:
                continue
            k = gpu_kavramlari(metin, d)
            liste = ", ".join(f"{a}" + (f" ×{n}" if n > 1 else "") for a, n in k.items())
            gpu_satir.append(f'<tr><td class="sol">{kod_dugmesi(ad)}</td><td class="sol">{e(DILLER[d][0])}</td>'
                             f'<td>{SATIR[ad][d]}</td><td>{len(k)}</td><td>{sum(k.values())}</td>'
                             f'<td class="sol"><small><code class="duz">{e(liste) or "–"}</code></small></td></tr>')
    return (
        '<section><h2>Kod miktarı</h2>'
        '<p class="not">Satır: boş ve yalnızca yorum olan satırlar dışındaki satırlar; veri hazırlığı, süre ölçümü ve '
        'sağlama satırı dahil (her dilde aynı iş). İş yükü adına tıklayınca kodlar açılır.</p>'
        f'<div class="cgruplar">{"".join(parcalar)}</div>'
        '<h3>GPU işlerinde GPU\'ya özgü kavramlar</h3>'
        '<p class="not">Kodda geçen GPU\'ya özgü API adları: çekirdek tanımı, iş parçacığı indisleri, paylaşımlı bellek, '
        'bariyer, atomik işlem, aygıt belleği ve kopyalama. "Farklı": kaç ayrı kavram kullanıldığı; "kullanım": toplam kaç kez geçtiği.</p>'
        '<div class="scroll"><table><thead><tr><th class="sol">İş yükü</th><th class="sol">Dil</th><th>Satır</th>'
        '<th>Farklı</th><th>Kullanım</th><th class="sol">Kavramlar</th></tr></thead><tbody>'
        + "".join(gpu_satir) + '</tbody></table></div></section>')


def gelisim_bolumu():
    """sonuclar.onceki.tsv'ye göre Marlin'in değişimi. Süreler makinenin o anki durumuna göre
    oynadığı için aynı ölçümdeki taban dile (C / CUDA) oran da gösterilir."""
    if not os.path.exists(ONCEKI):
        return ""
    eski_meta, eski_satirlar = oku(ONCEKI)
    eski = {}
    for s in eski_satirlar:
        eski.setdefault(s["ad"], {})[s["dil"]] = s
    satir, gruplar = [], []
    for gid, baslik, taban, _, adlar in GRUPLAR:
        rs = []
        for ad in adlar:
            yeni_v, eski_v = veri.get(ad, {}), eski.get(ad, {})
            m1, m0 = sayi(yeni_v.get("marlin", {}).get("en_iyi_ms")), sayi(eski_v.get("marlin", {}).get("en_iyi_ms"))
            t1, t0 = sayi(yeni_v.get(taban, {}).get("en_iyi_ms")), sayi(eski_v.get(taban, {}).get("en_iyi_ms"))
            if not (m1 and m0):
                continue
            hiz = m0 / m1
            rs.append(hiz)
            r0 = oran_yaz(m0 / t0) if t0 else "–"
            r1 = oran_yaz(m1 / t1) if t1 else "–"
            virgul = lambda x: f"{x:.2f}".replace(".", ",")
            if hiz >= 1.10:
                degisim = f'<span class="iyi">{virgul(hiz)}× hızlı</span>'
            elif hiz <= 1 / 1.10:
                degisim = f'<span class="kotu">{virgul(1 / hiz)}× yavaş</span>'
            else:
                degisim = '<span class="not">aynı</span>'
            satir.append(
                f'<tr><td class="sol">{kod_dugmesi(ad)}<br><small>{e(baslik)}</small></td>'
                f'<td>{ms_yaz(m0)}</td><td><b>{ms_yaz(m1)}</b></td><td class="nw">{degisim}</td>'
                f'<td class="nw">{r0} → <b>{r1}</b> <small>{e(DILLER[taban][0])}</small></td>'
                f'<td class="sol aciklama">{GELISIM_NOTU.get(ad, "")}</td></tr>')
        g = geo(rs)
        if g:
            gruplar.append(f"{e(baslik.lower())}: <b>{g:.2f}×</b>".replace(".", ","))
    if not satir:
        return ""
    return (
        '<section><h2>Önceki ölçüme göre Marlin</h2>'
        f'<p class="not">Önceki ölçüm: {e(eski_meta.get("tarih", "?"))}. Aynı makine, aynı programlar; yalnızca Marlin '
        'derleyicisi değişti. Bu makinede süreler ölçümden ölçüme %5-10 oynar; bu yüzden ±%10 içindeki değişim '
        '"aynı" sayılır ve aynı ölçümdeki C\'ye (GPU\'da CUDA C\'ye) oran da gösterilir. Hızlanma (eski / yeni '
        f'süre) geometrik ortalaması: {", ".join(gruplar)}.</p>'
        '<div class="scroll"><table><thead><tr><th class="sol">İş yükü</th><th>Önce (ms)</th><th>Şimdi (ms)</th>'
        '<th>Değişim</th><th>Marlin / taban</th><th class="sol">Ne değişti</th></tr></thead><tbody>'
        + "".join(satir) + '</tbody></table></div></section>')


def derleme_tablosu():
    satir = []
    for d, (adi, _) in DILLER.items():
        ds = sorted(sayi(s["derleme_ms"]) for s in satirlar if s["dil"] == d and sayi(s["derleme_ms"]))
        bs = sorted(sayi(s["boyut_kb"]) for s in satirlar if s["dil"] == d and sayi(s["boyut_kb"]))
        if not ds:
            continue
        orta = lambda a: a[len(a) // 2]
        satir.append(f"<tr><td class='sol'>{e(adi)}</td><td>{len(ds)}</td><td>{ms_yaz(orta(ds))}</td>"
                     f"<td>{ms_yaz(max(ds))}</td><td>{orta(bs):.0f}</td></tr>")
    return ("<table class='dar'><thead><tr><th class='sol'>Dil</th><th>Program</th><th>Ortanca derleme (ms)</th>"
            "<th>En uzun (ms)</th><th>Ortanca boyut (KB)</th></tr></thead><tbody>" + "".join(satir) + "</tbody></table>")


def kod_verisi():
    """Pencerenin kullandığı veri: iş yükü -> açıklama, sağlama durumu, her dilin kodu ve sonucu."""
    sonuc = {}
    for ad in TUM_ADLAR:
        v = veri.get(ad, {})
        diller = []
        for d in DILLER:
            if d not in KOD.get(ad, {}):
                continue
            diller.append({
                "dil": DILLER[d][0], "seri": DILLER[d][1], "dosya": ad + UZANTI[d],
                "ms": ms_yaz(sayi(v.get(d, {}).get("en_iyi_ms"))), "satir": SATIR[ad][d],
                "yorum": "#" if d in ("mojo", "mojo_ayarli") else "//", "kod": KOD[ad][d]})
        saglar = [v[d]["sagla"] for d in v if v[d].get("sagla", "-") not in ("-", "")]
        ayni = bool(saglar) and all(sagla_ayni(s, saglar[0]) for s in saglar)
        sonuc[ad] = {"aciklama": ACIKLAMA.get(ad, ""), "sagla": saglar[0] if saglar else "",
                     "ayni": ayni, "diller": diller}
    return json.dumps(sonuc, ensure_ascii=False).replace("</", "<\\/")


baslik_yolu = os.path.join(DIR, "baslik.txt")
sayfa_basligi = (open(baslik_yolu, encoding="utf-8").read().strip() if os.path.exists(baslik_yolu)
          else "Marlin · C · C++ · Mojo karşılaştırması")
yorum_yolu = os.path.join(DIR, "yorum.html")
yorum = open(yorum_yolu, encoding="utf-8").read() if os.path.exists(yorum_yolu) else ""

ortam = "".join(f"<tr><td class='sol'>{e(k)}</td><td class='sol'>{e(v)}</td></tr>" for k, v in meta.items())

bolumler = []
for gid, baslik, taban, aciklama, adlar in GRUPLAR:
    if not any(ad in veri for ad in adlar):
        continue
    bolumler.append(f'<section><h2>{e(baslik)}</h2><p class="not">{e(aciklama)} İş yükü adına tıklayınca kodlar açılır.</p>'
                    f'{grafik(gid, adlar, taban)}{tablo(adlar, taban)}</section>')

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--page:#e7e4df;--accent:#c8371e;--text-primary:#111;--text-secondary:#5f5b56;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--good:#006c10;--bad:#dc3c3d;--wash:rgba(37,125,224,.07);
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17;--series-7:#6a4ce2}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--page:#0f0e0d;--accent:#e8664d;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--good:#53c556;--bad:#eb6263;--wash:rgba(51,140,237,.12);
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#2e8b57;--series-7:#9887ef}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0f0e0d;--accent:#e8664d;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;
--wash:rgba(51,140,237,.12);--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#2e8b57;--series-7:#9887ef}
*{box-sizing:border-box}
*{min-width:0}
body{margin:0;background:var(--page);color:var(--text-primary);font:16px/1.55 "Schibsted Grotesk",system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
.scroll{overflow-x:auto}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh}
main{max-width:1080px;margin:0 auto;padding:36px 18px 64px}
h1{font-size:clamp(28px,4.4vw,44px);line-height:1.08;margin:0 0 10px;font-weight:700}h2{font-size:19px;margin:0 0 6px}h3{font-size:16px;margin:20px 0 6px}
.alt{color:var(--text-secondary);margin:0 0 20px}
.nw{white-space:nowrap}
section,.kart{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:20px 22px;margin:18px 0}
.not{color:var(--text-secondary);margin:0 0 12px;font-size:14px}
.kutular{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:18px 0}
.kutu{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.kbas{color:var(--text-secondary);font-size:13px}.kdeger{font-size:34px;font-weight:700;margin:2px 0;color:var(--accent)}
.kalt{color:var(--text-secondary);font-size:12.5px}
.grafik{width:100%;min-width:620px;height:auto;display:block;margin:4px 0 14px}
.grafik text{font:12px "Schibsted Grotesk",system-ui,-apple-system,"Segoe UI",sans-serif}
.grafik .eksen{fill:var(--text-secondary);font-variant-numeric:tabular-nums}
.grafik .satir{fill:var(--text-primary);font-weight:500;cursor:pointer;text-decoration:underline dotted;text-underline-offset:3px}
.grafik .satir:hover,.grafik .satir:focus-visible{fill:var(--accent);outline:none}
.grafik .deger{fill:var(--text-primary);font-variant-numeric:tabular-nums}
.grafik .yok{fill:var(--text-secondary);font-style:italic}
.grafik .izgara{stroke:var(--grid);stroke-width:1}.grafik .taban{stroke:var(--axis);stroke-width:1.5}
.grafik .isabet{fill:transparent}.grafik .cubuk:hover .isabet{fill:var(--wash)}
.s1{fill:var(--series-1);background:var(--series-1)}.s2{fill:var(--series-2);background:var(--series-2)}
.s3{fill:var(--series-3);background:var(--series-3)}.s4{fill:var(--series-4);background:var(--series-4)}
.s5{fill:var(--series-5);background:var(--series-5)}.s6{fill:var(--series-6);background:var(--series-6)}
.s7{fill:var(--series-7);background:var(--series-7)}
.lejant{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-secondary)}
.lej{display:inline-flex;align-items:center;gap:6px}.lej i{display:inline-block;width:12px;height:12px;border-radius:3px}.lej i.cizgi{width:2px;height:14px;border-radius:0;background:var(--axis)}
table{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;vertical-align:top}
th{color:var(--text-secondary);font-weight:500}.sol{text-align:left}
td small{color:var(--text-secondary);font-weight:400}td.bos{color:var(--text-secondary)}
td.enhizli{font-weight:700}
td.aciklama{min-width:260px;font-size:13px}
table.dar{width:auto}
.iyi{color:var(--good)}.kotu{color:var(--bad);font-weight:600}
.yorum p,.yorum li{max-width:78ch}.yorum ul{padding-left:20px}
code{font:13px ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--wash);padding:1px 4px;border-radius:4px}
code.duz{background:none;padding:0;font-size:12px}
button{font:inherit;color:inherit}
.kodac{background:none;border:0;padding:0;font-weight:700;color:var(--text-primary);cursor:pointer;text-decoration:underline dotted;text-underline-offset:3px}
.kodac:hover{color:var(--accent)}.kodac:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:2px}
.cgruplar{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:8px 24px}
.cgrup h3{margin-top:6px}.cgrup h3 small{color:var(--text-secondary);font-weight:400}
.cs{display:grid;grid-template-columns:7em minmax(0,1fr) 3em;gap:8px;align-items:center;font-size:13.5px;margin:3px 0}
.cbar{height:10px}.cbar i{display:block;height:10px;border-radius:0 3px 3px 0}
.cn{text-align:right;font-variant-numeric:tabular-nums}
dialog{border:1px solid var(--border);border-radius:12px;padding:0;width:min(1240px,96vw);height:min(900px,92vh);
background:var(--surface-1);color:var(--text-primary)}
dialog::backdrop{background:rgba(0,0,0,.45)}
dialog[open]{display:flex;flex-direction:column}
.p-ust{display:flex;gap:12px;align-items:flex-start;justify-content:space-between;padding:16px 20px 10px;border-bottom:1px solid var(--grid)}
.p-ust h2{margin:0}.p-ust p{margin:4px 0 0}
.p-dugmeler{display:flex;gap:8px;flex:none}
.p-dugmeler button,.kopyala{border:1px solid var(--border);background:var(--page);border-radius:8px;padding:8px 12px;cursor:pointer;min-height:40px}
.p-dugmeler button[aria-pressed="true"]{background:var(--text-primary);color:var(--surface-1)}
.p-dugmeler button:focus-visible,.sekme:focus-visible,.kopyala:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#p-sekmeler{display:flex;flex-wrap:wrap;gap:6px;padding:10px 20px 0}
.sekme{border:1px solid var(--border);border-bottom:0;background:var(--page);border-radius:8px 8px 0 0;padding:8px 12px;cursor:pointer;
display:inline-flex;gap:8px;align-items:center;font-size:14px;min-height:40px}
.sekme i{width:10px;height:10px;border-radius:3px;display:inline-block}
.sekme small{color:var(--text-secondary)}
.sekme[aria-selected="true"]{background:var(--surface-1);font-weight:700;box-shadow:inset 0 2px 0 var(--accent)}
#p-govde{flex:1;overflow:auto;padding:0 20px 16px;border-top:1px solid var(--grid)}
#p-govde.yan{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;padding-top:14px;align-content:start}
.bolme{display:flex;flex-direction:column;min-height:0}
.bolme-ust{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 0 6px}
.bolme-ad{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 10px}
.bolme-ust b{display:inline-flex;gap:8px;align-items:center;white-space:nowrap}.bolme-ust i{width:10px;height:10px;border-radius:3px;display:inline-block}
.bolme-ust small{color:var(--text-secondary);font-weight:400}.kopyala{flex:none}
.kopyala{padding:4px 10px;min-height:32px;font-size:13px}
#p-govde.yan .kod{max-height:62vh}
pre.kod{margin:0;overflow:auto;background:var(--page);border:1px solid var(--grid);border-radius:8px;padding:10px 0;
font:12.5px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;counter-reset:n;tab-size:4}
.ks{display:block;padding:0 14px 0 0;white-space:pre}
.ks::before{counter-increment:n;content:counter(n);display:inline-block;width:3.2em;padding-right:1em;text-align:right;color:var(--text-secondary);opacity:.6;user-select:none}
.ky{color:var(--text-secondary);font-style:italic}
@media (max-width:600px){.p-ust{flex-direction:column}dialog{width:100vw;height:100vh;max-width:none;max-height:none;border-radius:0}}
"""

SCRIPT = """
{
const K = JSON.parse(document.getElementById('kodlar').textContent);
const dlg = document.getElementById('pencere');
const sekmeler = document.getElementById('p-sekmeler');
const govde = document.getElementById('p-govde');
const yanBtn = document.getElementById('p-yan');
let ad = null, secili = 0, yanyana = false;
try { yanyana = localStorage.getItem('kod-yanyana') === '1'; } catch (_) {}

function kodBlogu(d) {
  const pre = document.createElement('pre');
  pre.className = 'kod';
  pre.tabIndex = 0;
  for (const l of d.kod.replace(/\\n$/, '').split('\\n')) {
    const s = document.createElement('span');
    s.className = 'ks' + (l.trim().startsWith(d.yorum) ? ' ky' : '');
    s.textContent = l + '\\n';
    pre.append(s);
  }
  return pre;
}
function bolme(d) {
  const b = document.createElement('div');
  b.className = 'bolme';
  const ust = document.createElement('div');
  ust.className = 'bolme-ust';
  const baslik = document.createElement('div');
  baslik.className = 'bolme-ad';
  const ad = document.createElement('b');
  const i = document.createElement('i');
  i.className = 's' + d.seri;
  ad.append(i, document.createTextNode(d.dil));
  const sm = document.createElement('small');
  sm.textContent = d.dosya + ' · ' + d.ms + ' ms · ' + d.satir + ' satır';
  baslik.append(ad, sm);
  const kop = document.createElement('button');
  kop.type = 'button';
  kop.className = 'kopyala';
  kop.textContent = 'Kopyala';
  kop.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(d.kod); kop.textContent = 'Kopyalandı'; }
    catch (_) { kop.textContent = 'Kopyalanamadı'; }
    setTimeout(() => { kop.textContent = 'Kopyala'; }, 1500);
  });
  ust.append(baslik, kop);
  b.append(ust, kodBlogu(d));
  return b;
}
function ciz() {
  const v = K[ad];
  document.getElementById('p-baslik').textContent = ad;
  const sagla = v.ayni ? 'Bütün diller aynı sonucu verdi (sağlama: ' + v.sagla + ').'
                       : 'Sağlama değerleri farklı: tabloya bakın.';
  document.getElementById('p-alt').textContent = v.aciklama + '. ' + sagla +
    ' Süreler, aşağıdaki kodların derlenip çalıştırılmasıyla ölçüldü (en iyi süre).';
  yanBtn.setAttribute('aria-pressed', String(yanyana));
  sekmeler.replaceChildren();
  govde.replaceChildren();
  govde.className = yanyana ? 'yan' : '';
  sekmeler.hidden = yanyana;
  if (yanyana) { for (const d of v.diller) govde.append(bolme(d)); return; }
  v.diller.forEach((d, j) => {
    const s = document.createElement('button');
    s.type = 'button';
    s.className = 'sekme';
    s.setAttribute('role', 'tab');
    s.setAttribute('aria-selected', String(j === secili));
    s.tabIndex = j === secili ? 0 : -1;
    const i = document.createElement('i');
    i.className = 's' + d.seri;
    const sm = document.createElement('small');
    sm.textContent = d.ms + ' ms · ' + d.satir + ' satır';
    s.append(i, document.createTextNode(d.dil), sm);
    s.addEventListener('click', () => { secili = j; ciz(); sekmeler.children[j].focus(); });
    sekmeler.append(s);
  });
  govde.append(bolme(v.diller[secili]));
}
sekmeler.addEventListener('keydown', ev => {
  if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft') return;
  const n = K[ad].diller.length;
  secili = (secili + (ev.key === 'ArrowRight' ? 1 : n - 1)) % n;
  ciz();
  sekmeler.children[secili].focus();
});
function ac(yeni) {
  if (!K[yeni]) return;
  ad = yeni; secili = 0;
  ciz();
  if (!dlg.open) dlg.showModal();
}
document.addEventListener('click', ev => {
  const t = ev.target.closest('.kodac');
  if (t) ac(t.dataset.ad);
});
document.addEventListener('keydown', ev => {
  const t = ev.target.closest && ev.target.closest('text.kodac');
  if (t && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); ac(t.dataset.ad); }
});
yanBtn.addEventListener('click', () => {
  yanyana = !yanyana;
  try { localStorage.setItem('kod-yanyana', yanyana ? '1' : '0'); } catch (_) {}
  ciz();
});
document.getElementById('p-kapat').addEventListener('click', () => dlg.close());
dlg.addEventListener('click', ev => { if (ev.target === dlg) dlg.close(); });
}
"""

sayfa = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Marlin, C, C++ ve Mojo karşılaştırması</title>
<meta name="claude:search" content="Marlin programlama dilinin C, C++, Mojo ve CUDA ile karşılaştırmalı performans ölçüm raporu. Tek çekirdek, çok çekirdek ve GPU iş yükleri için süre oranlarını yatay çubuk grafiklerle ve tablolarla gösterir; iş yüküne tıklayınca her dilde ölçülen kod sekmeli ya da yan yana açılır. Kod satırı ve GPU kavramı sayıları da var. Benchmark raporu, derleyici karşılaştırması.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body><div class="viz-root"><main>
<h1>{e(sayfa_basligi)}</h1>
<p class="alt">{e(meta.get("tarih", ""))} · {e(meta.get("islemci", ""))} · her program {e(meta.get("tekrar", "?"))} kez çalıştırıldı, en iyi süre kullanıldı (tabloda üzerine gelince ortanca görünür). Kalın sayı: o satırın en hızlısı. İş yükü adına tıklayınca her dildeki kod açılır.</p>
{ozet()}
{gelisim_bolumu()}
<section class="yorum"><h2>Değerlendirme</h2>{yorum or '<p class="not">yorum.html yok.</p>'}</section>
{"".join(bolumler)}
{ayarli_bolumu()}
{kod_miktari_bolumu()}
<section><h2>Derleme süresi ve program boyutu</h2>
<p class="not">Her dilin bu takımdaki programları için. Marlin derleyicisi hata ayıklama (debug) yapısıyla derlenmiştir; sürüm yapısında derleme daha kısadır.</p>
<div class="scroll">{derleme_tablosu()}</div></section>
<section><h2>Ortam ve derleyiciler</h2><div class="scroll"><table class="dar"><tbody>{ortam}</tbody></table></div>
<p class="not">Yeniden üretmek için: <code>bench/diller/olc.sh</code>, ardından <code>python3 bench/diller/rapor.py</code>.
Her program süresini kendisi ölçer: veri hazırlığı ve GPU'nun ilk başlatılması süreye girmez. C ve C++ programları
yalnızca saat fonksiyonu ve başlıkları içeren <code>ortak.h</code>'yi kullanır.</p></section>
</main>
<dialog id="pencere" aria-labelledby="p-baslik">
<div class="p-ust"><div><h2 id="p-baslik"></h2><p id="p-alt" class="not"></p></div>
<div class="p-dugmeler"><button type="button" id="p-yan" aria-pressed="false">Yan yana</button><button type="button" id="p-kapat" aria-label="Kapat">Kapat</button></div></div>
<div id="p-sekmeler" role="tablist" aria-label="Diller"></div>
<div id="p-govde"></div>
</dialog>
</div>
<script type="application/json" id="kodlar">{kod_verisi()}</script>
<script>{SCRIPT}</script>
</body></html>
"""
with open(CIKTI, "w", encoding="utf-8") as f:
    f.write(sayfa)
print("rapor:", CIKTI)
