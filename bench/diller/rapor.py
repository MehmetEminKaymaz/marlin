#!/usr/bin/env python3
"""sonuclar.tsv (olc.sh çıktısı) -> rapor.html

Kullanım: python3 bench/diller/rapor.py [sonuclar.tsv] [rapor.html]
Aynı dizinde yorum.html varsa raporun "Değerlendirme" bölümüne olduğu gibi eklenir.
"""
import html
import math
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
GIRDI = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DIR, "sonuclar.tsv")
CIKTI = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DIR, "rapor.html")

# Dil -> (görünen ad, renk yuvası). Renk dili izler, sırayı değil.
DILLER = {
    "marlin": ("Marlin", 1),
    "c": ("C", 2),
    "cpp": ("C++", 3),
    "mojo": ("Mojo", 4),
    "cuda": ("CUDA C", 5),
    "cublas": ("cuBLAS", 6),
}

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


meta, satirlar = oku(GIRDI)
veri = {}  # ad -> dil -> satır
for s in satirlar:
    veri.setdefault(s["ad"], {})[s["dil"]] = s

e = html.escape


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
    satir_h = len(diller) * (cubuk + aralik) - aralik + grup_bosluk
    H = ust + len(satir_listesi) * satir_h + 26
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
        p.append(f'<text class="satir" x="{sol - 10}" y="{y + (len(diller) * (cubuk + aralik)) / 2 + 3:.1f}" text-anchor="end">{e(ad)}</text>')
        for i, d in enumerate(diller):
            yy = y + i * (cubuk + aralik)
            m = sayi(v.get(d, {}).get("en_iyi_ms"))
            if not (t and m):
                if d in v or d == "mojo":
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
        y += satir_h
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
            hucre.append(f'<td{cls} title="ortanca {ms_yaz(ort)} ms">{ms_yaz(m)}</td>')
        t = sayi(v.get(taban, {}).get("en_iyi_ms"))
        mm = sayi(v.get("marlin", {}).get("en_iyi_ms"))
        oran = oran_yaz(mm / t) if t and mm else "–"
        referans = v.get(taban, {}).get("sagla") or v.get("marlin", {}).get("sagla", "")
        farkli = [DILLER[d][0] for d in diller if d in v and v[d].get("sagla", "-") not in ("-", "")
                  and not sagla_ayni(v[d]["sagla"], referans)]
        sagla = ('<span class="iyi">✓ aynı</span>' if not farkli
                 else f'<span class="kotu">✗ farklı: {e(", ".join(farkli))}</span>')
        out.append(f'<tr><td class="sol"><b>{e(ad)}</b><br><small>{e(ACIKLAMA.get(ad, ""))}</small></td>'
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
        # Aynı grupta Mojo ile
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
                           f'<div class="kalt">Marlin / Mojo, {len(rs)} iş yükünün geometrik ortalaması · {yorum}</div></div>')
    return '<div class="kutular">' + "".join(kutular) + "</div>"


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
    bolumler.append(f'<section><h2>{e(baslik)}</h2><p class="not">{e(aciklama)}</p>'
                    f'{grafik(gid, adlar, taban)}{tablo(adlar, taban)}</section>')

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--page:#e7e4df;--accent:#c8371e;--text-primary:#111;--text-secondary:#5f5b56;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--good:#006c10;--bad:#dc3c3d;--wash:rgba(37,125,224,.07);
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--page:#0f0e0d;--accent:#e8664d;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--good:#53c556;--bad:#eb6263;--wash:rgba(51,140,237,.12);
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#2e8b57}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0f0e0d;--accent:#e8664d;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--good:#53c556;--bad:#eb6263;
--wash:rgba(51,140,237,.12);--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#2e8b57}
*{box-sizing:border-box}
*{min-width:0}
body{margin:0;background:var(--page);color:var(--text-primary);font:16px/1.55 "Schibsted Grotesk",system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
.scroll{overflow-x:auto}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh}
main{max-width:1080px;margin:0 auto;padding:36px 18px 64px}
h1{font-size:clamp(28px,4.4vw,44px);line-height:1.08;margin:0 0 10px;font-weight:700}h2{font-size:19px;margin:0 0 6px}h3{font-size:16px;margin:20px 0 6px}
.alt{color:var(--text-secondary);margin:0 0 20px}
section,.kart{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:20px 22px;margin:18px 0}
.not{color:var(--text-secondary);margin:0 0 12px;font-size:14px}
.kutular{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin:18px 0}
.kutu{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.kbas{color:var(--text-secondary);font-size:13px}.kdeger{font-size:34px;font-weight:700;margin:2px 0;color:var(--accent)}
.kalt{color:var(--text-secondary);font-size:12.5px}
.grafik{width:100%;min-width:620px;height:auto;display:block;margin:4px 0 14px}
.grafik text{font:12px "Schibsted Grotesk",system-ui,-apple-system,"Segoe UI",sans-serif}
.grafik .eksen{fill:var(--text-secondary);font-variant-numeric:tabular-nums}
.grafik .satir{fill:var(--text-primary);font-weight:500}
.grafik .deger{fill:var(--text-primary);font-variant-numeric:tabular-nums}
.grafik .yok{fill:var(--text-secondary);font-style:italic}
.grafik .izgara{stroke:var(--grid);stroke-width:1}.grafik .taban{stroke:var(--axis);stroke-width:1.5}
.grafik .isabet{fill:transparent}.grafik .cubuk:hover .isabet{fill:var(--wash)}
.s1{fill:var(--series-1);background:var(--series-1)}.s2{fill:var(--series-2);background:var(--series-2)}
.s3{fill:var(--series-3);background:var(--series-3)}.s4{fill:var(--series-4);background:var(--series-4)}
.s5{fill:var(--series-5);background:var(--series-5)}.s6{fill:var(--series-6);background:var(--series-6)}
.lejant{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--text-secondary)}
.lej{display:inline-flex;align-items:center;gap:6px}.lej i{display:inline-block;width:12px;height:12px;border-radius:3px}.lej i.cizgi{width:2px;height:14px;border-radius:0;background:var(--axis)}
table{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;vertical-align:top}
th{color:var(--text-secondary);font-weight:500}.sol{text-align:left}
td small{color:var(--text-secondary)}td.bos{color:var(--text-secondary)}
td.enhizli{font-weight:700}
table.dar{width:auto}
.iyi{color:var(--good)}.kotu{color:var(--bad);font-weight:600}
.yorum p,.yorum li{max-width:78ch}.yorum ul{padding-left:20px}
code{font:13px ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--wash);padding:1px 4px;border-radius:4px}
"""

sayfa = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Marlin, C, C++ ve Mojo karşılaştırması</title>
<meta name="claude:search" content="Marlin programlama dilinin C, C++, Mojo ve CUDA ile karşılaştırmalı performans ölçüm raporu. Tek çekirdek, çok çekirdek ve GPU iş yükleri için süre oranlarını yatay çubuk grafiklerle ve tablolarla gösterir. Benchmark raporu, derleyici karşılaştırması.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body><div class="viz-root"><main>
<h1>{e(sayfa_basligi)}</h1>
<p class="alt">{e(meta.get("tarih", ""))} · {e(meta.get("islemci", ""))} · her program {e(meta.get("tekrar", "?"))} kez çalıştırıldı, en iyi süre kullanıldı (tabloda üzerine gelince ortanca görünür). Kalın sayı: o satırın en hızlısı.</p>
{ozet()}
<section class="yorum"><h2>Değerlendirme</h2>{yorum or '<p class="not">yorum.html yok.</p>'}</section>
{"".join(bolumler)}
<section><h2>Derleme süresi ve program boyutu</h2>
<p class="not">Her dilin bu takımdaki programları için. Marlin derleyicisi hata ayıklama (debug) yapısıyla derlenmiştir; sürüm yapısında derleme daha kısadır.</p>
<div class="scroll">{derleme_tablosu()}</div></section>
<section><h2>Ortam ve derleyiciler</h2><div class="scroll"><table class="dar"><tbody>{ortam}</tbody></table></div>
<p class="not">Yeniden üretmek için: <code>bench/diller/olc.sh</code>, ardından <code>python3 bench/diller/rapor.py</code>.
Her program süresini kendisi ölçer: veri hazırlığı ve GPU'nun ilk başlatılması süreye girmez.</p></section>
</main></div></body></html>
"""
with open(CIKTI, "w", encoding="utf-8") as f:
    f.write(sayfa)
print("rapor:", CIKTI)
