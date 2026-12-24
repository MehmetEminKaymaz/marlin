#!/usr/bin/env bash
# CPU ölçüm düzeneği: bench/cpu/*.marl programlarını ve aynı işi yapan C
# karşılıklarını (*.c) derler, her birini TEKRAR kez çalıştırır, en iyi
# süreleri ve oranı (Marlin / C) yazar. Sağlama satırları sayısal olarak
# karşılaştırılır (Marlin ve C kayan noktalı sayıları farklı biçimde yazar).
#
# Kullanım: bench/cpu/olc.sh [marlin] [program adları...]
#   TEKRAR=5 bench/cpu/olc.sh
#   bench/cpu/olc.sh ../../cmake-build-debug/marlin saxpy toplam
#   MARLIN_FLAGS="-O2 --cpu=native" CFLAGS="-O3 -march=native" bench/cpu/olc.sh
#   SONUC=once.txt bench/cpu/olc.sh      # sonuçları dosyaya da yazar
#   KARSILASTIR=once.txt bench/cpu/olc.sh  # önceki Marlin süreleriyle kıyaslar
#
# Ortam değişkenleri:
#   MARLIN_FLAGS  Marlin seçenekleri (varsayılan: -O2)
#   CC, CFLAGS    C derleyicisi ve seçenekleri (varsayılan: clang, -O3).
#                 Adil kıyas için ikisi aynı hedef CPU'yu kullanmalı.
#   TEKRAR        her programın kaç kez çalıştırılacağı (varsayılan: 3)
set -u
cd "$(dirname "$0")"
COMPILER=${1:-../../cmake-build-debug/marlin}
shift $(( $# > 0 ? 1 : 0 ))
MARLIN_FLAGS=${MARLIN_FLAGS:--O2}
CC=${CC:-clang}
command -v "$CC" > /dev/null 2>&1 || CC=cc
CFLAGS=${CFLAGS:--O3}
TEKRAR=${TEKRAR:-3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# OpenMP (paralel karşılaştırmalar için): derleyici desteklemiyorsa gcc denenir.
OMP="-fopenmp"
echo 'int main(void){return 0;}' > "$TMP/omp.c"
if ! "$CC" $OMP "$TMP/omp.c" -o "$TMP/omp" > /dev/null 2>&1; then
    if command -v gcc > /dev/null 2>&1 && gcc -fopenmp "$TMP/omp.c" -o "$TMP/omp" > /dev/null 2>&1; then
        CC_OMP=gcc
    else
        CC_OMP="$CC"; OMP=""
    fi
else
    CC_OMP="$CC"
fi

# En iyi süre (ilk satırın 2. alanı) ve son çalışmanın çıktısı.
olc() {
    local exe=$1 best="" v
    for _ in $(seq 1 "$TEKRAR"); do
        timeout 300 "$exe" > "$TMP/out" 2> "$TMP/stderr" || { echo "HATA"; return; }
        v=$(awk 'NR==1 {print $2}' "$TMP/out")
        if [ -z "$best" ] || awk -v a="$v" -v b="$best" 'BEGIN{exit !(a<b)}'; then best=$v; fi
    done
    sed -n '2,$p' "$TMP/out" > "$exe.sagla"
    printf '%.1f\n' "$best"
}

# İki sağlama satırı sayısal olarak (göreli 1e-9) aynı mı?
ayni() {
    awk 'NR==FNR { for (i = 1; i <= NF; i++) a[FNR, i] = $i; n[FNR] = NF; next }
         { if (NF != n[FNR]) exit 1
           for (i = 1; i <= NF; i++) {
               x = a[FNR, i]; y = $i
               if (x == y) continue
               if (x + 0 != x || y + 0 != y) exit 1
               d = x - y; if (d < 0) d = -d
               m = (x < 0 ? -x : x); if ((y < 0 ? -y : y) > m) m = (y < 0 ? -y : y)
               if (d > 1e-9 * m) exit 1
           } }' "$1" "$2"
}

if [ $# -gt 0 ]; then PROGRAMS=("$@"); else PROGRAMS=(); for f in *.marl; do PROGRAMS+=("${f%.marl}"); done; fi

echo "marlin: $COMPILER $MARLIN_FLAGS | C: $CC $CFLAGS (OpenMP: ${OMP:-yok}${OMP:+ $CC_OMP}) | en iyi / $TEKRAR"
printf '%-14s %12s %12s %8s' program marlin_ms c_ms oran
[ -n "${KARSILASTIR:-}" ] && printf ' %12s %8s' onceki_ms hizlanma
printf '   sagla\n'
[ -n "${SONUC:-}" ] && : > "$SONUC"
logsum=0; count=0
for name in "${PROGRAMS[@]}"; do
    [ -f "$name.marl" ] || { echo "$name: $name.marl yok"; continue; }
    if ! "$COMPILER" "$name.marl" $MARLIN_FLAGS -o "$TMP/$name.m" > "$TMP/err" 2>&1; then
        echo "$name: Marlin derlenemedi"; cat "$TMP/err"; continue
    fi
    m=$(olc "$TMP/$name.m")
    c="-"; check="C yok"
    if [ -f "$name.c" ]; then
        cc_for=$CC; flags=""
        grep -q '#pragma omp' "$name.c" && { cc_for=$CC_OMP; flags=$OMP; }
        if "$cc_for" $CFLAGS $flags "$name.c" -o "$TMP/$name.c.exe" -lm > "$TMP/err" 2>&1; then
            c=$(olc "$TMP/$name.c.exe")
            if ayni "$TMP/$name.m.sagla" "$TMP/$name.c.exe.sagla"; then check="ayni"
            else check="FARKLI: $(tr '\n' ' ' < "$TMP/$name.m.sagla")| $(tr '\n' ' ' < "$TMP/$name.c.exe.sagla")"; fi
        else
            c="derlenemedi"
        fi
    fi
    ratio="-"
    if [[ "$m" =~ ^[0-9.]+$ && "$c" =~ ^[0-9.]+$ ]]; then
        ratio=$(awk -v a="$m" -v b="$c" 'BEGIN{printf "%.2f", a / b}')
        logsum=$(awk -v s="$logsum" -v r="$ratio" 'BEGIN{print s + log(r)}'); count=$((count + 1))
    fi
    printf '%-14s %12s %12s %8s' "$name" "$m" "$c" "$ratio"
    if [ -n "${KARSILASTIR:-}" ]; then
        prev=$(awk -v n="$name" '$1 == n {print $2}' "$KARSILASTIR" 2>/dev/null)
        speed="-"
        [[ "$prev" =~ ^[0-9.]+$ && "$m" =~ ^[0-9.]+$ ]] && speed=$(awk -v a="$prev" -v b="$m" 'BEGIN{printf "%.2fx", a / b}')
        printf ' %12s %8s' "${prev:--}" "$speed"
    fi
    printf '   %s\n' "$check"
    [ -n "${SONUC:-}" ] && echo "$name $m $c" >> "$SONUC"
done
[ "$count" -gt 0 ] && awk -v s="$logsum" -v n="$count" 'BEGIN{printf "geometrik ortalama oran (Marlin / C): %.2f  (1.00 = C ile ayni, kucuk daha iyi)\n", exp(s / n)}'
