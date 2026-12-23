#!/usr/bin/env bash
# Diller arası ölçüm: her iş yükü Marlin, C, C++ ve Mojo ile (GPU işlerinde
# CUDA C ve cuBLAS ile) aynı algoritmayla yazılmıştır. Bu betik hepsini
# derler, her programı TEKRAR kez çalıştırır ve sonuçları bir TSV dosyasına
# yazar; rapor.py bu dosyadan HTML raporu üretir.
# <ad>.ayarli.mojo: aynı işin Mojo'ya özgü elle ayarlanmış sürümü (vectorize,
# comptime, MAX kütüphanesi); raporda "Mojo (ayarlı)" olarak ayrı gösterilir.
#
# Kullanım (WSL / Linux):
#   bench/diller/olc.sh                    # hepsi
#   bench/diller/olc.sh fib kmeans_par     # yalnızca bunlar
#   TEKRAR=7 bench/diller/olc.sh
#   python3 bench/diller/rapor.py          # sonuclar.tsv -> rapor.html
#
# Her program ilk satırda "ms <süre>", ikinci satırda "sagla ..." yazar.
# Süreyi program kendisi ölçer: veri hazırlığı ve GPU ısınması dışarıda kalır.
#
# Ortam değişkenleri:
#   MARLIN         derleyici (varsayılan: ../../cmake-build-debug/marlin)
#   MARLIN_FLAGS   (varsayılan: -O2 --cpu=native)
#   CC, CXX        (varsayılan: clang, clang++); CFLAGS (varsayılan: -O3 -march=native)
#   MOJO           mojo komutu (varsayılan: PATH'te ya da ~/.local/modular-pkgs/bin/mojo).
#                  Paralel ve GPU programları max.algorithm / max.gpu paketlerini
#                  kullanır; bunlar yalnızca "mojo" pip paketinde yoktur, tam kurulum
#                  gerekir: pip3 install --target ~/.local/modular-pkgs mojo max-core
#   NVCC           (varsayılan: nvcc ya da /usr/local/cuda/bin/nvcc)
#   TEKRAR         her programın kaç kez çalıştırılacağı (varsayılan: 5)
#   SONUC          sonuç dosyası (varsayılan: bench/diller/sonuclar.tsv)
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
cd "$DIR"
MARLIN=${MARLIN:-$DIR/../../cmake-build-debug/marlin}
MARLIN_FLAGS=${MARLIN_FLAGS:--O2 --cpu=native}
CC=${CC:-clang}
CXX=${CXX:-clang++}
CFLAGS=${CFLAGS:--O3 -march=native}
TEKRAR=${TEKRAR:-5}
SONUC=${SONUC:-$DIR/sonuclar.tsv}

if [ -z "${MOJO:-}" ]; then
    MOJO=""
    if command -v mojo > /dev/null 2>&1; then MOJO=mojo; fi
    for d in "$HOME/.local/modular-pkgs" "$HOME/.local/mojo-pkgs"; do
        if [ -z "$MOJO" ] && [ -x "$d/bin/mojo" ]; then
            MOJO="$d/bin/mojo"
            export PYTHONPATH="$d${PYTHONPATH:+:$PYTHONPATH}"
        fi
    done
fi
if [ -z "${NVCC:-}" ]; then
    if command -v nvcc > /dev/null 2>&1; then NVCC=nvcc
    elif [ -x /usr/local/cuda/bin/nvcc ]; then NVCC=/usr/local/cuda/bin/nvcc
    else NVCC=""; fi
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# OpenMP: clang'da libomp yoksa gcc / g++ kullanılır.
echo 'int main(void){return 0;}' > "$TMP/omp.c"
OMP_CC=$CC; OMP_CXX=$CXX
if ! "$CC" -fopenmp "$TMP/omp.c" -o "$TMP/omp" > /dev/null 2>&1; then OMP_CC=gcc; OMP_CXX=g++; fi

simdi_ms() { date +%s%3N; }

# derle <dil> <kaynak> <çıktı>: başarılıysa 0
derle() {
    local dil=$1 src=$2 out=$3
    case $dil in
        marlin) "$MARLIN" "$src" $MARLIN_FLAGS -o "$out" ;;
        c)      if grep -q '#pragma omp' "$src"; then "$OMP_CC" $CFLAGS -fopenmp "$src" -o "$out" -lm
                else "$CC" $CFLAGS "$src" -o "$out" -lm; fi ;;
        cpp)    "$CXX" $CFLAGS -std=c++17 -pthread "$src" -o "$out" ;;
        mojo|mojo_ayarli) [ -n "$MOJO" ] && "$MOJO" build "$src" -o "$out" ;;
        cuda)   [ -n "$NVCC" ] && "$NVCC" -O3 -arch=native "$src" -o "$out" ;;
        cublas) [ -n "$NVCC" ] && "$NVCC" -O3 -arch=native "$src" -o "$out" -lcublas ;;
    esac
}

# Sürüm bilgisi (raporun başlığı için)
{
    echo "#tarih	$(date '+%Y-%m-%d %H:%M')"
    echo "#islemci	$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //') ($(nproc) mantıksal çekirdek)"
    command -v nvidia-smi > /dev/null 2>&1 && echo "#gpu	$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
    echo "#sistem	$(uname -sr)"
    echo "#marlin	$("$MARLIN" --version 2>/dev/null | head -1 || echo marlin) | $MARLIN_FLAGS"
    echo "#c	$("$CC" --version | head -1) | $CFLAGS (OpenMP: $OMP_CC)"
    echo "#cpp	$("$CXX" --version | head -1) | $CFLAGS -std=c++17"
    [ -n "$MOJO" ] && echo "#mojo	$("$MOJO" --version 2>/dev/null | head -1) | mojo build (varsayılan: -O3, işlemciye özel)"
    [ -n "$NVCC" ] && echo "#cuda	$("$NVCC" --version | tail -2 | head -1) | -O3 -arch=native"
    echo "#tekrar	$TEKRAR"
    printf 'ad\tdil\ten_iyi_ms\tortanca_ms\tderleme_ms\tboyut_kb\tsagla\tdurum\n'
} > "$SONUC"

if [ $# -gt 0 ]; then ADLAR=("$@"); else
    ADLAR=(); for f in *.marl; do ADLAR+=("${f%.marl}"); done
fi

printf '%-14s %-7s %10s %10s %9s  %s\n' ad dil en_iyi_ms ortanca derleme sagla
for ad in "${ADLAR[@]}"; do
    for dil in marlin c cpp mojo mojo_ayarli cuda cublas; do
        case $dil in
            marlin) src=$ad.marl ;; c) src=$ad.c ;; cpp) src=$ad.cpp ;; mojo) src=$ad.mojo ;;
            mojo_ayarli) src=$ad.ayarli.mojo ;;
            cuda) src=$ad.cu ;; cublas) src=$ad.cublas.cu ;;
        esac
        [ -f "$src" ] || continue
        exe="$TMP/$ad.$dil"
        t0=$(simdi_ms)
        if ! derle "$dil" "$src" "$exe" > "$TMP/err" 2>&1 || [ ! -x "$exe" ]; then
            printf '%s\t%s\t-\t-\t-\t-\t-\tderlenemedi\n' "$ad" "$dil" >> "$SONUC"
            printf '%-14s %-7s derlenemedi: %s\n' "$ad" "$dil" "$(head -3 "$TMP/err" | tr '\n' ' ')"
            continue
        fi
        derleme=$(( $(simdi_ms) - t0 ))
        boyut=$(( $(stat -c %s "$exe") / 1024 ))
        sureler=(); durum=tamam; sagla=""
        for _ in $(seq 1 "$TEKRAR"); do
            if ! timeout 600 "$exe" > "$TMP/out" 2> "$TMP/stderr"; then durum="hata: $(head -1 "$TMP/stderr")"; break; fi
            sureler+=("$(awk '$1 == "ms" {print $2; exit}' "$TMP/out")")
            sagla=$(awk '$1 == "sagla" {$1 = ""; sub(/^ /, ""); print; exit}' "$TMP/out")
        done
        if [ "$durum" != tamam ] || [ ${#sureler[@]} -eq 0 ]; then
            printf '%s\t%s\t-\t-\t%s\t%s\t-\t%s\n' "$ad" "$dil" "$derleme" "$boyut" "$durum" >> "$SONUC"
            printf '%-14s %-7s %s\n' "$ad" "$dil" "$durum"
            continue
        fi
        read -r enIyi ortanca < <(printf '%s\n' "${sureler[@]}" | sort -g | awk '{a[NR] = $1} END {printf "%.3f %.3f\n", a[1], (NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2)}')
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ad" "$dil" "$enIyi" "$ortanca" "$derleme" "$boyut" "$sagla" "$durum" >> "$SONUC"
        printf '%-14s %-7s %10s %10s %7sms  %s\n' "$ad" "$dil" "$enIyi" "$ortanca" "$derleme" "$sagla"
    done
done
echo "sonuçlar: $SONUC"
