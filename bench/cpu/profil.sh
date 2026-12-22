#!/usr/bin/env bash
# Bir ölçüm programının Marlin ve C sürümünü callgrind altında çalıştırır;
# toplam komut sayısını ve en çok komut harcayan fonksiyonları (kendi
# payları) yan yana yazar. Süreden farklı olarak komut sayısı gürültüsüzdür:
# "Marlin aynı işi kaç komutla yapıyor" sorusunu doğrudan cevaplar.
#
# Kullanım: bench/cpu/profil.sh [marlin] program...
#   bench/cpu/profil.sh ../../cmake-build-debug/marlin map elek
#
# Gerekenler: valgrind (callgrind_annotate ile). Ortam değişkenleri:
#   VALGRIND, CALLGRIND_ANNOTATE  araçların yolu (varsayılan: PATH'te)
#   MARLIN_FLAGS, CC, CFLAGS      olc.sh ile aynı (varsayılan: -O2, clang, -O3)
set -u
cd "$(dirname "$0")"
COMPILER=${1:-../../cmake-build-debug/marlin}
shift $(( $# > 0 ? 1 : 0 ))
VALGRIND=${VALGRIND:-valgrind}
CALLGRIND_ANNOTATE=${CALLGRIND_ANNOTATE:-callgrind_annotate}
MARLIN_FLAGS=${MARLIN_FLAGS:--O2}
CC=${CC:-clang}
command -v "$CC" > /dev/null 2>&1 || CC=cc
CFLAGS=${CFLAGS:--O3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

for name in "$@"; do
    "$COMPILER" "$name.marl" $MARLIN_FLAGS -o "$TMP/$name.m" || { echo "$name: Marlin derlenemedi"; continue; }
    # (paralel karşılaştırmalar callgrind altında tek iş parçacığıyla anlamsızdır)
    "$CC" $CFLAGS "$name.c" -o "$TMP/$name.c.exe" -lm || { echo "$name: C derlenemedi"; continue; }
    for side in m c.exe; do
        "$VALGRIND" --tool=callgrind --callgrind-out-file="$TMP/$name.$side.cg" "$TMP/$name.$side" > /dev/null 2>&1
        echo "=== $name ($([ "$side" = m ] && echo Marlin || echo C))"
        "$CALLGRIND_ANNOTATE" "$TMP/$name.$side.cg" 2>/dev/null |
            sed -n -e '/PROGRAM TOTALS/p' -e '/file:function/,/^$/p' | sed "s|$TMP/||g" | head -12
    done
done
