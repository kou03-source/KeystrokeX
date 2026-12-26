#!/usr/bin/env bash
# kbd-audio をビルドするスクリプト（Windows ARM64 / MSYS2 CLANGARM64 用）
#
# 事前準備（管理者 PowerShell）:
#   winget install MSYS2.MSYS2
#   C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed \
#     mingw-w64-clang-aarch64-toolchain mingw-w64-clang-aarch64-SDL2 \
#     mingw-w64-clang-aarch64-cmake mingw-w64-clang-aarch64-fftw make"
#
# 実行:
#   C:\msys64\usr\bin\bash.exe -lc "bash scripts/build_kbd_audio.sh"
#
# このスクリプトは MSYS2 の bash から実行すること。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/third_party/kbd-audio"
OUT="$SRC/build"
WORK="${TMPDIR:-/tmp}/keystrokex-kbd-audio"

if [ ! -f "$SRC/CMakeLists.txt" ]; then
  echo "third_party/kbd-audio がありません。git submodule update --init --recursive を実行してください" >&2
  exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK"
cp -r "$SRC/." "$WORK/"

mkdir -p "$WORK/build"
cd "$WORK/build"
cmake .. -G "MSYS Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
make -j4 keytap keytap2 keytap3 record-full play-full key-detector view-gui keytap-gui

mkdir -p "$OUT"
cp "$WORK"/build/*.exe "$OUT"/
# SDL2.dll を同梱（なければ PATH から探す）
for d in /clangarm64/bin/SDL2.dll /mingw64/bin/SDL2.dll /ucrt64/bin/SDL2.dll; do
  if [ -f "$d" ]; then cp "$d" "$OUT"/; break; fi
done

echo "ビルド完了: $OUT"
ls -la "$OUT"
