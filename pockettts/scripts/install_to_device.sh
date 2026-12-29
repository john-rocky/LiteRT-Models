#!/usr/bin/env bash
set -euo pipefail

src="${1:-pocket/english_2026-10}"
dst="/sdcard/Android/data/com.pockettts/files/english_2026-10"

test -f "$src/pocket_lm_multi_fp16.tflite"
test -d "$src/voices"

adb shell mkdir -p "$dst/voices"

for file in "$src"/*.tflite "$src"/*.bin "$src"/*.tsv; do
    adb push "$file" "$dst/"
done

for file in "$src"/voices/*.bin; do
    adb push "$file" "$dst/voices/"
done

echo "Pocket TTS files installed in $dst"
