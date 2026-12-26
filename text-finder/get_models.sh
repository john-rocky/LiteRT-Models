#!/usr/bin/env bash
# Downloads the five model files into the app and checks each SHA-256. Run it once before the first build.
set -euo pipefail
cd "$(dirname "$0")/app/src/main/assets/models"
base=https://huggingface.co/litert-community/PP-OCRv6-Small-LiteRT/resolve/a9b2febf2022fdd48ac2b5522115d6db3f8e214e
check() { if command -v sha256sum > /dev/null; then sha256sum -c "$@"; else shasum -a 256 -c "$@"; fi; }
while read -r sum file; do
  [ ! -f "$file" ] || continue
  curl -fL --retry 3 -o "$file.part" "$base/$file"
  echo "$sum  $file.part" | check -
  mv "$file.part" "$file"
done < SHA256SUMS
check SHA256SUMS
