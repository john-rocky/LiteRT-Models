#!/usr/bin/env bash
# Downloads the model files (1.46 GB) into the app and checks each SHA-256. Run it once before the first build.
set -euo pipefail
cd "$(dirname "$0")/app/src/main/assets"
speech=https://huggingface.co/litert-community/nemotron-3.5-asr-streaming-0.6b/resolve/49c343350343bf659d72455c5eeea2786fc0882f
people=https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT/resolve/0508a6a5a68ab9e87abeee8185760e3a10cb67d5
check() { if command -v sha256sum > /dev/null; then sha256sum -c "$@"; else shasum -a 256 -c "$@"; fi; }
mkdir -p models
while read -r sum file; do
  [ ! -f "$file" ] || continue
  case "$file" in
    models/nemotron_asr_* | tokenizer.json) from=$speech/${file#models/} ;;
    models/*) from=$people/${file#models/} ;;
    *) from=$people/assets/$file ;;
  esac
  curl -fL --retry 3 -o "$file.part" "$from"
  echo "$sum  $file.part" | check -
  mv "$file.part" "$file"
done < SHA256SUMS
check SHA256SUMS
