#!/usr/bin/env bash
# Downloads the model files of models.tsv (853 MB) into the app's assets. A file that is there and right is kept.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
folder=$here/app/src/main/assets/models
mkdir -p "$folder"

right() { # right FILE BYTES SHA256
    [[ -f "$1" && $(wc -c < "$1") -eq "$2" ]] || return 1
    if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | grep -q "^$3 "
}

while IFS=$'\t' read -r name bytes sum url; do
    if right "$folder/$name" "$bytes" "$sum"; then
        echo "ok   $name"
        continue
    fi
    curl -fL --retry 3 --progress-bar -o "$folder/$name.part" "$url"
    right "$folder/$name.part" "$bytes" "$sum" || { echo "$name is not the expected file. Run this again." >&2; exit 1; }
    mv "$folder/$name.part" "$folder/$name"
    echo "new  $name"
done < "$here/models.tsv"
