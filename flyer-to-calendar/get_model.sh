#!/bin/bash
# Fetches the model (1.7 GB) into the app's assets and checks it.
set -euo pipefail
cd "$(dirname "$0")"
NAME=Ternary-Bonsai-2-2B_int2_gpu.litertlm
SHA=f31197d6f10129c343b9dc04140c9c671de0afc871ca258b52d43313e53a00a6
TO=app/src/main/assets/models
mkdir -p "$TO"
[ -f "$TO/$NAME" ] || curl -fL --retry 3 -C - -o "$TO/$NAME.part" "https://huggingface.co/litert-community/Ternary-Bonsai-2-2B/resolve/593e7fd356334a7ed892adf21c81aeab4d4b7f96/$NAME"
[ ! -f "$TO/$NAME.part" ] || mv "$TO/$NAME.part" "$TO/$NAME"
if command -v sha256sum > /dev/null; then GOT=$(sha256sum "$TO/$NAME"); else GOT=$(shasum -a 256 "$TO/$NAME"); fi
[ "${GOT%% *}" = "$SHA" ] || { echo "The file is not the expected one. Delete $TO/$NAME and run this again."; exit 1; }
echo "The model is in place."
