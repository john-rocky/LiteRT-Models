#!/bin/bash
# Fetches the model (1.7 GB) into the app's assets and checks it.
set -euo pipefail
cd "$(dirname "$0")"
NAME=Ternary-Bonsai-2-2B_int2_gpu.litertlm
SHA=f31197d6f10129c343b9dc04140c9c671de0afc871ca258b52d43313e53a00a6
TO=app/src/main/assets/models
mkdir -p "$TO"
valid() {
    local got
    if command -v sha256sum > /dev/null; then
        got=$(sha256sum "$1") || return 1
    else
        got=$(shasum -a 256 "$1") || return 1
    fi
    [ "${got%% *}" = "$SHA" ]
}

if [ -f "$TO/$NAME" ] && ! valid "$TO/$NAME"; then
    rm -f "$TO/$NAME"
fi
if [ ! -f "$TO/$NAME" ]; then
    curl -fL --retry 3 -C - -o "$TO/$NAME.part" "https://huggingface.co/litert-community/Ternary-Bonsai-2-2B/resolve/593e7fd356334a7ed892adf21c81aeab4d4b7f96/$NAME"
    if ! valid "$TO/$NAME.part"; then
        rm -f "$TO/$NAME.part"
        echo "The downloaded model failed its checksum. Run this again to retry." >&2
        exit 1
    fi
    mv "$TO/$NAME.part" "$TO/$NAME"
fi
echo "The model is in place."
