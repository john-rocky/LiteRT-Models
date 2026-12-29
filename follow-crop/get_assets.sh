#!/bin/bash
# Fetches what the app carries besides its code: the tracker's model, the cat video and the open-source notices.
set -euo pipefail
cd "$(dirname "$0")"
TO=app/src/main/assets
RELEASE=https://github.com/john-rocky/LiteRT-Models/releases/download/follow-crop-0.1
mkdir -p "$TO"

get() { # NAME SHA256 URL
  [ -f "$TO/$1" ] || { curl -fL --retry 3 -o "$TO/$1.part" "$3"; mv "$TO/$1.part" "$TO/$1"; }
  if command -v sha256sum > /dev/null; then GOT=$(sha256sum "$TO/$1"); else GOT=$(shasum -a 256 "$TO/$1"); fi
  [ "${GOT%% *}" = "$2" ] || { echo "$1 is not the expected file. Delete $TO/$1 and run this again."; exit 1; }
}

get edgetam_S512_m2_fp16.task 7db57811cc546e85f6437bf84f99b32ed9d01da563e202fd9148124246aa8c5e \
  https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM/resolve/c9daf43c6af40a0670c414c0173218f5c67d0ab5/edgetam_S512_m2_fp16.task
get cat.mp4 462e6d4e175b2ce244454ea52e53a57082afcdb691ecb468dffff69ae53112b9 "$RELEASE/cat.mp4"
get notices.txt d9a1b3bcb27623a785fdf3db19608ae61447101b45326d37843a518b67aff75a "$RELEASE/notices.txt"
echo "The files are in place."
