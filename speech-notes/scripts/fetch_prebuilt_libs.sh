#!/usr/bin/env bash
set -euo pipefail

readonly upstream_commit=163222b0a76d2e80f959c1fc1f1918420e3b1e4d
readonly upstream_url="https://raw.githubusercontent.com/google-ai-edge/litert-samples/$upstream_commit/samples/litert/speech_recognition/AndroidApp/app/src/main/cpp/lib"
app_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

sha256() {
  local digest
  digest=$(shasum -a 256 < "$1") || return
  printf '%s\n' "${digest%% *}"
}

fetch_archive() (
  abi=$1
  expected=$2
  archive="$app_dir/app/src/main/cpp/lib/$abi/libtokenizers_c.a"

  if [[ -f "$archive" && "$(sha256 "$archive")" == "$expected" ]]; then
    printf 'Already verified: %s\n' "$abi/libtokenizers_c.a"
    exit 0
  fi

  mkdir -p "$(dirname "$archive")"
  rm -f -- "$archive"

  # Verify the download before placing it where the build looks for it.
  temporary=$(mktemp "$archive.XXXXXX")
  trap 'rm -f -- "$temporary"' EXIT
  curl -fL --output "$temporary" "$upstream_url/$abi/libtokenizers_c.a"
  actual=$(sha256 "$temporary")
  if [[ "$actual" != "$expected" ]]; then
    printf 'SHA-256 mismatch for %s: expected %s, got %s\n' "$abi/libtokenizers_c.a" "$expected" "$actual" >&2
    exit 1
  fi
  chmod 644 "$temporary"
  mv -f -- "$temporary" "$archive"
)

fetch_archive arm64-v8a 730c3f13dadfbcdb2928214d160978c6c60e37d7956fd68106f40248567208b6
fetch_archive x86_64 866a8aee6bcbbdc4000595926e41dcf6f929ae4cd8dfb6d6cbf2c214114900e7
