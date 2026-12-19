#!/usr/bin/env bash
# Install the app first (debug or release). Set ANDROID_SERIAL when several devices are connected.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s <folder>\n' "$0" >&2
    exit 2
fi

package=com.t0gamma
name=t0-gamma-fp32.tflite
expected=1022984064
source_file="$1/$name"
if [[ ! -f "$source_file" ]]; then
    printf 'Missing source file: %s\n' "$source_file" >&2
    exit 1
fi
size="$(wc -c < "$source_file" | tr -d '[:space:]')"
if [[ "$size" != "$expected" ]]; then
    printf '%s is %s bytes, expected %s\n' "$source_file" "$size" "$expected" >&2
    exit 1
fi
if ! installed="$(adb shell pm path "$package")" || [[ "$installed" != package:* ]]; then
    printf 'Install the app (%s) first.\n' "$package" >&2
    exit 1
fi

folder="/sdcard/Android/data/$package/files"
target="$folder/$name"

# Let Android create the app-owned directory on first launch.
if ! adb shell ls -d "$folder" >/dev/null 2>&1; then
    adb shell am start -n "$package/.MainActivity"
    deadline=$((SECONDS + 30))
    until adb shell ls -d "$folder" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            printf 'The app did not create %s. Check external storage.\n' "$folder" >&2
            exit 1
        fi
        sleep 1
    done
fi

# Until the push succeeds, device shell commands may only name the parent folder.
listing="$(adb shell ls -l "$folder" | tr -d '\r')"
while read -r mode _ _ _ _ date _ entry; do
    [[ "$mode" == d* ]] || continue
    # A month name and day take one more field than Android's numeric date.
    if [[ "$date" == [[:alpha:]]* ]]; then
        entry="${entry#* }"
    fi
    if [[ "$entry" == "$name" ]]; then
        printf 'Cannot install: %s is a directory.\n' "$target" >&2
        exit 1
    fi
done <<< "$listing"

adb push "$source_file" "$target"
bytes="$(adb shell stat -c %s "$target" | tr -d '\r')"
if ! adb shell test -f "$target"; then
    printf 'Installation failed: %s is not a regular file.\n' "$target" >&2
    exit 1
fi
if [[ "$bytes" != "$expected" ]]; then
    printf '%s is %s bytes, expected %s\n' "$target" "$bytes" "$expected" >&2
    adb shell rm -f "$target" || printf 'Could not remove %s.\n' "$target" >&2
    exit 1
fi
printf 'Installed %s (%s bytes).\n' "$target" "$expected"
