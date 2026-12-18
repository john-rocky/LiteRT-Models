#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail
export CC="${CC:-clang}" CXX="${CXX:-clang++}"
sample=$(cd "$(dirname "$0")/.." && pwd)
work="$sample/.native"
source_dir="$work/LiteRT-LM"
mkdir -p "$work"
tag=v0.19.0
commit=83ce6067f2e2a3fb697556928f93936693ded971
if [[ ! -e "$source_dir/WORKSPACE" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch "$tag" https://github.com/google-ai-edge/LiteRT-LM "$source_dir"
fi
cd "$source_dir"
if [[ -d .git ]]; then
    [[ $(git rev-parse HEAD) = "$commit" ]]
    git lfs pull --include='prebuilt/android_arm64/*,prebuilt/linux_x86_64/*'
fi
[[ $(sha256sum prebuilt/android_arm64/libwebgpu_dawn.so | cut -d' ' -f1) = bfaa7e59f07cc6b828262830832c8a9703db1b045346944c48b00af4a7290bb9 ]]
[[ -L rehearsal ]] || ln -s "$sample/native" rehearsal
bazel=(bazelisk --output_user_root="$work/bazel")
flags=(-c opt "--jobs=${BUILD_JOBS:-4}" "--local_resources=cpu=${BUILD_JOBS:-4}")
case "${1:-android}" in
    host)
        "${bazel[@]}" build "${flags[@]}" //omni:omni_runner //rehearsal:host
        mkdir -p "$work/host"
        cp -fL bazel-bin/omni/omni_runner bazel-bin/rehearsal/host prebuilt/linux_x86_64/libwebgpu_dawn.so "$work/host/"
        ;;
    android)
        : "${ANDROID_HOME:?Set ANDROID_HOME to your SDK 36 installation}"
        export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/29.0.14206865}"
        grep -q 'Pkg.Revision = 29.0.14206865' "$ANDROID_NDK_HOME/source.properties"
        "${bazel[@]}" build "${flags[@]}" --config=android_arm64 //rehearsal:libtalk_rehearsal.so
        dst="$sample/app/src/main/jniLibs/arm64-v8a"
        mkdir -p "$dst"
        cp -fL bazel-bin/rehearsal/libtalk_rehearsal.so prebuilt/android_arm64/libwebgpu_dawn.so "$dst/"
        ;;
    *) echo 'Usage: build-native.sh host|android' >&2; exit 2 ;;
esac
