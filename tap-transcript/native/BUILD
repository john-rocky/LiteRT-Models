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

cc_library(
    name = "transcriber",
    srcs = ["transcriber.cc"],
    hdrs = ["transcriber.h"],
    deps = [
        "//omni:omni_engine",
        "//omni/base:io_types",
        "//omni/speech2text:whisper",
        "//runtime/executor:default_static_gpu_accelerator",
        "//runtime/proto:speech2text_session_config_cc_proto",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)
cc_binary(name = "host", srcs = ["host.cc"], deps = [":transcriber"])
cc_binary(
    name = "libtalk_rehearsal.so",
    srcs = ["jni.cc"],
    deps = [":transcriber"] + select({
        "@bazel_tools//src/conditions:linux_x86_64": ["@bazel_tools//tools/jdk:jni"],
        "//conditions:default": [],
    }),
    linkshared = True,
    linkstatic = True,
    linkopts = ["-Wl,-soname,libtalk_rehearsal.so", "-Wl,-z,max-page-size=16384"],
)
