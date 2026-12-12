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
