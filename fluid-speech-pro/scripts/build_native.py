"""Prepare arm64 libraries and notices from authenticated release archives, then build JNI."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile
import shutil

ndk, generated, cache = map(Path, sys.argv[1:])
cache.mkdir(parents=True, exist_ok=True)
libraries = generated / "jni/arm64-v8a"
libraries.mkdir(parents=True, exist_ok=True)
notices = generated / "assets/notices"
google = "https://dl.google.com/android/maven2/com/google/ai/edge/litert"


def archive(name, url, expected):
    path = cache / name
    def digest(file):
        h = hashlib.sha256()
        with file.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    if not path.is_file() or digest(path) != expected:
        temp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if digest(temp) != expected:
            raise ValueError(f"Wrong SHA-256 for {url}")
        temp.replace(path)
    return ZipFile(path)


with archive("litert_cc_sdk.zip", "https://github.com/google-ai-edge/LiteRT/releases/download/v2.3.0/litert_cc_sdk.zip",
             "44ebb188ae1a510f233639fa499928fdaaba46436a153a2dbfbb9d87d59728d2") as sdk:
    sdk.extractall(cache)
headers = cache / "litert_cc_sdk"
config = headers / "litert/build_common/build_config.h"
config.write_text(re.sub(r"^#cmakedefine01 (\w+)", r"#define \1 0", Path(str(config) + ".in").read_text(), flags=re.M))
artifacts = [
    ("litert", "9508c6e9142646f0f2bc1fe68b3925fb470ee7ddd29114540339a04a8ab189dc", ["LiteRt"]),
    ("litert-gpu", "173a4c3813601f7e9542f4e6a49e237775e2f9ce1e0948f35407098bffb1824f", ["LiteRtClGlAccelerator"]),
    ("litert-npu-runtime-qualcomm", "55aa22e89b7decb9e2f56548188b9e8c42cc8f7a828e2ec4a17715079b313679", ["LiteRtDispatch_Qualcomm"]),
]
for name, digest, components in artifacts:
    url = f"{google}/{name}/2.3.0/{name}-2.3.0.aar"
    with archive(name + ".aar", url, digest) as aar:
        for component in components:
            lib = "lib" + component + ".so"
            (libraries / lib).write_bytes(aar.read("jni/arm64-v8a/" + lib))
        for entry in aar.namelist():
            if entry.upper().startswith(("LICENSE", "NOTICE", "THIRD_PARTY_NOTICE")):
                (notices / name).mkdir(parents=True, exist_ok=True)
                (notices / name / entry).write_bytes(aar.read(entry))

# Google's AOT runtime feature combines the common, HTP and SoC-specific groups.
release = "2.50.0.260828"
qairt_url = ("https://softwarecenter.qualcomm.com/api/download/software/sdks/"
             f"Qualcomm_AI_Runtime_Community/All/{release}/v{release}.zip")
with archive(f"qairt-{release}.zip", qairt_url,
             "a346ea0e2c8631b46d57261a4969994cd9cc34124a8355bbc7b08b2c8bd859a5") as qairt:
    root = f"qairt/{release}/"
    for directory, component in [
        ("aarch64-android", "libQnnSystem.so"),
        ("aarch64-android", "libQnnHtp.so"),
        ("aarch64-android", "libQnnHtpV81Stub.so"),
        ("hexagon-v81/unsigned", "libQnnHtpV81Skel.so"),
    ]:
        (libraries / component).write_bytes(qairt.read(root + f"lib/{directory}/{component}"))
    license_dir = notices / "qairt"
    license_dir.mkdir(exist_ok=True)
    for name in ("LICENSE.pdf", "NOTICE.txt", "QNN_NOTICE.txt"):
        (license_dir / name).write_bytes(qairt.read(root + name))

if "Pkg.Revision = 29." not in (ndk / "source.properties").read_text():
    raise ValueError("The JNI build requires NDK r29")
compiler = next((ndk / "toolchains/llvm/prebuilt").glob("*/bin/aarch64-linux-android31-clang++"))
cpp = Path(__file__).resolve().parents[1] / "app/src/main/cpp"
subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-O2", "-static-libstdc++",
                "-fvisibility=hidden", "-Wl,-z,max-page-size=16384", "-Wl,--no-undefined",
                "-I", headers, cpp / "transcribe.cc", "-L", libraries, "-lLiteRt",
                "-o", libraries / "libfluidspeech.so"], check=True)
