# Verbatim Notes

Record up to 5 minutes of English speech and see a transcript in verbatim mode. The app highlights uh, um, er, erm, hmm and words repeated back to back in yellow. The Android sample runs a LiteRT-LM conversion of Cohere Transcribe 2 locally on the phone's CPU. The model accepts up to 30 seconds at a time. While more than 30 seconds remain, the app checks 0.2-second windows starting 20.0 to 29.7 seconds into the remaining audio, in 0.1-second steps, and cuts at the middle of the quietest one. It transcribes the rest as the last piece and joins the text with spaces. Tap Record, speak, then tap Stop. Capture ends automatically at 5 minutes. Tap **Pick a WAV**, **Example 1** or **Example 2** to transcribe a file without playing it or using the microphone.

**Device verification** — On a Galaxy S26 (SM-S942Q, Android 16), a debug build of this sample transcribed the synthetic Example 1 audio on the CPU. The file was copied into the app and the run was started from adb as "How it works" shows, but without `fake_record`. The app cut the audio at the same five points as the Linux comparison below (22.2, 44.5, 66.4, 86.7 and 108.4 seconds), and the text of each of the six pieces matched the Linux `omni_runner` text exactly. The APK of the verbatim-notes-0.1 release, installed on a Snapdragon Galaxy S26 (SM-S942Q, Android 16), downloaded its model itself and transcribed Example 2 on the CPU.

On Linux x86-64, the app's C++ wrapper and LiteRT-LM v0.19.0's `omni_runner`, both built by `scripts/build-native.sh host`, wrote byte-identical text for the six pieces the app cuts from Example 1 and for Example 2 (`scripts/compare.py`).

## Build and install

The build was tested on a Linux x86-64 host with OpenJDK 17, Android SDK Platform 36, SDK Build Tools 35.0.0 and 36.0.0, Android NDK 29.0.14206865, Android SDK Platform Tools, Git LFS, Bazelisk, Clang and LLD installed. For device installation, put `adb` on your `PATH`. Set `ANDROID_HOME` to the SDK root and `JAVA_HOME` to JDK 17. Connect the phone with USB debugging enabled, run `adb devices`, and set `ANDROID_SERIAL` to the phone's listed serial. Run from this directory.

```sh
./scripts/build-native.sh android
./gradlew --no-daemon :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
adb -s "$ANDROID_SERIAL" install -r app/build/outputs/apk/debug/app-debug.apk
```

The native build uses Bazel 7.6.1. If `.native/LiteRT-LM/WORKSPACE` is missing, the script clones LiteRT-LM v0.19.0 into `.native/LiteRT-LM`. Bazel stores its build data under `.native/bazel`, which took about 10 GiB after one Android build and one host build. The debug key lives in `.native/debug.keystore`. The APK supports arm64-v8a phones running Android 12 (API 31) or later. A debug-signed APK of this build is attached to the [verbatim-notes-0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/verbatim-notes-0.1).

On first launch, leave the app open while it downloads 2,150,788,112 bytes. It verifies SHA-256 `dd5d4069a98165ddab85e21b7fc9fb21e6359b7c540c1f12f082c6e2315d9fe6` before installing the file. Leave additional storage free for the engine's cache. Once the app holds a valid copy of the model, it works offline; each new app process verifies that copy and downloads a replacement if needed. Only microphone recording requests audio permission. [Model repository at the pinned revision](https://huggingface.co/litert-community/cohere-transcribe-2.0/tree/76358748ab497b6a4993d9c65cda3b18f442083d)

### Nano build

Add `-PtranscribeModel=nano` to the Gradle command to build the app for [Cohere Transcribe 2 Nano](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano/tree/f5426b1e94ab3f4db66fda8fcbe473b39b5b6e4a), a 451,279,680-byte file (SHA-256 `728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299`). This build installs as its own app, `com.talkrehearsal.demo.nano`, next to the default one. A debug-signed APK of it is attached to the [verbatim-notes-nano-0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/verbatim-notes-nano-0.1) for arm64 phones on Android 12 or later; on first launch it downloads the model as described above. With the nano build, the commands under How it works take `com.talkrehearsal.demo.nano` after `run-as` and `com.talkrehearsal.demo.nano/com.talkrehearsal.demo.MainActivity` after `am start -n`.

```sh
./gradlew --no-daemon -PtranscribeModel=nano :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

On a Galaxy S26 (SM-S942Q) with airplane mode on, the release APK transcribed a 108-second public-domain [LibriVox recording](https://archive.org/details/idle_thoughts_librivox) (chapter 3, 3:36.1 to 5:24.1, as 16 kHz mono) on the CPU in 11.7 to 11.9 s per run, in five runs with the model already loaded (2026-12-15). Each run started only when Android reported no thermal throttling, every CPU cluster's frequency ceiling was at its hardware maximum, and the battery was at or below 30.0 °C. The app cut it into five pieces, and in every run the whole text matched the source model's output in Transformers (float32, greedy, English) exactly.

On a Pixel 8a with airplane mode on, the same APK transcribed the same recording, in five runs with the model already loaded and the same start conditions (2026-12-15). The model file was copied into the app instead of downloaded. In every run the whole text matched the source model's output.

## When it does not work

The app uses the CPU backend. The converted model's card reports that the LiteRT-LM v0.19.0 command-line runner failed to compile this bundle with the GPU backend in all four attempts on a Pixel 8a. This bundle transcribes English and uses a 30-second window. For the picker, supply a 16 kHz mono 16-bit PCM WAV of up to 5 minutes. A word that runs across a cut can be lost or split. A failed download can be retried with the record button. [Model limitations](https://huggingface.co/litert-community/cohere-transcribe-2.0/blob/76358748ab497b6a4993d9c65cda3b18f442083d/README.md)

## Example audio

Example 1 is a made-up 2-minute team stand-up: four synthetic [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) voices (af_heart, am_michael, bf_emma, bm_george; Apache-2.0) reading a script, `app/src/main/assets/examples/standup_synth.txt`. The uh, um and repeats were scripted.

Example 2 is a 12-second scripted clip read by Kokoro-82M's synthetic af_heart voice (Apache-2.0). The uh, um and repeats were scripted.

## How it works

The microphone supplies 16 kHz PCM. Both WAV input and microphone samples convert signed 16-bit values to floats by dividing by 32,768. The native wrapper creates a CPU `OmniEngine` for `whisper`, with four threads and a cache under the app’s files directory. The LiteRT-LM runtime reads the English verbatim-mode decoder prompt from the model bundle. The wrapper opens a new session for each piece. Like the LiteRT-LM v0.19.0 runner, it sends 16 kHz mono samples in blocks of up to one second. It signals the end of input, processes the session and flushes it. It joins the confirmed text from processing and the final flush with spaces. The APK packages `libwebgpu_dawn.so` next to the native transcription library. [LiteRT-LM v0.19.0 runner](https://github.com/google-ai-edge/LiteRT-LM/blob/v0.19.0/omni/omni_runner.cc)

Kotlin matches whole words in the returned text, ignoring case. Each uh, um, er, erm and hmm adds one. When a word outside that list repeats back to back, the app highlights every copy and adds one for each copy after the first. For example, “go go go” highlights all three words and counts two. A comma can sit between the copies, but a sentence end (. ! ? ; :) cannot: “for you. You never” counts nothing. The chip shows the total.

For unattended takes, open the debug app and wait for **Ready to record**. Use a nonempty 16 kHz mono 16-bit PCM WAV of up to 5 minutes. From the directory on your computer that holds it as `example.wav`, run the commands below to copy it into the app's private `files/` directory and start transcription:

```sh
adb -s "$ANDROID_SERIAL" shell -T run-as com.talkrehearsal.demo dd of=files/example.wav < example.wav
adb -s "$ANDROID_SERIAL" shell am start -n com.talkrehearsal.demo/.MainActivity \
    --es input example.wav --ez autostart true --ez fake_record true
```

Add `--ez hide_timing true` to keep second counts off the screen, for screen recordings. With `fake_record`, the app uses the WAV to animate the waveform and recording ring in real time, then transcribes when the file ends or you tap Stop. Omit `fake_record` for direct transcription. After each successful take, the app atomically replaces `take.json` in its private files directory and sends the same JSON, with the transcript and metrics, to Android's info log under the tag `TalkRehearsal`. Durations use the sample count and a monotonic clock. Engine load time is zero when reusing an already-loaded engine in the same process.

To compare the shared C++ wrapper on Linux, run `./scripts/build-native.sh host` on Linux x86-64. With Python 3.9 or later, run `python3 scripts/compare.py MODEL OUTPUT_DIR WAV [WAV ...]`. Choose a writable location for `OUTPUT_DIR`. The script creates the directory if needed and saves both transcripts and both executable logs there for each WAV that reaches the byte comparison. Use the path to `cohere-transcribe-2.0_int8.litertlm` as `MODEL` and nonempty 16 kHz mono 16-bit PCM WAVs of up to 30 seconds each, each with a different file name stem. The script compares each transcript pair byte for byte and stops at the first mismatch, naming both transcript files.
