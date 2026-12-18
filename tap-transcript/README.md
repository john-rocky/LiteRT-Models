# Tap Transcript

Tap Transcript turns English speech into text on your Android phone. Tap a timed word in the transcript and the recording plays from that word.

## Try it

1. Download `tap-transcript-0.1-debug.apk` from the [tap-transcript-0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/tap-transcript-0.1). It needs an arm64 phone with Android 12 or newer.
2. On the phone, turn on **USB debugging** in **Developer options**. If Developer options are hidden, tap **Build number** in **About phone** until the phone turns them on. Connect the phone by USB, run `adb devices` on the computer and tap **Allow** on the phone's prompt (adb comes with [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools); put its folder on your PATH). Then run this in the folder that holds the APK:
   ```sh
   adb install tap-transcript-0.1-debug.apk
   ```
3. Open the app while online. On first launch it downloads two files, 451 MB and 151 MB, from the [model page](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano) and checks their SHA-256. The two files need about 602 MB of free space, plus room for the engine cache. Wait until the app shows **Ready** before you record. From then on, it works in airplane mode.
4. Tap **Record**, speak English and tap **Stop**. Or tap **Choose WAV** and pick a 16 kHz mono 16-bit PCM WAV. Either can be up to 5 minutes long.
5. When the transcript appears, tap a timed word. Playback starts from that word, and the highlight follows playback. Gray words have no usable time.

Audio stays on the device. The app removes its temporary playback WAV when you replace the recording or close the activity.

**Device verification** — On a Pixel 8a in airplane mode (2026-12-18), the APK in the release (same SHA-256) ran with both model files copied into the app before launch. It transcribed a 122 s English recording of four synthetic voices ([Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)) in six pieces and timed all 311 words. Three debug seeks, to words near the start, the middle and the end, each left the player at that word's start time. On the first 20 s of the same recording, two finger taps each started playback at the tapped word's start.

A second run on the same phone began with a fresh install of the same APK. The phone had no network of its own, so it reached the internet through a computer over USB. On first launch, the app downloaded both files from the model page and showed **Ready**. After a restart in airplane mode, the same recording, picked with **Choose WAV**, came back with all 311 words timed. A finger tap on a word then moved the player to that word's start time.

The app showed its message on screen for each of these cases: a missing speech model, a missing aligner, an aligner with one bit flipped, a silent WAV, a file that cannot be decoded, and a denied microphone permission.

A microphone recording of speech was not tried; the only microphone test, a 9 s recording without speech, gave "No speech detected".

## Model files

The APK does not include these files. The app downloads them over HTTPS into its private storage and checks the byte count and SHA-256 of each download before it keeps it.

| File | Bytes | SHA-256 |
|---|---:|---|
| `cohere-transcribe-2.0-nano_int8.litertlm` | 451,279,680 | `728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299` |
| `aligner-int8.tflite` | 150,848,176 | `f7f61535a90d932939cbc58c8c8ee3b96399aef18dc2c26cee491eb5c38762a4` |

The speech model supplies the words, and the aligner gives them times. Both come from Cohere Labs' [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). Leave room for both files, LiteRT-LM's cache and the recording. If a file is missing, or the aligner fails its check, the app says so and shows **Retry**. It discards a bad aligner, so connect and tap **Retry** to fetch it again.

## Build and install

Run these commands from this folder with network access. Use JDK 17, Android SDK 36 and NDK 29.0.14206865, and set `JAVA_HOME` and `ANDROID_HOME`. The native build on Linux also needs Git LFS, Bazelisk, Clang, LLD and Python 3. Connect the phone with USB debugging enabled, run `adb devices`, and set `ANDROID_SERIAL` to the phone's listed serial.

```sh
./scripts/build-native.sh android
./gradlew --no-daemon :app:testDebugUnitTest :app:assembleDebug
adb -s "$ANDROID_SERIAL" install -r app/build/outputs/apk/debug/app-debug.apk
```

The script builds the JNI bridge against [LiteRT-LM v0.19.0](https://github.com/google-ai-edge/LiteRT-LM/tree/v0.19.0) and checks the Dawn library from that release. It puts `libtalk_rehearsal.so` and `libwebgpu_dawn.so` in `app/src/main/jniLibs/arm64-v8a/`. For a Windows Gradle build, copy those two files there first and use `gradlew.bat`. Gradle supplies LiteRT 2.2.0, and the wrapper uses Gradle 8.13. Unit tests alone need no native build.

The aligner's download address is set at build time by `ALIGNER_URL` in `gradle.properties`. By default it points to `aligner-int8.tflite` on the [model page](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano). To use another HTTPS address, change it there or pass `-PALIGNER_URL=...` to Gradle, and set `ALIGNER_SHA256` to the trusted SHA-256 of that file. The expected size is fixed in `app/build.gradle.kts`. To test the download, launch a fresh install online and wait for **Ready**. If the check fails, look at the file and the address. Keep the model files out of the source tree and the APK.

## Debug intents

The APK on the release page is a debug build. Debug builds accept two adb intents, one that transcribes a WAV and one that seeks to a word, and write JSON reports to the app's private files. Release builds have neither.

To set up without the download, set `ANDROID_SERIAL` to the phone and open a POSIX shell in a folder that holds the two model files and a spoken `example.wav`. After installing and before the first launch, run:

```sh
pkg=com.litertmodels.taptranscript
activity="$pkg/com.talkrehearsal.demo.MainActivity"
adb -s "$ANDROID_SERIAL" shell run-as "$pkg" mkdir -p files
for f in cohere-transcribe-2.0-nano_int8.litertlm aligner-int8.tflite example.wav; do
    adb -s "$ANDROID_SERIAL" shell -T run-as "$pkg" dd "of=files/$f" < "$f"
done
adb -s "$ANDROID_SERIAL" shell am start -n "$activity" --es input example.wav
```

Wait for the transcript and keep the activity open. Print the report. If the third word is timed, seek to it without starting playback, then print the seek report:

```sh
adb -s "$ANDROID_SERIAL" shell run-as "$pkg" cat files/last_run.json
adb -s "$ANDROID_SERIAL" shell am start -n "$activity" --ei word 2
# Wait for the seek to finish.
adb -s "$ANDROID_SERIAL" shell run-as "$pkg" cat files/last_tap.json
```

`last_run.json` holds the text, word times in seconds, cut points and diagnostics. `last_tap.json` holds the zero-based word index, text, source, requested time and player position. A finger tap, unlike the seek intent, starts playback.

## How timing works

The speech model returns text without word times. The aligner step runs `aligner-int8.tflite` on normalized log-mel features of the audio. A CTC search over the transcript's tokens then gives a start and an end to each word it can place. The app runs the speech model with LiteRT-LM v0.19.0 and the aligner with LiteRT 2.2.0, both on the CPU.

Each accepts up to 30 s of audio. The app cuts longer audio near quiet points 20 to 30 s apart and adds each piece's start to its word times. A cut can split a word, and a wrong word in the transcript can get a misleading time. Times are estimates. For the details, see the [Word timing](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano#word-timing) section of the model page and its [`word-timing/`](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano/tree/main/word-timing) folder.

## Licenses

The sample and the Gradle wrapper use Apache-2.0. The code adapted from [Verbatim Notes](../verbatim-notes/) keeps its [MIT notice](../LICENSE). The models and tokenizer use Apache-2.0. LiteRT and LiteRT-LM use Apache-2.0. See the [Dawn license](LICENSES/Dawn.txt) for the native dependency.

The test data comes from the [LibriSpeech ASR corpus and creator credits](https://www.openslr.org/12/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [validation subset](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) supplied clips 1272-128104-0000 through 0009. The tests use a short PCM excerpt, its mel features and derived text, token scores and timings.
