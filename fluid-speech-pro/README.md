# Fluid Speech Pro

A standalone Android audio-file transcriber. Open or share an audio file, check its name and duration, then tap Transcribe to see punctuated text arrive a window at a time. Tap a word for its timestamp, or enter a whole word and select a timestamped search result. The app decodes audio to memory buffers and stays on screen during a take.

## Build

Use JDK 17, Android SDK 36, Build Tools 35.0.0, Python 3 and NDK r29. Set `ANDROID_HOME` and, for a separately installed NDK, `ANDROID_NDK_HOME`. Run `./gradlew --no-daemon :app:lintDebug :app:assembleDebug` from this folder. Set `FLUID_KEYSTORE` to use an existing Android debug keystore. The native build verifies its release downloads and packages their license files alongside the app.

## Models and backends

On first launch the app fetches its preferred encoder, required mel graphs, decoder and tokenizer from a pinned Hub revision. Switching backends fetches the additional files on first use. Downloads stream to private storage and become visible after SHA-256 verification. Allow about 1.44 GB for the NPU set, 3.68 GB for GPU or 1.95 GB for CPU. The manifest in `app/src/main/assets/models.json` lists exact sizes and digests. [Pinned model card](https://huggingface.co/litert-community/fluid-speech-pro/tree/fc892fca888fd693e4665655d4c0867a06c02295)

Auto selects the seven-signature SM8850 AOT encoder on that SoC, then tries GPU (f16, fp16 precision), then CPU (i8, eight threads). Explicit backend selections report failure directly. Mel and TDT run on CPU. The native bridge checks accelerator coverage after compiling each encoder. The AOT build uses Google’s LiteRT 2.3.0 Qualcomm dispatch and Qualcomm’s V81 AOT runtime files. The build script lists the artifacts and retains their notices. [Google’s AOT runtime packaging example](https://github.com/google-ai-edge/LiteRT-samples/blob/main/samples/litert/image_segmentation/kotlin_npu/android/litert_npu_runtime_libraries/fetch_qualcomm_library.sh)

The window is 479,840 mono samples at 16 kHz. A final window under 320 samples contributes to audio duration and has no tokens. CPU/GPU use the 10, 20 and 30 second buckets. NPU adds 5, 7.5, 15 and 25 second graphs. The decoder resets for each window and keeps repeated IDs. Raw frame numbers use the runner’s 375-frame stride. Word timestamps use the actual sample offset of the window plus the first piece’s frame times 1,280 samples.

## Take mode

With the model set prepared, leave media volume at zero, disable touch sounds, and turn on airplane mode for the offline recording. Place the WAV in the app’s private files directory and start the take.

```sh
adb shell am start -n com.fluidspeech.demo/.MainActivity --es input fixtures/chapter.wav --ez autostart true --es backend cpu --es take chapter-cpu --ez silent_play true --es query Holmes
adb shell am start -n com.fluidspeech.demo/.MainActivity --es query Holmes
```

`backend` accepts `auto`, `npu`, `gpu` or `cpu`. The query also works as an extra on the first command. Under `files/`, `take.json` records the completed take and `transcript.txt` contains its UTF-8 text. The `FluidSpeech` logcat tag emits numbered chunks of both, followed by a completion line. Elapsed time includes graph creation and streaming decode after model acquisition. The stage timers measure mel, encoder and TDT work. Word records contain UTF-16 start, exclusive end and start sample.

The JNI bridge derives from the shipped native runner with streaming PCM input and per-window results. The host driver in `host/Parity.java` invokes the same Kotlin and JNI entry points with 16 kHz mono PCM16 WAV files. The Android picker also accepts audio tracks supported by the device’s extractor and codec, with channel averaging and streaming resampling.

Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra. Model attribution and CC BY 4.0 terms are in the APK assets.

The build fetches the public Qualcomm AI Runtime Community SDK 2.50.0.260828, verifies its archive digest, and extracts the Android HTP host, system library, V81 stub and DSP skeleton. QAIRT’s AI Stack License §1(iv) permits distribution of its object code incorporated into an application, subject to its conditions. The APK carries the original Qualcomm license and notices. Google’s dispatch library is Apache-2.0 and its notices are also included. [Qualcomm SDK archive and license](https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.50.0.260828/v2.50.0.260828.zip) · [Google Maven POM](https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert-npu-runtime-qualcomm/2.3.0/litert-npu-runtime-qualcomm-2.3.0.pom)

## Reading and recording

Omit `autostart` on an input intent to open the ready screen. Explicit query-only intents can reopen the last saved take. The transcribed counter rolls forward on completed windows, with an equally large elapsed clock underneath. The timeline counts timestamped words in equal intervals of the source recording. The denominator comes from media metadata while running and the decoded sample count at completion. If the input has no duration metadata the counter shows the completed duration until the final count is available.

The result chip uses the measured speed ratio and actual backend. Search opens at completion. The take query types one character every 80 ms and selects its first timestamp chip. You can also tap any timestamp chip or transcript word. The settings icon holds the backend choices and the next recording action.

With `silent_play=true`, a monotonic clock advances the highlighted sentence over the WAV’s actual duration. Logcat records `PLAY_START <epoch_ms> <absolute_wav_path>` at sample zero, then `PLAY_SEEK <epoch_ms> <sample_at_16_kHz> <absolute_wav_path>` on a jump. Align the WAV to the first event and cut to the specified sample at each seek. The phone's system status bar supplies the airplane icon.

Run `./gradlew --no-daemon :app:testDebugUnitTest` for the Robolectric native-graphics screen captures and interaction checks. Set `FLUID_RENDER_DIR` to the desired PNG destination. The replay fixture comes from actual CPU transcription of the public-domain LibriVox recording *The Five Orange Pips, Part 1*, read by Ruth Golding, repeated as one continuous hour-long WAV. The working snapshot and result use host CPU measurements. Only the test harness supplies the system-bar chrome. [Original recording](https://archive.org/details/adventures_sherlock_holmes_rg_librivox)
