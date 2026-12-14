# ASR LiteRT-LM — speech to text on Android with four LiteRT-LM bundles

Hold the button, speak for up to 30 s, and the app writes what you said. On the CPU of a Galaxy S26
(4 threads), Qwen3-ASR-1.7B turned a 6.4 s English clip (one of the app's earlier clips, see [Galaxy S26 numbers](#galaxy-s26-numbers)) into text in 2.49 s (2026-10-09), its 15 s-window
file Qwen3-ASR-1.7B-15s in 1.79 s (2026-10-14) and Fun-ASR-Nano-2512 in 1.19 s. The app runs four
LiteRT-LM `.litertlm` bundles of three speech recognition models through one code path: pick a model,
then talk or play one of three bundled clips. Everything runs on the phone; the app asks for the
microphone and nothing else (no network permission).

## Models

| Model | Hugging Face | File | Size | License | Languages |
|---|---|---|---|---|---|
| Qwen3-ASR-1.7B | [litert-community/Qwen3-ASR-1.7B](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) | `Qwen3-ASR-1.7B.litertlm` | 2,693,064,192 B | Apache-2.0 | 30 languages (the card scores English, Mandarin, Japanese) |
| Qwen3-ASR-1.7B-15s | [litert-community/Qwen3-ASR-1.7B](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) | `Qwen3-ASR-1.7B-15s.litertlm` | 2,701,438,880 B | Apache-2.0 | the same as Qwen3-ASR-1.7B |
| Fun-ASR-Nano-2512 | [litert-community/Fun-ASR-Nano-2512](https://huggingface.co/litert-community/Fun-ASR-Nano-2512) | `Fun-ASR-Nano-2512.litertlm` | 1,255,948,288 B | Apache-2.0 | Chinese, English, Japanese |
| Confucius4-R2T2 | [mlboydaisuke/Confucius4-R2T2-LiteRT](https://huggingface.co/mlboydaisuke/Confucius4-R2T2-LiteRT) | `Confucius4-R2T2.litertlm` | 2,693,064,192 B | [NetEase Youdao Model Use License Agreement](https://huggingface.co/mlboydaisuke/Confucius4-R2T2-LiteRT/blob/main/MODEL_LICENSE) | Chinese, English; a fine-tune of Qwen3-ASR-1.7B |

Each file holds the audio encoder, the language model, the tokenizer and the prompt template. The two
Qwen3-ASR-1.7B files hold the same weights; `Qwen3-ASR-1.7B-15s.litertlm` encodes audio in 15 s windows
instead of one 30 s window (see [Microphone](#microphone)). Read
the Confucius4-R2T2 agreement before you use that file: it has user-count and revenue thresholds
(clause 2.2) and limits on using the model to improve other models (clause 3.4).

Since 2026-10-30, `Fun-ASR-Nano-2512.litertlm` on the Hub keeps its weights in TFLiteWeights sections at the end of the file (LiteRT's external weights) instead of inside the model graphs. The app's runtime, `litertlm-android` 0.17.1, loads this file: on a Pixel 11 Pro (Android 17, 2026-11-03) the app's earlier clips (see [Galaxy S26 numbers](#galaxy-s26-numbers)) gave the same text as the Mac CPU, apart from one clip's punctuation and letter case, with the language model on the CPU and on the GPU. The Galaxy S26 numbers in this README were measured with the earlier file (1,255,894,736 B, the same weights inside the graphs), which stays at revision [`a5ab745`](https://huggingface.co/litert-community/Fun-ASR-Nano-2512/tree/a5ab745). Do not move `litertlmVersion` to 0.18.0 or 0.18.1 with this file: the model card reports that the Android GPU engine of those two builds crashes on files with external weights ([LiteRT-LM #3986](https://github.com/google-ai-edge/LiteRT-LM/issues/3986)).

## Run it in 5 lines

From this directory, with the phone connected over adb:

```bash
hf download litert-community/Qwen3-ASR-1.7B Qwen3-ASR-1.7B.litertlm Qwen3-ASR-1.7B-15s.litertlm --local-dir bundles
hf download litert-community/Fun-ASR-Nano-2512 Fun-ASR-Nano-2512.litertlm --local-dir bundles
hf download mlboydaisuke/Confucius4-R2T2-LiteRT Confucius4-R2T2.litertlm --local-dir bundles
./gradlew :app:installDebug && adb shell am start -n com.asrlitertlm/.MainActivity
adb push bundles/*.litertlm /sdcard/Android/data/com.asrlitertlm/files/
```

Reopen the app, tap a model in the picker and hold **Hold to talk**. The first launch creates the
folder the push writes to. One bundle is enough; the picker marks the others `missing`.

- Storage: the four files take 9.3 GB. The first load of each file writes a runtime cache into the
  app's cache directory: 3.0 GB for each Qwen3-ASR file, 1.5 GB for Fun-ASR.
- Run `adb shell touch /sdcard/Android/data/com.asrlitertlm/files/*.litertlm` after the push. adb push
  writes whole-second modification times, and with those a later launch can miss the runtime cache
  and write it again ([LiteRT-LM #3772](https://github.com/google-ai-edge/LiteRT-LM/issues/3772)).

## Galaxy S26 numbers

Galaxy S26 (SM-S942Q, Android 16), `litertlm-android` 0.17.1, language model and audio encoder on the
CPU with 4 threads, 2026-10-09 (the Qwen3-ASR-1.7B-15s rows 2026-10-14). "Transcribe" is the wall
time of `sendMessage()`, from sending the clip to the full answer; RTF is that time over the clip's
length. The numbers in this section were measured on the app's earlier clips: FLEURS test sentence 1698 read
in Mandarin, English and Japanese (CC BY 4.0, no longer in the app).

| Model | zh, 9.7 s | en, 6.4 s | ja, 11.0 s | Microphone, 9 s | CPU limit at the start (big / prime cores) |
|---|---|---|---|---|---|
| Qwen3-ASR-1.7B | 2.38 s, RTF 0.25 | 2.49 s, RTF 0.39 | 3.56 s, RTF 0.32 | 2.97 s, CER 0 | 3.51 / 4.19 GHz |
| Qwen3-ASR-1.7B-15s | 2.32 s, RTF 0.24 | 1.79 s, RTF 0.28 | 2.62 s, RTF 0.24 | 2.22 s, CER 0 | 3.63 / 4.74 GHz (no limit) |
| Confucius4-R2T2 | 3.48 s, RTF 0.36 | 2.59 s, RTF 0.40 | 3.54 s, RTF 0.32 | 3.17 s, CER 0 | 3.63 / 4.74 GHz (no limit) |
| Fun-ASR-Nano-2512 | 1.95 s, RTF 0.20 | 1.19 s, RTF 0.19 | 1.83 s, RTF 0.17 | 1.44 s, CER 0 | 3.63 / 4.74 GHz (no limit) |

| Model | Engine load, first (writes the cache) | Engine load, cache in place | Runtime cache | Peak resident memory, first load |
|---|---|---|---|---|
| Qwen3-ASR-1.7B | 7.35 s | 0.72 s | 3.0 GB | 5.6 GB |
| Qwen3-ASR-1.7B-15s | 4.38 s | 1.06 s | 3.0 GB | 5.3 GB |
| Confucius4-R2T2 | 4.27 s | 1.33 s | 3.0 GB | 5.7 GB |
| Fun-ASR-Nano-2512 | 1.39 s | 1.13 s | 1.5 GB | 3.5 GB |

- Every clip's text equals the Mac CPU answer of the same file (LiteRT-LM 0.17.1, Python) after
  removing punctuation and spaces. The four files write the same sentences for these clips.
- The last column is the CPU limit at the start of the run (the maximum is 3.63 / 4.74 GHz; a warm phone
  lowers it). The Confucius4-R2T2 and Fun-ASR rows are a second run of the check on the same day with no
  limit (Confucius4-R2T2 at thermal status 0, Fun-ASR at status 1, each file pushed alone). The first run,
  with the limit lowered by heat, gave Confucius4-R2T2 4.03 / 3.06 / 3.83 s at 2.75 / 2.67 GHz and
  Fun-ASR 1.26 / 1.60 / 2.29 s at 2.23 / 2.23 GHz. Confucius4-R2T2 has the same architecture and file
  size as Qwen3-ASR-1.7B. In a run that started at the maximum, Qwen3-ASR-1.7B took 2.13 / 2.14 / 3.19 s
  for the three clips. The Qwen3-ASR-1.7B-15s row is one run at the maximum (thermal status 1, the file
  pushed alone, 2026-10-14).
- "Engine load" is `Engine.initialize()` plus the first conversation, which creates the audio encoder.
  The Qwen3-ASR-1.7B and Qwen3-ASR-1.7B-15s cached loads are new launches (the 15 s file: 1.15 and 1.06 s in
  two launches right after its GPU run, the CPU limit lowered by heat to 2.75 / 2.67 GHz; a second load in
  the same process took 1.60 s); the other two are a second load in the same process.
- Microphone: the phone plays clip en through its speaker and records it with its microphone
  (media volume 3 of 15), then transcribes the recording. CER is the character error rate against
  the clip's sentence. The Qwen3-ASR-1.7B-15s recording was 8.9 s.
- Language model on the GPU (launch extra `--es backend gpu`), Fun-ASR-Nano-2512: 1.69 / 1.68 / 2.29 s,
  the same text. All nodes of the prefill and decode graphs ran on the GPU (LITERT_CL); the audio
  encoder stays on the CPU (the model cards: the GPU delegate does not take it). Engine load 2.61 s.
  It was not faster than the CPU here.
- Language model on the GPU, Qwen3-ASR-1.7B-15s (2026-10-14, right after its CPU run, with the CPU limit
  at 2.23 / 2.23 GHz at the start): 3.59 / 2.27 / 3.14 s, the same text. The prefill (128 and 256 tokens)
  and decode graphs ran on the GPU in full (LITERT_CL, 1298 / 1298 / 1244 nodes), the audio encoder on
  the CPU. Engine load 5.22 s (first, writes the cache), 7.49 s for a second load in the same process.
  Slower than its CPU row, which ran with no CPU limit.

## How the app calls a model

The four bundles share one path ([`AsrEngine.kt`](app/src/main/kotlin/com/asrlitertlm/AsrEngine.kt)):
one `Engine`, a new `Conversation` per clip, and one user message that holds only the audio file. Each
bundle's template adds the rest: Fun-ASR's default instruction `语音转写：`, Qwen3-ASR's audio markers.

```kotlin
val engine = Engine(EngineConfig(
    modelPath = bundle.path,                      // /sdcard/Android/data/com.asrlitertlm/files/<file>
    backend = Backend.CPU(threadCount = 4),       // the language model
    audioBackend = Backend.CPU(threadCount = 4),  // the audio encoder
    cacheDir = context.cacheDir.path,
))
engine.initialize()

val raw = engine.createConversation(ConversationConfig(
    samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
    maxOutputToken = 512,
)).use { conversation ->
    conversation.sendMessage(Message.user(Contents.of(Content.AudioFile(wav.absolutePath)))).toString()
}
// Qwen3-ASR-1.7B and Confucius4-R2T2: "language English<asr_text>The small library near the station ..."
// Fun-ASR-Nano-2512: "The small library near the station ..."
```

Only the answer differs: [`ModelProfile.kt`](app/src/main/kotlin/com/asrlitertlm/ModelProfile.kt)
splits the Qwen3-ASR answer at `<asr_text>` and shows the named language; Fun-ASR's answer is the text.

- One file is loaded at a time: picking another model closes the engine first. A first load of a
  Qwen3-ASR file peaked at 5.6–5.7 GB resident (VmHWM, the memory-mapped file included) on this phone
  with 11.4 GB of memory.
- `Engine.close()` throws when called twice, so the app drops its reference before closing; releasing
  twice is harmless.
- All model calls run on one worker thread.

## Microphone

Hold **Hold to talk** and speak; releasing the button ends the recording, and so does the 30 s limit.
The app sends at most 30 s per message: one encoder window of about 30 s for most files, two 15 s windows
for `Qwen3-ASR-1.7B-15s.litertlm` (a recording of up to 15 s takes one). On 2026-10-14 the device check sent
that file a 33.6 s clip on the Galaxy S26 (the three earlier clips and the English one again); the app cut it
to 30 s, and the answer took 5.20 s on the CPU and held the Mandarin and Japanese sentences. The app records
16 kHz mono 16-bit PCM (the `VOICE_RECOGNITION` source) and writes it as a WAV file for the runtime.
A recording quieter than −60 dBFS RMS is reported as "No speech heard" and is not sent to the model.
Without the microphone permission the app shows a sentence that says how to allow it; the clips still work.

## The three clips

`app/src/main/res/raw/` holds three recordings of two sentences we wrote, read in Mandarin, English and
Japanese by the [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) voices `zf_xiaobei`,
`af_heart` and `jf_alpha` (`kokoro` 0.9.4 package). Each is 16 kHz mono 16-bit PCM with one linear gain, so
that all three have an active RMS (20 ms frames above −50 dBFS) of about −20 dBFS. `scripts/make_clips.py`
makes them. The English reading is "The small library near the
station opens early on weekdays. Please return your books to the front desk before you leave."

## Device check

[`AsrDeviceCheck.kt`](app/src/androidTest/kotlin/com/asrlitertlm/AsrDeviceCheck.kt) runs on a phone
with at least one bundle pushed (as above). Turn the media volume up first: the microphone step plays a
clip through the speaker.

```bash
./gradlew :app:installDebug :app:assembleDebugAndroidTest
adb install -r -t app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell pm revoke com.asrlitertlm android.permission.RECORD_AUDIO
adb shell am instrument -w -e class com.asrlitertlm.AsrDeviceCheck#check com.asrlitertlm.test/androidx.test.runner.AndroidJUnitRunner
adb logcat -d -s asr-check | grep RESULT
```

It prints one line per step, `RESULT step=<name> ok=<true|false> model=<id> ...`, then
`RESULT ok=<all>`. It starts with the microphone permission revoked and checks the sentence the app
shows; then it grants the permission. For each bundle on the phone: load, the three clips (text equal to
the expected sentences after Unicode NFKC, lowercasing and removing punctuation and whitespace), the microphone (CER ≤ 0.15), release
twice, and a second load. Then the three clips and the English one again, joined (35.1 s, cut to 30 s), a silent recording and a model file that is not
on the phone. With two or more bundles it also switches models without releasing (not yet run on a phone: the shared Galaxy S26 had no room for two bundles and their caches). Add
`-e class com.asrlitertlm.AsrDeviceCheck#gpu -e gpu_model fun-asr-nano-2512` for the GPU run.

## Launch extras

For recordings and tests; the app works without them.

| Extra | Effect |
|---|---|
| `--es model <id>` | `qwen3-asr-1.7b`, `qwen3-asr-1.7b-15s`, `fun-asr-nano-2512` or `confucius4-r2t2` (default: the model used last) |
| `--es backend gpu` | language model on the GPU; the audio encoder stays on the CPU |
| `--ez autoplay true` | after loading: clips zh, en, ja, each played and then transcribed (`--ei delay_ms`, `--ei gap_ms`) |
| `--ei mic_test_ms 9000` | after loading and `delay_ms`: record that long, then transcribe (`--ez mic_test_play true` plays clip en meanwhile) |

The app logs one `STATE <name>` line per screen state and `LOAD` / `TRANSCRIBED` lines with the times
under the tag `AsrLitertlm`.

## Files

| File | Role |
|---|---|
| `app/src/main/kotlin/com/asrlitertlm/AsrEngine.kt` | Engine and one Conversation per clip: load, transcribe (cut at 30 s), release (safe twice) |
| `app/src/main/kotlin/com/asrlitertlm/ModelProfile.kt` | the four bundles: file name, Hugging Face id, answer format |
| `app/src/main/kotlin/com/asrlitertlm/AsrSession.kt` | the app's one engine on one worker thread, events for the screen, the no-speech check |
| `app/src/main/kotlin/com/asrlitertlm/MainActivity.kt` | picker, hold to talk, clip buttons, launch extras |
| `app/src/main/kotlin/com/asrlitertlm/MicRecorder.kt` | 16 kHz mono recording, up to 30 s |
| `app/src/main/kotlin/com/asrlitertlm/ClipPlayer.kt`, `PlayBar.kt` | clip playback through the speaker and its progress bar |
| `app/src/main/kotlin/com/asrlitertlm/Wav.kt`, `TextMatch.kt` | WAV read, write and cut; transcript comparison (normalization and CER) |
| `app/src/main/res/raw/clip_*.wav` | the three clips |
| `scripts/make_clips.py` | makes the three clips (Kokoro-82M voices, level to about −20 dBFS) |
| `app/src/androidTest/kotlin/com/asrlitertlm/AsrDeviceCheck.kt` | device check |
| `app/src/test/kotlin/com/asrlitertlm/AsrLogicTest.kt` | JVM tests: answer parsing, transcript comparison, WAV cut and levels |

Build: AGP 9.3.1 with Kotlin 2.4.0 (the `litertlm-android` 0.17.1 AAR carries Kotlin 2.4 metadata),
compileSdk 36, minSdk 31, arm64-v8a. The runtime version is pinned in `gradle.properties`.

## License

The app code is under the repository's MIT license. The clips are our own (Kokoro-82M voices, see above),
under the same MIT license. Each
model file has its own license (table above); none of them is in this directory.
