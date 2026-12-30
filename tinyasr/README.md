# TinyASR on Android

Speech to text in more than 70 languages, on the phone, while you speak. The app runs [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) by Telegram with [LiteRT](https://ai.google.dev/edge/litert), the encoder on the GPU. The files are at [litert-community/TinyASR](https://huggingface.co/litert-community/TinyASR).

## Try it

Install [`tinyasr-1.2.apk`](https://github.com/john-rocky/LiteRT-Models/releases/download/tinyasr-1.2/tinyasr-1.2.apk) on an Android phone with a 64-bit ARM processor and Android 8 or newer. Choose a language, tap **Download** once (about 140 MB for a language pack), then **Listen**. Black text is fixed. Grey text is the sentence you are in and can still change. **Open file** turns a recording or a video into text. **Play** then plays it, and the word you hear lights up. You can also share a voice message or a video with TinyASR from another app. If you choose another language after that, the app reads the file again in it. After the download the app needs no network, and no sound leaves the phone.

Or build it (JDK 17 and the Android SDK):

```bash
git clone --depth 1 https://github.com/john-rocky/LiteRT-Models && cd LiteRT-Models/tinyasr
./gradlew assembleRelease
adb install app/build/outputs/apk/release/app-release.apk
```

The released app is signed with another key. Uninstall it before you install your own build.

If you time it, time a release build.

## In your own app

Copy `Mel.kt`, `TinyAsr.kt`, `Live.kt` and `Models.kt`. Your app also needs, as in this one:

- `com.google.ai.edge.litert:litert:2.5.0` and `com.google.ai.edge.litert:litert-gpu:2.5.0`, with `useLegacyPackaging = true` for the native libraries. Without them the GPU cannot be used.
- The line `<uses-native-library android:name="libOpenCL.so" android:required="false" />` in the manifest.
- The compiler flag `-Xskip-metadata-version-check` with Kotlin 2.2.

Put the files of a pack in one folder. All calls belong on one worker thread.

```kotlin
val asr = TinyAsr(folder, gpu = true, cache = cacheDir)
val english = asr.languages.indexOf("en")

// A finished sound of up to 19 seconds: 16 kHz, one channel, values from -1 to 1
val text = asr.text(asr.recognize(sound, english))

// While someone speaks, three times a second: add the new samples, then hear
val live = Live(asr, english)
live.add(samples)
live.hear()
show(live.done, live.draft)
// At the end
live.finish()
show(live.done, "")
```

## How it works

- `Mel.kt` turns the sound into 80 log-mel values every 10 ms.
- `TinyAsr.kt` runs the encoder on the GPU. The file holds three window lengths, 5, 10 and 20 seconds with some silence at the end, that share one copy of the weights, and the app takes the shortest that fits. The decoder, the joiner and the search with four candidate texts run on the CPU.
- `Live.kt` hears the sentence you are in again from its start, every 0.32 seconds, and fixes it once it is over. The rules follow the live session of the original library, without its streaming pass, voice detector and end-of-turn model.
- `Recording.kt` reads a file while it is turned into text, so a long recording needs no more memory than a short one. It cuts the sound after a sentence or at a quiet place. Each piece begins half a second before its cut, because the model can lose the first words of a piece.
- The first start on a phone takes longer, because the GPU programs are built. They are kept for later starts.
- On a phone whose GPU cannot run the encoder, the app goes to the CPU and asks for a smaller file (47 to 62 MB).

## Check

`CheckActivity` runs sound files through the same code and writes `result.json`. Start the app once. Put your sound files and `cases.json` (its form is in the first lines of `CheckActivity.kt`) into the app's folder and run it. A published pack that is not there is downloaded.

```bash
adb push speech.wav cases.json /sdcard/Android/data/com.tinyasrlive/files/
adb shell rm -f /sdcard/Android/data/com.tinyasrlive/files/result.json
adb shell am start -n com.tinyasrlive/.CheckActivity --ez gpu true
# when the "Checking…" screen has closed:
adb pull /sdcard/Android/data/com.tinyasrlive/files/result.json
```

## Convert the models yourself

`scripts/convert.py` makes the files of a pack from the author's weights. See [scripts/README.md](scripts/README.md).

## Licence

The app and the scripts are under Apache-2.0. The models are by Telegram Messenger, Apache-2.0; see the [model page](https://huggingface.co/litert-community/TinyASR) for all credits.
