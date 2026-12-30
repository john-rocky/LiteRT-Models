# Pocket TTS

English speech on an arm64 Android phone running Android 8 or later.
Seven voices, CPU inference, 24 kHz mono audio and 80 ms pieces.
The download is about 221 MB. Speech generation stays on the phone.

## Try it

Install [`pockettts-2.0.apk`](https://github.com/john-rocky/LiteRT-Models/releases/download/pockettts-2.0/pockettts-2.0.apk)
on the phone, open the app and tap Download once. Then type a sentence and tap Speak.

## Build

Use JDK 17 and Android SDK 36. Set `ANDROID_HOME` to the SDK's folder.

```sh
git clone --depth 1 https://github.com/john-rocky/LiteRT-Models
cd LiteRT-Models/pockettts
sh ./gradlew :app:assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

The project uses AGP 8.13.2, Kotlin 2.2.21 and LiteRT 2.5.0.
The LiteRT API AAR has Kotlin 2.4 metadata, so the build enables
`-Xskip-metadata-version-check`.

## Models

The download screen uses the
[Pocket TTS LiteRT page](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT).
To copy the files from a computer instead, install the app, open it once
(Android then makes its folder) and run the lines below.
`hf` comes with `pip install huggingface_hub`.

```sh
hf download mlboydaisuke/Pocket-TTS-LiteRT --local-dir pocket --include "english_2026-10/*"
bash scripts/install_to_device.sh pocket/english_2026-10
```

After copying, swipe the app away from the recent apps and open it again:
the button then reads Speak, not Download.
Choose a voice, enter text and tap Speak. Stop ends playback.
Save WAV opens the system document picker. Share WAV opens the share sheet.

The app opens the files when it starts, which takes about a second on a
Snapdragon Galaxy S26. A tap on Speak before that waits for it.
The released app is signed with another key. Uninstall it before you install your own build.

## Use the class

Copy `PocketTts.kt` and add the LiteRT dependency and compiler flag from
`app/build.gradle.kts`. Open and run the engine on a worker thread.

```kotlin
PocketTts(folder, threads = 4, cacheDir = cacheDir).use { engine ->
    val result = engine.speak("Good morning.", voice = "alba", seed = 0) { samples ->
        playOrStore(samples)
        true
    }
    println("${result.firstMs} ms, ${result.seconds} s")
}
```

The callback receives a new array of 1,920 floats; the first one holds 961 to 2,880.
Return false to stop.
Keep an engine open for repeated requests. A second call while one is running
throws `IllegalStateException`.

The model starts with a short silence before the first word. The class leaves it out;
`skipSilence = false` keeps it.

`overlap = true` uses up to two CPU threads per graph and starts a second
worker after the first piece. On a Snapdragon Galaxy S26 it made
3.4 seconds of speech in 0.37 s instead of 0.45 s. A text of 8.2 seconds took 1.33 s
either way. The first sound comes later with it: 55 instead of 39 ms for the
3.4 seconds. The default is off. These numbers are for `skipSilence = false`.

## Tests

```sh
sh ./gradlew :app:testDebugUnitTest -PpocketModels="$PWD/pocket/english_2026-10"
```

The tests read the tokenizer and decoder RoPE table from that folder.

For a silent device check, put an array like this in `cases.json`:

```json
[{"id":"hello","text":"Hi.","voice":"alba","seed":0}]
```

```sh
D=/sdcard/Android/data/com.pockettts/files
adb push cases.json "$D/"
adb shell am start -n com.pockettts/.CheckActivity --ei warm 1 --ei rounds 5
```

The screen says "Checking speech…" and closes when the files are written. Then fetch them:

```sh
D=/sdcard/Android/data/com.pockettts/files
adb pull "$D/result.json"
adb pull "$D/out_hello.wav"
```

The check activity requires shell-level `DUMP` permission. It records
first-piece time, generation time, graph calls, graph times, peak process
memory, token groups and the longest gap between pieces.

Pocket TTS is by Kyutai. The linked LiteRT model distribution is CC BY 4.0.

Voices: alba by [Alba MacKenna](https://huggingface.co/kyutai/tts-voices/tree/main/alba-mackenna), and charles, mary and eve from the
[VCTK corpus](https://datashare.ed.ac.uk/handle/10283/3443), are CC BY 4.0. marius and javert (Kyutai voice donations) and caro_davy
([Voice-Zero](https://github.com/OwenTyme/voice-zero), a reader from LibriVox) are CC0.
