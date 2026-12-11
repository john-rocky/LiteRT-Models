# Formula Reader

Photograph a printed equation, frame it with the four handles, and tap **Read formula**. PaddleOCR-VL-1.8 transcribes the selection on the phone. The raw tokens appear as they arrive. The finished formula is typeset below the photo, with the original, selectable LaTeX and **Copy LaTeX** underneath. If typesetting fails, the app displays the original text and “Could not draw this LaTeX”.

The target device is a Galaxy S26. The app supports arm64 Android 13 and later. At launch it tries the language model on GPU with the vision encoder on CPU. If the engine or the first conversation fails to initialize, it retries with both on CPU. The backend label reports the active language model backend. READY appears after initialization. The time under the result runs from the button press through the last text token and includes picture preparation.

**Pick photo** uses the system photo picker. **Take photo** sends the camera app a temporary FileProvider URI. New photos open with the whole picture selected. Drag inside the box to move it, drag a corner to resize it, and double-tap to switch between the page and a close-up of the selection. All three Maxwell thumbnails open zoomed to their saved crops. The credit below each built-in photo links to its source. The plaque also links to its licence.

## Build and install

Use JDK 17, Android SDK platform 36, Build Tools 35.0.0 and Android platform-tools. Set `ANDROID_HOME` to the SDK directory and run from this folder.

```sh
./gradlew --no-daemon :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

Gradle signs a debug build using the debug keystore in the Android user home. In the Linux handoff the APK is `apk/paddleocr-formula-debug.apk` and the keystore is `signing/debug.keystore`.

## First launch and offline use

On first launch the app downloads the pinned 1,391,968,256-byte model into private storage. Progress appears on screen. An interrupted transfer resumes on retry or relaunch. The app checks SHA-256 and saves a verification record with the path, size, modification time and digest. A matching record skips repeat hashing. Allow storage for the model and compiled cache. Once prepared, local pictures, examples, inference, clipboard and KaTeX work in airplane mode. [Model card](https://huggingface.co/litert-community/PaddleOCR-VL-1.8/tree/5052d272896966be9a7385c3f5cb88f3525bb0a6)

### Load the model over USB

Install the debug build. Set `ANDROID_SERIAL` for the intended device. With the app closed, stream the verified model into its private files directory. Substitute the local model path in the command below. The expected SHA-256 is `5d958494bb36abbfed4e4118ae577e538c7959f058e0180734f715fd8aba1d39`.

```sh
set -e
app=io.github.johnrocky.litert.formulareader
name=PaddleOCR-VL-1.8-560.litertlm
model="/path/to/$name"
# If needed, fetch this revision first.
# curl -fL -C - -o "$model" "https://huggingface.co/litert-community/PaddleOCR-VL-1.8/resolve/5052d272896966be9a7385c3f5cb88f3525bb0a6/$name"
adb shell am force-stop "$app"
adb shell "run-as $app mkdir -p files"
adb shell -T "run-as $app sh -c 'cat > files/$name.usb-part'" < "$model"
adb shell "run-as $app mv files/$name.usb-part files/$name"
```

## Hands-free take

```sh
app=io.github.johnrocky.litert.formulareader
adb shell am start -n "$app/.MainActivity" --es input example:maxwell-currents --ez autostart true --ez warm true
# After the drawing appears:
adb exec-out run-as "$app" cat files/last-read.json
adb exec-out screencap -p > currents.png
```

Choose `example:maxwell-energy` for the other 1865 page or `example:maxwell-plaque` for the Edinburgh photo. To use your own image, copy it as shown below, then provide its private filename or absolute path. Crop coordinates are left, top, right, bottom in source pixels **after** EXIF orientation, with exclusive right and bottom edges.

```sh
adb shell -T "run-as $app sh -c 'cat > files/page.png'" < page.png
adb shell am start -n "$app/.MainActivity" --es input page.png --es crop 120,80,900,320 --ez autostart true
```

Autostart waits for READY and 1.5 seconds. With `--ez warm true`, a separate, undisplayed read completes before the 1.5-second pause. Add `--es backend cpu` to force CPU for both components. Add `--ez show_time false` to hide the time line for filming. It is shown by default. Both settings keep the timings in the record and logcat. Each visible read writes one JSON line atomically to `files/last-read.json` and emits it to logcat with the tag `FormulaRead`. It contains the input, oriented crop, backend, prompt, raw answer, drawing status and first-token and last-token milliseconds. Long log entries may span successive message bodies. The private file preserves the complete record.

## How it was made and checked

The OvisOCR3 receipt sample supplied the Gradle setup, resumable store, verifier record logic and serialized engine pattern. The Kotlin core ports the supplied Pillow preparation. It applies EXIF orientation, takes the crop, converts the samples to grayscale, adds a white border of the larger of 40 pixels and 4% of the longer side (rounded to nearest, ties to even), and centers it on a white square. It streams an RGB PNG. The runtime resizes that square to 560 × 560.

LiteRT-LM Android 0.20.1 uses one fresh conversation per read. The first user message contains the PNG file attachment followed by exactly `Formula Recognition:`. There is no system prompt. Top-k is 1, the output limit is 1,024 tokens and the context budget is the model’s 4,096 tokens. The rendering page uses bundled KaTeX JavaScript, CSS and fonts. Network loads are disabled in its WebView.

| Example | Oriented crop | Prepared PNG | Largest RGB difference | Linux CPU answer |
|---|---|---|---|---|
| Maxwell 1865 · equations of currents | 890,940,1250,1332 | 472 × 472 | 0/255 | 189 bytes, exact |
| Maxwell 1865 · field energy | 600,565,1610,695 | 1090 × 1090 | 0/255 | 220 bytes, exact |
| Maxwell's equations · plaque, Edinburgh | 150,60,650,500 | 580 × 580 | 0/255 | 223 bytes, exact |

The JVM tests decode the three shipped examples with Android's BitmapFactory under Robolectric native graphics and call the production Kotlin pipeline. They compare all channels with the saved reference PNGs and verify prompt bytes, delimiter cleanup, all eight EXIF transforms, and the verifier record. The handoff replayed each Kotlin PNG with PyPI litert-lm 0.20.1 on Linux x86-64 CPU. All three answers matched fresh Python-prepared reference reads and the supplied transcriptions byte for byte. The bundled KaTeX page renders the plaque’s four equations within a 360 CSS-pixel viewport using local fonts. The JVM layout check at 360 dp verifies the credit links and keeps the drawing frame, Copy button and first two lines of raw LaTeX visible with either timing setting. Galaxy S26 measurements are collected separately by the owner procedure in the handoff.

## Credits

Example pages: J. C. Maxwell, A Dynamical Theory of the Electromagnetic Field, Phil. Trans. R. Soc. 155 (1865), public domain, scan from the Internet Archive (jstor-108892). The bundled pages are the supplied, unmodified PNGs. [Internet Archive scan](https://archive.org/details/jstor-108892)

Photo: "Maxwell's Equations" by Jim Barton, taken 2010-11-25. The source is [geograph.org.uk/photo/2174943](https://www.geograph.org.uk/photo/2174943), also on Wikimedia Commons as “File:Maxwell's Equations - geograph.org.uk - 2174943.jpg”. The licence is [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The JPEG ships unchanged, and the app crops it and turns it grey only at read time.

KaTeX 0.16.11 is distributed under the MIT license. Its license is included in `app/src/main/assets/katex/LICENSE`. [KaTeX](https://github.com/KaTeX/KaTeX/tree/v0.16.11)
