# Table Reader

Open a picture or tap one of the three examples. Drag the corners to frame the table and tap **Read table**. Cells appear under the picture as Granite Docling finishes reading them. Tap **Copy table** and paste into a spreadsheet. The clipboard contains tab-separated rows and an HTML table. **Show DocLang** reveals the selectable source text. If the answer holds no table, the app shows the answer's text instead.

**Checked on:** a Pixel 11 Pro (Android 17). On that phone every cell came back right for the three examples with the GPU decoder, and for the shift example and two pay sheets with 6 and 8 rows on the CPU and with the GPU decoder. A 12-row pay sheet came back with one misspelled name. Keep tables small and clean. The app needs arm64 Android 13 or later.

## Build and install

Use JDK 17, Android SDK platform 36 and Build Tools 35.0.0. Set `ANDROID_HOME` to the SDK directory and run from this folder.

```sh
./gradlew --no-daemon :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

## Model and offline use

On first launch Table Reader downloads the 988,353,440-byte INT8 bundle into app-private storage. Download progress appears above the grid. Relaunch or tap **Retry model** after an interruption to resume. The app verifies SHA-256 and saves a receipt for the verified file. Once the model is ready, reading and copying work offline. **Pick photo** opens the system photo picker. **Take photo** opens your camera with a temporary FileProvider URI. The app requests the Internet permission for the model download. [Pinned model and model card](https://huggingface.co/mlboydaisuke/granite-docling-v2-500m-LiteRT-LM/tree/4a53043f3149ef80659161fedfaea1f408e261be)

For a USB install, download the bundle on the host and copy it into the installed debug app. Set `ANDROID_SERIAL` if multiple devices are connected.

```sh
set -e
app=io.github.johnrocky.litert.tablereader
name=granite-docling-v2-500m-VL_int8.litertlm
curl -fL -C - -o "$name" "https://huggingface.co/mlboydaisuke/granite-docling-v2-500m-LiteRT-LM/resolve/4a53043f3149ef80659161fedfaea1f408e261be/$name"
echo "124a596822b84e1ecce9c607737adac468af5974d773c582c079f32d1113e818  $name" | sha256sum -c -
adb shell am force-stop "$app"
adb shell "run-as $app mkdir -p files"
adb push "$name" /data/local/tmp/
adb shell "run-as $app cp /data/local/tmp/$name files/$name"
adb shell rm /data/local/tmp/$name
```

## Hands-free run

```sh
app=io.github.johnrocky.litert.tablereader
adb shell am start -n "$app/.MainActivity" --es input example:shift-week \
  --es backend auto --ez autostart true --ez warm true --ez copy true
# After the final grid and copy action:
adb exec-out run-as "$app" cat files/last-read.json
adb exec-out screencap -p > shift-week.png
```

Other examples are `example:lab-results` and `example:price-list`. To read your own file, copy it to private storage and pass its filename. Optional crop coordinates are left, top, right and bottom in pixels after EXIF orientation, with exclusive right and bottom edges.

```sh
adb push page.png /data/local/tmp/ && adb shell "run-as $app cp /data/local/tmp/page.png files/page.png"
adb shell am start -n "$app/.MainActivity" --es input page.png \
  --es crop 20,40,700,500 --ez autostart true --es backend cpu
```

Auto mode tries GPU decoding with CPU vision. If engine or initial conversation creation fails, it retries both on CPU. The grey backend label reports the selection. With `warm`, the app does an undisplayed read, then pauses 1.5 seconds before the visible read. With `copy` enabled, the app presses **Copy table** one second after the grid finishes. The private JSON line and the `TableRead` logcat tag contain the input, oriented crop, backend, prompt, raw answer, parsed cells, table status, cell tag names and timings in milliseconds. The private file preserves the full line for long outputs.

## How it was made and checked

The [Formula Reader sample](../paddleocr-formula/) in this repository supplied the crop view, photo picker, camera, download and verifier, engine lifecycle, Gradle project and hands-free run code. The three example images were rendered with Pillow and DejaVu Sans by [`scripts/make_examples.py`](scripts/make_examples.py); [`scripts/make_references.py`](scripts/make_references.py) makes the references the JVM tests compare against (each picture centred on a white square, described below). Each read uses a fresh conversation, an image followed by exactly `<doclang>`, top-k 1 and up to 1,024 output tokens. LiteRT-LM Android 0.20.1 resizes the picture to one 512 × 512 tile.

On Linux x86-64 CPU, both the original float32 model and the INT8 bundle reproduced the converter’s Month/North/South fixture exactly. We compared the original crop and the crop centred on a white square, with a border of the larger of 16 pixels or 4% of the longer side (rounded to nearest, ties to even). All 25 shift cells, 20 lab cells and 18 price cells matched the rendered text on both preparations and runtimes. The app uses the white square, which tied on the wide pictures. The cell comparison ignores location coordinates. [Converter fixture and reference implementation](https://github.com/john-rocky/hf-to-litertlm/tree/ac27e827836f87db912b717f4c845b60eee2e317/docling_v2_work)

The pure Kotlin core prepares the RGB PNG and incrementally parses the first table. Horizontal, vertical and cross-span continuations occupy empty spreadsheet cells. JVM tests use the production Android decoder and Kotlin preparation, compare pixels to Python references, and check saved DocLang answers, split tokens, incomplete rows, fallback text and both clipboard formats. Set `TABLE_EVIDENCE` to an absolute directory when running the tests to save the prepared PNGs and clipboard data.
