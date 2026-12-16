# Receipt Reader

An Android app that reads a receipt or a printed page with [OvisOCR3](https://huggingface.co/litert-community/OvisOCR3) on the phone, with no network once the model is on it. It needs a 64-bit ARM phone (arm64-v8a) with Android 13 or later and was tested on a Galaxy S26. The model runs on the phone's CPU.

## Quick start

You need a Java Development Kit (JDK) 17, the Android SDK with platform 36 (set `ANDROID_HOME` to the SDK root directory, or `sdk.dir` in `local.properties`), Android Debug Bridge (`adb`) on your `PATH`, and a 64-bit ARM phone with Android 13 or later and USB debugging allowed. With several phones attached, first run `export ANDROID_SERIAL=YOUR_SERIAL`, with the serial that `adb devices` shows in place of `YOUR_SERIAL`. Then run from this directory:

```sh
./gradlew --no-daemon :app:assembleDebug &&
adb install app/build/outputs/apk/debug/app-debug.apk &&
adb shell am start -n io.github.johnrocky.litert.ovisreceipt/.MainActivity
```

When the model is not in the app's private storage yet, the app downloads it (1,314,537,472 bytes) and checks it. Leave room on the phone for the model and the runtime's cache. When the screen says **READY**, tap **Read receipt** to read the built-in receipt.

When it does not work:

- `adb` lists no device: allow USB debugging on the phone and accept the computer's key.
- The download stops: tap **Retry**, or reopen the app. It resumes from the partial file when the server sends the missing range, and starts over when it sends the whole file.
- The download is not possible on the phone: copy the model over USB as shown below.
- A copied model fails the size or checksum check: copy the file again, then stop and reopen the app.

The first build with empty caches needs internet access to download Gradle and the build dependencies. To run Android lint and the unit tests too, use `./gradlew --no-daemon :app:lintDebug :app:testDebugUnitTest :app:assembleDebug`; the first test run also downloads the Robolectric Android runtime.

## Using the app

**Examples** offers the receipt, an English page and a table. The receipt opens in **Fields**, the page and the table in **Full text**. **Pick photo** opens Android's photo picker. **Take photo** opens the camera app.

In **Fields**, **Read receipt** asks the model for four fields of the receipt: store name, date, total and currency. The model's answer streams into a one-line preview that shows its end, and the four fields fill in when the whole answer is a JSON object. A dash marks a field with no value. If the answer is not a JSON object, the status says so and the preview keeps the answer. In **Full text**, the same button asks for the whole picture as Markdown, with tables in HTML, and shows the answer as plain text in a scrollable box. The values are the model's reading and can be wrong.

## Load the model over USB

Install the app: run the quick start, or install the debug APK from a release with `adb install path/to/the.apk`. If the app opens, that is fine: the copy block below force-stops it before it copies the model. After installing the app, download the model file to your computer:

```sh
name=OvisOCR3_int8.litertlm
model="$PWD/$name"
curl -fL -C - -o "$model" \
  "https://huggingface.co/litert-community/OvisOCR3/resolve/d848520bed8b0d4f494f8c65a9737056787f2dea/$name"
```

If you already have the file, skip `curl` and set `model` to its path instead. After `curl` succeeds, or after you set `model` to your copy, run the copy block in the same shell. It writes the file into the app's private storage on the phone; `run-as` gives the commands access to the debug app's files.

```sh
app=io.github.johnrocky.litert.ovisreceipt
name=OvisOCR3_int8.litertlm
adb shell am force-stop "$app" &&
adb shell "run-as $app mkdir -p files" &&
adb shell -T "run-as $app sh -c 'cat > files/$name.usb-part'" < "$model" &&
adb shell "run-as $app mv files/$name.usb-part files/$name"
```

Then open the app and wait for **READY**.

The model file's SHA-256 checksum is `5f89306b58eb8c1e10abf6e426ea608a3e7d01a13276bc1553f78bcee3e252b0`. The app checks it when it prepares the model, and reuses an earlier successful check when the file's path, size, modification time and the expected checksum have not changed.

## Read a picture from the command line

Set `photo` to a picture on your computer. The block stops the app, removes the record of the previous read, copies the picture into the app's private storage as `photo.jpg` and starts a read. `input` is a path inside the app's files directory, relative or absolute.

```sh
app=io.github.johnrocky.litert.ovisreceipt
photo=/path/to/receipt.jpg
adb shell am force-stop "$app" &&
adb shell "run-as $app rm -f files/last-read.json" &&
adb shell "run-as $app mkdir -p files" &&
adb shell -T "run-as $app sh -c 'cat > files/photo.jpg'" < "$photo" &&
adb shell am start -n "$app/.MainActivity" \
  --es input photo.jpg --es mode fields --ez autostart true \
  --es keys store_name,date,total,currency
```

The app starts the read shortly after **READY**, as if **Read receipt** were tapped. `keys` is a comma-separated list of field names; it changes the question and the field labels in **Fields**. Use `--es mode full_text` for Markdown.

Shortly after the read is done, the app writes one line of JSON to `files/last-read.json`: the input, mode, prompt task, keys, the model's answer, the model's JSON object in `parsed_fields` (`null` in Full text or when the answer is not a JSON object), two timings, and the processor used (`backend`). Both timings count milliseconds from the start of the read: `first_token_ms` to the first piece of text (`null` if none arrives), `total_ms` to the last piece of text, or to the end of the read if none arrives. Wait until the status says **Read complete** or **Answer is not a JSON object.** and the file exists, then read it with:

```sh
adb exec-out run-as io.github.johnrocky.litert.ovisreceipt cat files/last-read.json
```

The same line goes to the Android system log (`logcat`) under the tag `OvisReceipt`. A long line is split over several messages; join the bodies of that read's messages in order, without adding line breaks.

## How it was made

The Kotlin code follows the [reference script](https://raw.githubusercontent.com/john-rocky/hf-to-litertlm/0234029806754c382721669ff4744d4e8eadac70/ovisocr3_work/ocr_ovisocr3.py): it uses two of the script's four prompts (key fields and Markdown) with the same field-name substitution, and prepares the picture the same way. The picture is turned upright by its EXIF orientation, centered on a white 4:7 canvas, resized to 768 × 1344 and saved as a lossless PNG. Each read starts a new LiteRT-LM 0.20.0 conversation with the PNG and the prompt. Decoding is greedy (top-k 1). The picture, the prompt and the answer share a context of 4,096 tokens, and the answer is capped at 2,880.

The unit tests run the app's picture preparation on the three examples and compare the pixels with stored hashes, and check the prompt text, the answer parser and all eight EXIF orientations.

## Example pictures

The three example pictures were made for this sample with Pillow (a Python imaging library) and fonts that ship with macOS. In this directory, `tools/make_receipt.py` draws a receipt of a made-up German store; `tools/make_page_table.py` draws a page about a made-up reading club and a separate table of monthly meeting, reader and book counts.
