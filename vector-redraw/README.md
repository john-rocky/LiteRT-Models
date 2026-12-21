# Vector Redraw with Unlimited-SVG

Choose an image, such as a flat icon of a sailboat, and tap **Redraw as SVG**. The model redraws it on the phone as an SVG in which each part is its own named group, such as `mainsail`, `foresail`, `mast` and `hull`. When it is done, tap a part: its name appears, and you can recolour it with a swatch or drag it to move it. **Share SVG** opens Android's share sheet with the SVG as text, and **Reset** goes back to the model's SVG.

It runs a LiteRT-LM conversion of Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT), [mlboydaisuke/Unlimited-SVG-LiteRT](https://huggingface.co/mlboydaisuke/Unlimited-SVG-LiteRT), on the phone's CPU with LiteRT-LM Android 0.20.1. It was tested on a Galaxy S26. It needs Android 13 or newer on an arm64 phone.

## Before you install

- The model file is 3.46 GB and is not in the APK. You download it once on a computer and copy it to the phone over USB (below).
- While it redraws, the app used about 6.3 GB of memory on the Galaxy S26, and the runtime keeps a cache of about 2.9 GB in the app's storage. Leave room for both.
- A redraw takes a while on a phone CPU: the screen shows "Starting model…" and then the parts appear one by one.
- This is a debug build.

## Install

Download `vector-redraw-0.1-debug.apk` from the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/vector-redraw-0.1). With the phone connected over USB debugging, run from the folder that holds the file:

```bash
adb install vector-redraw-0.1-debug.apk
```

Open **Vector Redraw** once, then close it. Download the model and copy it to the folder the app reads (`pip install -U huggingface_hub` for the `hf` command):

```bash
hf download mlboydaisuke/Unlimited-SVG-LiteRT unlimited-svg.litertlm --local-dir models
adb shell mkdir -p /sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg
adb push models/unlimited-svg.litertlm /sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg/unlimited-svg.litertlm
```

The app checks the file's size (3,458,793,472 bytes) and SHA-256 (`47acb0dbf79cf276b881834627530bc4b7ede34e1e937535b673f7d03554331c`) the first time it loads it.

## Build it yourself

This directory is its own Gradle project. Use JDK 17 and Android SDK 36:

```bash
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## What the model receives

The app follows the model's reference script: it applies the photo's EXIF orientation, puts transparent areas on white, fits the image onto a gray (127, 127, 127) 2,048 × 2,048 square, and sends it with the text `<image_soft_token> SVG:`. The canvas draws `path`, `rect`, `circle`, `ellipse`, `line`, `polyline` and `polygon` with solid fills and strokes, inside `g` groups with transforms; gradients, filters, embedded images and text in the SVG are not drawn.

## When it does not work

- "Install unlimited-svg.litertlm …" on screen: the model file is not in the folder above, or its size or SHA-256 differs. Copy it again.
- The app closes while starting the model: the phone may have run out of memory or storage. Close other apps and free storage.
- Detailed photos give long SVGs and take much longer than flat icons; start with a simple image.

This is an independent sample app. It is not made or endorsed by Baidu.
