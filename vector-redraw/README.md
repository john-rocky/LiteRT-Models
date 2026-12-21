# Vector Redraw with Unlimited-SVG

Choose an image, such as a flat icon of a sailboat, and tap **Redraw as SVG**. The model redraws it on the phone as an SVG and can name its parts: in the sailboat icon it was tested with, the main sail came back as a group named `mainsail`. When it is done, tap a part to select it: a named part shows its name, and you can recolour it with a swatch or drag it to move it. **Share SVG** opens Android's share sheet with the SVG as text, and **Reset** goes back to the model's SVG.

It runs [mlboydaisuke/Unlimited-SVG-LiteRT](https://huggingface.co/mlboydaisuke/Unlimited-SVG-LiteRT), a LiteRT-LM conversion of Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT), on the phone's CPU with LiteRT-LM Android 0.20.1. It was tested on a Snapdragon Galaxy S26. It needs Android 13 or newer on an arm64 phone.

## Before you install

- The model file is 3.46 GB and is not in the APK. You download it once on a computer and copy it to the phone over USB (below).
- Free about 6.6 GB of storage for the model and for a cache of about 3.1 GB that the runtime writes on the first redraw.
- On the Snapdragon Galaxy S26, the app used about 6.3 GB of memory during a redraw.
- A redraw takes a while on a phone CPU: the screen shows "Starting model…" and then the parts appear one by one.

## Install

Download `vector-redraw-0.1-debug.apk` from the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/vector-redraw-0.1). You need `adb` (in Android SDK Platform-Tools) and USB debugging, turned on in Developer options. With the phone connected, run from the folder that holds the file:

```bash
adb install vector-redraw-0.1-debug.apk
```

Open **Vector Redraw** once, then close it. Download `unlimited-svg.litertlm` from [the model page](https://huggingface.co/mlboydaisuke/Unlimited-SVG-LiteRT/tree/b35a1dfe2c80276674efbdb42f46b4dd440f535d) and, from the folder that holds it, copy it to the folder the app reads:

```bash
adb shell mkdir -p /sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg
adb push unlimited-svg.litertlm /sdcard/Android/data/io.github.johnrocky.hfmodels.samples.unlimitedsvg/files/unlimited-svg/unlimited-svg.litertlm
```

The app checks the file's size (3,458,793,472 bytes) and SHA-256 (`47acb0dbf79cf276b881834627530bc4b7ede34e1e937535b673f7d03554331c`) the first time it loads it.

## When it does not work

- "Install the model at …" on screen: the model file is not in the folder above. Copy it as shown.
- "… has the wrong size" or "… failed the SHA-256 check": the file differs from the published one. Download it again and copy it.

## Build it yourself

This directory is its own Gradle project. Use JDK 17 and Android SDK 36:

```bash
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## What the model receives

The app applies the image's EXIF orientation, puts transparent areas on white, fits it onto a gray (127, 127, 127) 2,048 × 2,048 square, and sends it with the text `<image_soft_token> SVG:`. The canvas draws `path`, `rect`, `circle`, `ellipse`, `line`, `polyline` and `polygon` with solid fills and strokes, inside `g` groups with transforms; gradients, filters, embedded images and text in the SVG are not drawn.

This is an independent sample app. It is not made or endorsed by Baidu.
