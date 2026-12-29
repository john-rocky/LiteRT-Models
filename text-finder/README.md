# Text Finder with PP-OCRv6 Small

Choose photos on your phone and the app reads the text in each one. Then type a word in the search box: the grid keeps only the photos with a line that contains it. Tap a photo to see it large with its lines, the matching ones first, and tap a line to copy it.

It misses some words. In 100 photos of receipts, it found 95% of the words (items, prices and totals). In 80 everyday photos (signs, labels, books), it found 80%, and only 63% in those with less text.

It runs [litert-community/PP-OCRv6-Small-LiteRT](https://huggingface.co/litert-community/PP-OCRv6-Small-LiteRT), a LiteRT conversion of PaddlePaddle's PP-OCRv6 Small, on the phone's CPU with LiteRT 2.3.0. The models are inside the app, and the app has no internet permission. It was tested on a Snapdragon Galaxy S26 (Android 16) and a Pixel 8a (Android 16).

## Install

You need a phone with Android 12 or newer and an arm64 processor.

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/text-finder-0.1) and download `text-finder-0.1.apk` (about 90 MB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. The first time, Android says that your phone is not allowed to install apps from this source: tap **Settings**, turn on the switch, then tap **Install**.
3. Open **Text Finder**. The first start takes a few seconds: when **Choose photos** appears, tap it and pick photos.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

From a computer instead: download the APK there and run `adb install text-finder-0.1.apk`.

## How it works

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) shows how the app reads a photo, and how it did on a Snapdragon Galaxy S26.

## Build it yourself

Run these commands in this directory, with JDK 17 and Android SDK 35 (`ANDROID_HOME` set to the SDK folder). `get_models.sh` downloads the five model files (77 MB) into the project and checks them.

```bash
bash get_models.sh
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the app from the release page is on the phone, run `adb uninstall io.github.johnrocky.textfinder` before `adb install`: your build is signed with another key, and Android does not install it over the other one.

## License

The app and the models are under the Apache License 2.0. [NOTICE.txt](app/src/main/assets/models/NOTICE.txt) names the pages the models come from.

This is an independent sample, not made or endorsed by PaddlePaddle.
