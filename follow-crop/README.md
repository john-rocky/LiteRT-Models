# Follow Crop with EdgeTAM

Tap one thing in a wide video and get a vertical video that follows it. Tap **Save the tall video** when you have enough: the part since your tap is saved as a 9:16 MP4 in `Movies/Follow Crop`, with the video's sound. If the phone cannot play or save that sound, the app asks before it leaves it out.

It takes wide videos only, follows one subject at a time, and stops by itself 60 seconds after the tap. It can lose a small or hidden subject. A subject wider than the vertical frame is cut.

It runs Meta's [EdgeTAM](https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM) with Google's [MediaPipe Mask Tracker](https://developers.google.com/edge/mediapipe/solutions/vision/mask_tracker) and LiteRT 2.4.2 on the phone's GPU. The model is inside the app, and the app has no internet permission. It was tested on one phone, a Snapdragon Galaxy S26 (Android 16).

## Install

You need a phone with Android 12 or newer and an arm64 processor.

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/follow-crop-0.2) and download `follow-crop-0.2.apk` (85 MB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. If Android says that your phone is not allowed to install apps from this source, tap **Settings** and turn on the switch. Then tap **Install**, or **Update** if you have 0.1.
3. Open **Follow Crop** and tap the cat in the built-in video. For a wide video of your own, tap **Open**, or share it to Follow Crop from another app.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

From a computer instead: download the APK there and run `adb install -r follow-crop-0.2.apk`.

## How it works

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) shows Android developers what they can reuse, and how well the app did.

## Build it yourself

Run these commands in this directory, with JDK 17 and Android SDK 36 (`ANDROID_HOME` set to the SDK folder). `get_assets.sh` downloads the model (36.7 MB), the cat video and the open-source notices, and checks them.

```bash
bash get_assets.sh
./gradlew :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the app from the release page is on the phone, run `adb uninstall io.github.johnrocky.followcrop` before `adb install`: your build is signed with another key.

## License

The app, MediaPipe and EdgeTAM are under the Apache License 2.0. The cat video is [Black Cat walking](https://commons.wikimedia.org/wiki/File:Black_Cat_walking.webm) by Dzkouslavia, Wikimedia Commons, CC0. The "i" in the app leads to the open-source notices.

The app is not made or endorsed by Google or Meta.
