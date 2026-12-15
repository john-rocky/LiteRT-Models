# Ask a Photo

An Android app that answers a question about a photo on the phone, with no network after a one-time model download. It runs [VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M) on the phone's CPU with LiteRT-LM 0.19.0.

Install the APK from the [askphoto-0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/askphoto-0.1) on an arm64 phone with Android 12 or newer:

```sh
adb install askphoto-0.1-debug.apk
```

## Use it

1. Open **Ask a Photo** and tap **Download model (1.3 GB)**. The phone needs at least 1.3 GB of free storage. The app downloads the model once, checks its size and SHA-256, and loads it.
2. Tap **Ask** to ask the sample question about the sample photo, a made-up water bill, or type your own question first.
3. Tap the photo or **Choose photo** to pick another photo with the Android photo picker.

The answer appears piece by piece as the model writes it.

## What it did on a Pixel 11 Pro

In airplane mode, asked "How much is this bill, and when is it due?" about the sample bill, the app's answer began:

> The bill is **$84.20**, and it is due **by January 9, 2027**.

It then listed the three charges and the late-fee note from the bill. In two runs the first word came 2.3 and 3.7 seconds after the question, and the whole answer took 12.7 and 26.7 seconds. The Pixel 11 Pro is the only phone it was tested on.

## When it does not work

- **"Model download: …"**: the download failed, for example with no network, or the saved model failed its check. Tap **Download model (1.3 GB)** again; the app resumes an interrupted download when it can.
- **"Could not load the model: …"**: tap **Retry loading**.
- **"This file is not a photo the app can read"**: the app could not open the photo or start the photo picker. Choose another photo, such as a JPEG or PNG from the gallery.
- **Ask is greyed out**: the model is not ready, no photo is open, a photo is opening, an answer is running, or the question is empty or contains only whitespace.
- **The answer stops mid-sentence**: the app allows at most 256 tokens per answer, so a longer answer is cut off. Ask a narrower question.
- **The answer is wrong**: the model can misread a photo. Check anything that matters against the photo itself.

## Launch from the command line

Ask the default question once about the photo on screen (the sample bill after a fresh start):

```sh
adb shell am start -n com.johnrocky.askphoto/.MainActivity --ez autostart true
```

Use `--es question <text>` to set the question:

```sh
adb shell 'am start -n com.johnrocky.askphoto/.MainActivity --es question "What is the amount due on this bill?" --ez autostart true'
```

Use `--es image <name>` for a photo in the app's private `files` directory. To put a photo there and ask about it:

```sh
adb push photo.jpg /data/local/tmp/photo.jpg
adb shell run-as com.johnrocky.askphoto cp /data/local/tmp/photo.jpg files/photo.jpg
adb shell am start -n com.johnrocky.askphoto/.MainActivity --es image photo.jpg --ez autostart true
```

Autostart waits until the photo and the model are ready, then asks once. If the model is not downloaded yet, tap **Download model (1.3 GB)**; the question runs after the model loads. Each autostart answer adds one JSON record to `files/take.jsonl` and logs it under the tag `AskPhotoTake`, with the fields `question`, `answer`, `first_token_ms`, `total_ms`, `device_model` and `image`.

```sh
adb shell run-as com.johnrocky.askphoto cat files/take.jsonl
adb logcat -d -s AskPhotoTake:I
```

## Build

Use JDK 17 and an Android SDK with platform 36 and Build Tools 36.0.0, with `ANDROID_HOME` set to that SDK. From the root of this repository:

```sh
cd ask-photo
./gradlew :app:testDebugUnitTest :app:assembleDebug :app:lintDebug
```

The APK is at `app/build/outputs/apk/debug/app-debug.apk`.

## Model and licence

[VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M) by Tether AI Research and QVAC is licensed under Apache 2.0. The app downloads its [int8 LiteRT-LM conversion](https://huggingface.co/mlboydaisuke/VisionPsy2-850M-LiteRT-LM), `VisionPsy2-850M-VL_int8.litertlm` (1,303,966,384 bytes, SHA-256 `33e8b9062f6fb16e065d9e7b9692511d13347198621c06afcdb19689eb3e1b05`). The sample bill is a made-up image drawn for this app. This is an independent sample app, not made or endorsed by Tether or QVAC.
