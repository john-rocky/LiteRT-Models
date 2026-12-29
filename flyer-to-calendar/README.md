# Flyer to Calendar with Ternary-Bonsai-2-2B

Choose a photo of a flyer or poster, and the app fills in the title, date, time and place of the event. Tap **Add to calendar**, and your calendar app opens with a new event filled in. Android may ask which calendar app to use. Nothing is saved until you save it there.

It makes mistakes, so check the four fields before you save. A title over several lines can come out short, and the place is wrong most often. If a photo shows several events, you get only one. For an event over several days, you get only the first day. It is made for flyers in English. If it finds no date, there is nothing to add.

On 15 old theater posters that print a date, a Snapdragon Galaxy S26 got all 15 dates, 14 titles (four of them not exact), 12 places and 7 of the 8 printed times right. We made the app's rules while looking at the model's answers for these posters, so this is not a test on new ones.

It runs Prism ML's [Ternary-Bonsai-2-2B](https://huggingface.co/litert-community/Ternary-Bonsai-2-2B) on the phone's GPU with LiteRT-LM 0.20.1. The model is inside the app, and the app has no internet permission. It was tested on a Snapdragon Galaxy S26 (Android 16, 12 GB of memory), where it used 4.6 GB of memory.

## Install

You need a phone with Android 12 or newer, an arm64 processor, a GPU with OpenCL and about 6 GB of free space (about 4 GB once you delete the download).

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/flyer-to-calendar-0.1) and download `flyer-to-calendar-0.1.apk` (1.7 GB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. If Android says that your phone is not allowed to install apps from this source, tap **Settings** and turn on the switch. Then tap **Install**.
3. Open **Flyer to Calendar**. The first start took about 13 s on a Snapdragon Galaxy S26, later ones about 7 to 9 s. Tap **Choose a photo**, or tap **Try an example** for a made-up flyer.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

From a computer instead: download the APK there and run `adb install flyer-to-calendar-0.1.apk`.

## How it works

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) shows how the app picks the four fields, how we counted, and how long a flyer takes on a Snapdragon Galaxy S26.

## Build it yourself

Run these commands in this directory, with JDK 17 and Android SDK 35 (`ANDROID_HOME` set to the SDK folder). `get_model.sh` downloads the model (1.7 GB) into the project and checks it.

```bash
bash get_model.sh
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the app from the release page is on the phone, run `adb uninstall io.github.johnrocky.flyertocalendar` before `adb install`: your build is signed with another key, and Android does not install it over the other one.

## License

The app and the model are under the Apache License 2.0. [NOTICE.txt](app/src/main/assets/licenses/NOTICE.txt) says where the model, the libraries that run it and the example flyer come from.

Created using Bonsai by Prism ML.

This is an independent sample: Prism ML has not made, reviewed or endorsed the app.
