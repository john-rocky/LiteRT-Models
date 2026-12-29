# Flyer to Calendar with Ternary-Bonsai-2-2B

Choose a photo of a flyer, and the app fills in the title, date, time and place of the event. A photo of a schedule (one sheet with several events, such as a concert season) becomes a list. Tap **Add to calendar**, or **Add all** for a list, and your calendar app opens with the events filled in. Nothing is saved until you save it there.

It makes mistakes, so check every entry before you save it. Most often the title or the place is wrong: a letter is misread, or another line is taken. An event of a schedule can be missing, and an extra hour or date on the sheet can become an event of its own (`Grandstands open at 6 PM`, `Coupon expires 3/31`). A weekly event is entered only once. For an event that runs longer than a week, you get only the first day. A list has at most 12 entries. The app is made for flyers and schedules in English. If it finds no date, there is nothing to add.

To add only one event of a list, tap it first. If no app on your phone takes a whole list, the app says so, and you add the events one at a time. We have seen **Add all** open a list in the Samsung calendar only.

On 100 made-up flyers with one event each, a Snapdragon Galaxy S26 got the date and time right on 88 and all four fields on 77. On 40 made-up schedules with 93 events, it got the date and start right for 73 events and all four fields for 43. An AI wrote these flyers and schedules without seeing the app or its code; we told it what counts as one entry. A computer drew them: none is a photo.

It runs Prism ML's [Ternary-Bonsai-2-2B](https://huggingface.co/litert-community/Ternary-Bonsai-2-2B) on the phone's GPU with LiteRT-LM 0.20.1. The model is inside the app, and the app has no internet permission. It was tested on a Snapdragon Galaxy S26 (Android 16, 12 GB of memory), where it used about 4.7 GB of memory after a schedule.

## Install

You need a phone with Android 12 or newer, an arm64 processor, a GPU with OpenCL and about 6 GB of free space (about 4 GB once you delete the download).

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/flyer-to-calendar-0.2) and download `flyer-to-calendar-0.2.apk` (1.7 GB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. If Android says that your phone is not allowed to install apps from this source, tap **Settings** and turn on the switch. Then tap **Install**.
3. Open **Flyer to Calendar**. The first start took 13 to 16 s on a Snapdragon Galaxy S26, later ones 8 to 11 s. Tap **Choose a photo**, or tap **Try a flyer** or **Try a schedule** for a made-up one.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

From a computer instead: download the APK there and run `adb install flyer-to-calendar-0.2.apk`.

## How it works

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) shows what the app makes of a flyer or a schedule, how we counted, and how long a photo takes on a Snapdragon Galaxy S26.

## Build it yourself

Run these commands in this directory, with JDK 17 and Android SDK 35 (`ANDROID_HOME` set to the SDK folder). `get_model.sh` downloads the model (1.7 GB) into the project and checks it.

```bash
bash get_model.sh
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the app from the release page is on the phone, run `adb uninstall io.github.johnrocky.flyertocalendar` before `adb install`: your build is signed with another key, and Android does not install it over the other one.

## License

The app and the model are under the Apache License 2.0. [NOTICE.txt](app/src/main/assets/licenses/NOTICE.txt) says where the model, the libraries that run it and the two example pictures come from.

Created using Bonsai by Prism ML.

This is an independent sample: Prism ML has not made, reviewed or endorsed the app.
