# Who Said What with Nemotron-3-Diarization and Nemotron 3.5 ASR

Open a recording of a meeting with everyone talking, tap **Who said what?**, and the app writes each line under the person who said it, in a color of their own. Tap a word to play from there. Tap a person at the top to read and play only their parts. Tap a name to change it.

It makes mistakes. People with similar voices can end up as one person, and a word next to a change of speaker can go to the wrong one. Overlapping voices stay mixed: where people talk over each other, words are missing. Names and numbers can be wrong. It works in English only.

In a test on a computer with four meetings of real people ([AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)), recorded with one microphone on the table, 60% of the spoken words were written correctly, and 98% of those stood under the right person.

It runs two NVIDIA models on the phone's CPU with LiteRT 2.3.0: [Nemotron-3-Diarization](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) tells up to eight people apart, and [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/litert-community/nemotron-3.5-asr-streaming-0.6b) writes the words. The models are inside the app, and the app has no internet permission. It was tested on a Snapdragon Galaxy S26 (Android 16). The released file also ran its built-in example on a Pixel 11 Pro (Android 17).

## Install

You need a phone with Android 12 or newer, an arm64 processor and about 4.5 GB of free space (3 GB once you delete the download).

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/who-said-what-0.2) and download `who-said-what-0.2.apk` (1.5 GB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. The first time, Android says that your phone is not allowed to install apps from this source: tap **Settings**, turn on the switch, then tap **Install**.
3. Open **Who Said What**. The first start takes a few seconds. Tap **Open a recording** and choose a sound or video file, or tap **Try an example** for a made-up 31-second meeting with computer-made voices, chosen so that every word comes out right.
4. Tap **Who said what?** and keep the app open while it writes.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

From a computer instead: download the APK there and run `adb install who-said-what-0.2.apk`.

## How it works

[HOW_IT_WORKS.md](HOW_IT_WORKS.md) shows how each word gets its person, how we counted, and how long the app took on a Snapdragon Galaxy S26.

## Build it yourself

Run these commands in this directory, with JDK 17 and Android SDK 35 (`ANDROID_HOME` set to the SDK folder). `get_models.sh` downloads the model files (1.46 GB) into the project and checks them.

```bash
bash get_models.sh
./gradlew :app:lintDebug :app:testDebugUnitTest :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the app from the release page is on the phone, run `adb uninstall io.github.johnrocky.whosaidwhat` before `adb install`: your build is signed with another key, and Android does not install it over the other one. This deletes the transcripts in the app.

## License

The app's code is under the Apache License 2.0, and both models are under the [OpenMDW License Agreement 1.1](app/src/main/assets/licenses/OpenMDW-1.1.txt). [NOTICE.txt](app/src/main/assets/licenses/NOTICE.txt) names where the models, the speech code and the example come from. `MelFrontend.kt` and `SpeakerCache.kt` are ports of code from [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache License 2.0).

This is an independent sample: NVIDIA has not made, reviewed or endorsed the app.
