# Tiny Tools with Qwen3.5-4B

Type one sentence, and your phone makes a small working tool out of it.

The language model in the phone writes no program. Eight kinds of tools are already in the app. The app shows you four steps:

1. **Type one sentence:** `Leo's chores: dishes $1, dog walk $2, car wash $5`.
2. **The AI in this phone picks 1 of 8 tools:** here, the running total.
3. **It fills in the blanks:** names, prices, seconds. Here it writes:

   | Leo's chores | Amount |
   |---|---|
   | Dishes | $1 |
   | Dog walk | $2 |
   | Car wash | $5 |

4. **Use it:** the app draws a button for each line, and each tap adds that line's amount to the total.

To change a tool, tap **Change it** and type another sentence.

The other kinds are a timer, a counter, a random pick, a calculator, the days until a date, a checklist and dice. We tried 128 new sentences: 84 of the 96 that fit a kind became the tool that was asked for, and 25 of the 32 that fit no kind were refused. One request for a twelve-sided die and two six-sided ones became three twelve-sided dice, so check the tool.

[Qwen3.5-4B](https://huggingface.co/litert-community/Qwen3.5-4B) runs on the phone's GPU with LiteRT-LM 0.21.0 ([how it works](HOW_IT_WORKS.md)). Once the model is downloaded, the app needs no network and sends your words nowhere.

## Install

You need a phone with Android 12 or newer, an arm64 processor, a GPU with OpenCL and about 2.6 GB of free space. We tested it only in English, on a Snapdragon Galaxy S26 (12 GB of memory). The model's page advises phones with 8 GB against the GPU, which this app uses.

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/tiny-tools-0.1) and download `tiny-tools-0.1.apk` under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. If Android says that your phone is not allowed to install apps from this source, tap **Settings** and turn on the switch. Then tap **Install**.
3. Open **Tiny Tools** and tap **Download model · 2.4 GB**. Keep the app open. If the download stops, tap the button again.

On a Galaxy phone, [Auto Blocker](https://www.samsung.com/us/support/answer/ANS10003636/) stops apps from outside the stores, and commands over a USB cable, while it is on.

## Build it yourself

In this directory, with JDK 17 and Android SDK 36:

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

If the release app is on the phone, uninstall it first: your build is signed with another key. That also deletes your tools and the model.

## License

The app and Qwen3.5-4B by Qwen are under the Apache License 2.0. Qwen has not made, reviewed or endorsed the app.
