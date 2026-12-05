# Hy-MT3 Offline Translator

Offline Translator is an Android app that translates text on your phone with Hy-MT3-1.8B and LiteRT-LM, between English and one of Chinese, Japanese, German, French, Korean, Hindi, Thai or Arabic, in either direction.

Checked on a Snapdragon Galaxy S26 with Android 16: after `adb install` and the model download over Wi-Fi, the app translated with airplane mode on and Wi-Fi off.

Install: download `hymt3-0.1-debug.apk` from the [Hy-MT3 Offline Translator 0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/hymt3-0.1) and run `adb install hymt3-0.1-debug.apk`. The app needs an arm64-v8a phone with Android 12 or newer.

1. Open Offline Translator while the phone is online and tap **Download model** (a one-time 1.83 GB download).
2. When "Preparing translation…" is gone, choose the languages in **From** and **To**.
3. Type or paste text into **Original**, or share text to Offline Translator from another app, then tap **Translate**.
4. Tap **Copy** or **Share** to use the translation.

[Model card](https://huggingface.co/litert-community/Hy-MT3-1.8B)

## When it does not work

- The download needs a network connection and at least 1.83 GB of free space. If it stops, tap **Download model** again; it can continue where it stopped.
- "The local model could not be verified": tap **Download model** to fetch the file again.
- "The GPU could not start": open **Settings** in the app, choose **CPU**, and try again.
- "This text is too long. Select a shorter passage.": translate the text in parts.

## Build from source

Run this command from the `android` folder, with JDK 17, the Android SDK and the phone connected.

```sh
./gradlew :app:installDebug
```

A debug build, such as the release APK, can also take a model file that you copy to the phone with adb:

1. Open the app while it has no model, and wait until **Download model** and **Verify local file** show.
2. Download [`Hy-MT3-1.8B_int8.litertlm`](https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/e5979123dc5c341fe7a1247585aa62109ee3b92b/Hy-MT3-1.8B_int8.litertlm) and run this from its folder:

   ```sh
   adb push Hy-MT3-1.8B_int8.litertlm /storage/emulated/0/Android/data/com.google.ai.edge.examples.offline_translator/files/models/Hy-MT3-1.8B_int8.litertlm.incoming
   ```

3. Tap **Verify local file**.

## License

The sample code is under the Apache License 2.0. Hy-MT3 is Tencent's model, licensed under Apache-2.0 ([LICENSE.txt](https://huggingface.co/litert-community/Hy-MT3-1.8B/blob/main/LICENSE.txt)).
