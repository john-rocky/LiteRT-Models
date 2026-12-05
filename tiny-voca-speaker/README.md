# Tiny Voca

Tiny Voca is an Android app that speaks typed English text on your phone's CPU and saves the speech as an alarm sound.

Checked on: a Pixel 11 Pro with Android 17, from `adb install` to saving the speech as an alarm sound.

Install: download `tinyvoca-0.1-debug.apk` from the [Tiny Voca 0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/tinyvoca-0.1) and run `adb install tinyvoca-0.1-debug.apk`. The app needs an arm64-v8a phone with Android 8.0 or newer. Saving alarm sounds needs Android 10 or newer.

1. Open Tiny Voca and type English text in the **English text** field.
2. Choose **F2 · Female** or **M2 · Male**, and tap **Speak** to hear the text.
3. When playback ends, tap **Save as alarm sound**. The app saves the speech as a WAV file in each of the phone's Alarms and Music folders, titled with up to the first 60 characters of your text.
4. In the phone's Clock app, open an alarm and tap **Sound**. Pick the sound you just saved, go back to the alarm, and tap **Save**.

The model and its pronunciation data are inside the APK, so the app needs no network connection. [Model card](https://huggingface.co/litert-community/tiny-voca)

## Build from source

Build with JDK 17 and Android SDK platform 36. Run this command from the `tiny-voca-speaker` folder.

```sh
java -classpath gradle/wrapper/gradle-wrapper.jar org.gradle.wrapper.GradleWrapperMain :app:assembleDebug
```

Each build first downloads any file listed in `app/speech_assets.json` that is missing from `app/speech-assets`. It then checks each listed file against its SHA-256, and the build stops if one does not match.

The APK it builds is `app/build/outputs/apk/debug/app-debug.apk`.

## Source and license

The model is the LiteRT version of [n4ze3m/tiny-voca](https://huggingface.co/n4ze3m/tiny-voca), under the Apache License 2.0. The pronunciation data is derived in part from the CMU Pronouncing Dictionary, whose terms are in `app/speech-assets/phonemizer/LICENSE.cmudict`.
[Apache License 2.0](LICENSE) · [NOTICE](NOTICE)
