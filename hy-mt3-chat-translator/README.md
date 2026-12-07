# Hy-MT3 Chat Translator

This Android app translates a chat between Chinese and English offline on your phone with Hy-MT3-1.8B and LiteRT-LM.

## Phone and installation

Use an arm64-v8a phone running Android 12 or newer.

Tested on a Pixel 11 Pro in airplane mode: both example translations matched the Linux CPU output.

Connect the unlocked phone by USB and authorize USB debugging. With JDK 17 and Android SDK 36 installed, run this from the repository root.

```sh
cd hy-mt3-chat-translator/android
./gradlew :app:installDebug
```

## Get the model

Open **Chat Translator → Settings → Download model** while online. The app downloads the int8 model from a pinned Hub revision and verifies all 1,827,115,008 bytes before opening it. Its SHA-256 is `3f85ee21ad6b1b86991a5510ec4669098cea54763a9c46b6aad4d8936d265963`. [Pinned download URL](https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/e5979123dc5c341fe7a1247585aa62109ee3b92b/Hy-MT3-1.8B_int8.litertlm)

For a debug build, you can also copy the model over USB. Open the app once and wait for **Verify local file** in Settings. On your computer, download the model from the Hub and run the command below from the directory containing the downloaded file. Then tap **Verify local file** on the phone. [Download Hy-MT3-1.8B_int8.litertlm](https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/e5979123dc5c341fe7a1247585aa62109ee3b92b/Hy-MT3-1.8B_int8.litertlm)

```sh
adb push Hy-MT3-1.8B_int8.litertlm /storage/emulated/0/Android/data/com.hymt3.chattranslator/files/models/Hy-MT3-1.8B_int8.litertlm.incoming
```

## When it does not work

- Leave room for the model, the app and the runtime cache. Tap **Download model** to resume an interrupted download. If verification fails, download the file again.
- If the GPU cannot initialize, the app tries the CPU. You can also choose **CPU** in Settings. Shared messages wait until the engine is ready.
- If a passage is too long, its bubble keeps the original and shows an error. Split it into shorter passages.
- Share a plain-text selection from your messaging app. For text already on the clipboard, tap **Paste as incoming**.

## How it works

Share the landlord’s Chinese message to Chat Translator. Its English translation streams below the original. Type your reply in English and tap **Translate & copy**. The Chinese translation goes to the clipboard. Tap **Share** on the reply to send it to another app. Each bubble shows the elapsed time through its last text token. The green **Offline** badge means Android sees no validated default network.

Settings pairs English with Chinese, Japanese, German, French, Korean, Hindi, Thai or Arabic. LiteRT-LM 0.20.0 starts a fresh conversation for each message and translates one message at a time. Greedy decoding reserves up to 512 of the 4,096 context tokens for the reply.

To play the bundled conversation in a debug build, run the following with the model installed.

```sh
adb shell am start -n com.hymt3.chattranslator/.MainActivity --ez autostart true
```

The app pauses on the incoming message, translates it, then types and sends the English reply. Each turn writes the same JSON record to private `files/take.jsonl` and the `HyMT3Chat` logcat tag. Alongside the text, direction, character and token counts, and first- and last-token timings, `backend` identifies the engine that opened. Both turns report that engine’s startup time in `engine_ready_ms`, including any GPU attempt before CPU fallback. Model file verification happens before this timer starts.

## License

The sample code and Tencent’s Hy-MT3 model use the Apache License 2.0. [Tencent’s model license](https://huggingface.co/tencent/Hy-MT3-1.8B/blob/3e6f986e50bc409f31168973183bf653b236174d/LICENSE.txt) · [Hy-MT3-1.8B model card](https://huggingface.co/litert-community/Hy-MT3-1.8B)
