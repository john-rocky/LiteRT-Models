# Speech Notes

Speech Notes is an Android app that transcribes a recording on your phone's CPU and saves the transcript as a `.txt` file.

Checked on: a Pixel 11 Pro with Android 17, from `adb install` to the saved transcript.

Install: download `speechnotes-0.1-debug.apk` from the [Speech Notes 0.1 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/speechnotes-0.1) and run `adb install speechnotes-0.1-debug.apk`. The app needs an arm64-v8a phone with Android 12 or newer.

1. Open Speech Notes, select `nemotron-3.5-asr-streaming-0.6b`, and choose **CPU**.
2. Tap **Audio File** and pick a WAV recording (PCM or float).
3. Tap **Transcribe**.
4. Tap **Save text** and choose where to save the `.txt` file in Android's document picker.

The first time you select the model in step 1, the app downloads 1.26 GB of model files from Hugging Face, so the phone needs a network connection. [Model card](https://huggingface.co/litert-community/nemotron-3.5-asr-streaming-0.6b)
In the check on the Pixel 11 Pro, transcribing and saving worked with no network connection once the model had loaded.

## Build from source

Run these commands from the `speech-notes` folder.

```sh
./scripts/fetch_prebuilt_libs.sh
./gradlew :app:assembleDebug
```

The first command downloads the prebuilt tokenizer library `libtokenizers_c.a` for arm64-v8a and x86_64 (about 37 MB each) from `google-ai-edge/litert-samples`, because this repository leaves it out.

## Source and license

Speech Notes is based on the speech recognition sample of `google-ai-edge/litert-samples` at commit `785f60ca` of [pull request #556](https://github.com/google-ai-edge/litert-samples/pull/556).
[Apache License 2.0](LICENSE) · [NOTICE](NOTICE)
