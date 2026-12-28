# Voice Isolator for Android

An Android app that isolates the main voice in a recording and turns down background noise, music and quieter voices. It runs Inworld's Voice Isolator model with LiteRT on the phone's GPU, with a CPU fallback. After the first setup it needs no network as long as both downloaded model files stay on the phone.

Version 0.3 was tested on a Galaxy S26 (SM-S942Q, Snapdragon, Android 16). Version 0.2, with the same models, was also tested on a Pixel 11 Pro (Android 17).

## Before you install

- The first use needs a network connection and about 550 MB of free space. The models are not in the APK. The app downloads two model files from [litert-community/voice-isolator](https://huggingface.co/litert-community/voice-isolator/tree/4b7c5692eaf5363712de74e842e2c79c90d8a28f).
- After that download, the app works offline as long as both model files stay on the phone (version 0.1 was tested in airplane mode).
- The APK is for arm64-v8a phones with Android 12 (API 31) or newer.
- The model needs a lot of memory: in the [model card's](https://huggingface.co/litert-community/voice-isolator/blob/4b7c5692eaf5363712de74e842e2c79c90d8a28f/README.md) Galaxy S26 GPU measurement, the phone's available memory fell by 3.46 GB.

## Install

Download `voiceisolator-0.3-debug.apk` (22 MB) from the [voiceisolator-0.3 release](https://github.com/john-rocky/LiteRT-Models/releases/tag/voiceisolator-0.3) and install it with adb:

```bash
adb install voiceisolator-0.3-debug.apk
```

If version 0.2 is on the phone, add `-r` to keep its recordings and downloaded models.

To check the download, put `voiceisolator-0.3-debug.apk.sha256` from the same release next to it and run `shasum -a 256 -c voiceisolator-0.3-debug.apk.sha256`.

## When it does not work

The app stayed open in each of these cases on the Galaxy S26.

- **No network on the first launch.** The app shows the download error, for example `Unable to resolve host "huggingface.co": No address associated with hostname`, and a **Retry setup** button. With the network back, **Retry setup** downloaded both models and the app was ready 55 s later.
- **A file Android cannot decode**. Given 65,536 random bytes, the app showed `Failed to instantiate extractor.` and a **Retry setup** button. Open another recording.

## Use it

1. In the header menu, choose **Examples** and tap **Talking over music**. You can also choose **Pick recording** or **Record**, or share audio from another app. Recordings must be 120 seconds or shorter.
2. Tap **Original** to hear the recording, then tap **Isolate voice**. The recording plays on while the app works. The spectrogram fills in as the voice is isolated.
3. Compare **Original**, **Voice** and **Removed** on the same scale. Tap a row to play or stop it. The line under the header shows the recording length, processing time and whether the GPU or CPU ran.
4. Tap **Send** to share the voice as a 48 kHz WAV file. In the menu, **Save WAV** saves the voice and **Save removed WAV** saves the removed part.

Opened from the launcher the first time, the app opens **Talking over music**, and the status text shows the download progress. **Isolate voice** turns on when the model is ready. Before that, the app compiles the model for the GPU, or, if the GPU cannot set it up, prepares the CPU model. The model card measured this step at 19–24 s on the Galaxy S26; with version 0.3 and the models already downloaded, the Galaxy S26 was ready about 40 s after the app started.

**About** in the menu shows the credits. Recordings and results stay on the phone unless you share or save them.

## Speed

Measured by the app (version 0.3) on the GPU, after the model was ready, for **Talking over music** (7.4 s, one window). The time runs from the start of isolation until the cleaned audio is ready, before the result is drawn and saved. The app cleans a recording in 8 s windows (see [How it works](#how-it-works)).

| Phone | Time |
|---|---|
| Galaxy S26 | 4.6 s and 4.8 s (two runs, while the screen was recorded) |

Version 0.2 also isolated **Talking over music** on the Pixel 11 Pro GPU in one window.

Version 0.1 measured the other three examples on the Galaxy S26 with airplane mode on. Those runs were started [from the command line](#launch-from-the-command-line) with `input` and `autostart`.

| Example | Length | Windows | Time |
|---|---|---|---|
| `street-voice-note` | 7.4 s | 1 | 3.81 s |
| `street-reminder` | 9.6 s | 2 | 8.87 s |
| `wind-thanks` | 7.1 s | 1 | 4.86 s |

## Launch from the command line

Open the app once, so its private `files` folder exists. Set the media volume to zero: with `autostart` or `silent_play`, the app opens the recording only when it is zero. Then copy an audio file into that folder and start the app with it:

```bash
adb shell -T "run-as com.voiceisolator sh -c 'cat > files/clip.wav'" < clip.wav
adb shell am start -n com.voiceisolator/.MainActivity \
  --es input "$(adb shell run-as com.voiceisolator pwd | tr -d '\r')/files/clip.wav" --ez autostart true
```

- `input` (string): the full path of an audio file directly inside the app's `files` folder. The app opens it and waits for a tap.
- `autostart` (boolean): starts the isolation as soon as the model is ready. The rows then play no sound until the app is launched without `autostart` and `silent_play` or gets a shared file.
- `label` (string): shows a caption above the app header.
- `hide_timing` (boolean): hides the running timer and the time-axis labels. The ready screen still shows the recording's length, and the result headline shows no times. The app keeps this setting until you launch it with `--ez hide_timing false`.
- `silent_play` (boolean): the rows play no sound. A clock moves the playhead across the recording's length instead. The **Voice** clock also starts by itself when an isolation finishes while the app is on screen. When the clock starts, the app logs `PLAY_START <epoch_ms> <wav_path>`, so you can match the audio to a screen recording later.

Each recording you open gets its own private folder, `files/takes/<id>/`, with `original.wav`. After an isolation the folder also holds `voice.wav`, `removed.wav` and `record.json`. The JSON is also logged under the `VoiceIsolator` logcat tag. It holds the input path or name, the audio length, the number of windows, the time of each model call, the total time and the backend. Use the folder from `voice_file` to copy the cleaned voice to your computer.

```bash
adb exec-out run-as com.voiceisolator cat 'files/takes/<id>/voice.wav' > voice.wav
```

## Build

Use JDK 17, Android SDK 36 and Android Build Tools 35.0.0. The Gradle wrapper uses Gradle 8.13. The project uses Android Gradle Plugin 8.13.2, Kotlin 2.4.0 and LiteRT 2.3.0 (`litert` and `litert-gpu`).

```bash
./gradlew --no-daemon :app:lintDebug :app:assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

Set `VOICE_DEBUG_STORE` to sign with an existing Android debug keystore.

## How it works

On first use the app downloads two files from the model repository at revision `4b7c5692eaf5363712de74e842e2c79c90d8a28f`. It checks the size and SHA-256 of each downloaded file before it keeps it in private storage.

| File | SHA-256 |
|---|---|
| voice_isolator_8s_rank_aligned_fp32.tflite | `a0709b051cfec5b2d31a82356e685522070562aaee7a1921df9c8e4c12d295b0` |
| voice_isolator_8s_fp32.tflite | `295a312c0d6a1c7d08a423c36396fae47df69122b1fbc9d69bb9afd3e2bbf147` |

The app compiles `voice_isolator_8s_rank_aligned_fp32.tflite` for the GPU once per app process, at the GPU's default precision and, from version 0.3, at low GPU priority, so that the phone can draw the screen while the model runs. If LiteRT cannot set it up on the GPU, the app runs `voice_isolator_8s_fp32.tflite` on the CPU with 8 threads. The status text then reads "Ready · CPU (8 threads) · GPU unavailable".

The model is called through its `serving_default` signature, with the inputs `spectrum` and `valid_frames` and the output `decoder_raw`. The pure Kotlin `:host` module does the steps around the model. It follows the publisher's offline package: STFT, the complex correction, inverse STFT, crossfades between windows, channel mixing, Kaiser resampling to 48 kHz, and WAV reading and writing. The app and the JVM tests both call its `Host.enhance` method.

A recording is cut into 8 s windows that start 6 s apart, except the last, which ends at the last sample. A recording of 8 s or less is one window and keeps its own length. WAV files opened from **Examples**, by sharing or by `input` are read directly when the app's WAV reader supports their encoding. Other files, and every file opened with **Pick recording**, go through Android's media decoder.

## Tests

These checks were made with version 0.1. On the Galaxy S26, the app's GPU output for two of the publisher's demo clips and one of its test clips was compared with the publisher's PyTorch output for the same clips. The SI-SDR was 52.51–53.71 dB; the check passes at 20 dB or more per clip.

For the three examples of version 0.1, the cleaned voice was compared with the clean synthesized speech before the noise was added: the SI-SDR rose from −4.98 to 21.88 dB for `street-voice-note`, from 3.01 to 24.65 dB for `street-reminder` and from −0.09 to 13.15 dB for `wind-thanks`. This SI-SDR uses one least-squares scale over the whole clip, without mean removal, the same formula as `scripts/compare_take.py`.

The JVM tests compare the Kotlin host with the publisher's package on 17 clips. In version 0.1, five of its ten tests needed files that are not in this folder: the publisher's 17 input clips (its `demo/examples` and the two `tests/fixtures` inputs), its offline checkpoint, `voice_isolator_8s_fp32.tflite`, and reference outputs made with the publisher's package, their manifest and two helper modules that `scripts/golden.py` imports (`host.py` and `common.py`). Without them those tests fail. `scripts/golden.py` builds the expected values from these files with the publisher's package at commit `c73b3fab81a870410cbac50d2f05f25edc4d10aa`, PyTorch, torchaudio, NumPy, SoundFile and ai-edge-litert 2.3.0. It first checks the publisher's output for each clip against the reference, with a 60 dB floor.

The JVM tests then check the STFT values, the frame masks, the final voice (at least 20 dB SI-SDR per clip), the WAV round trip, resampling from 44.1 and 16 kHz, and stereo mixing. Robolectric tests cover model readiness, queued isolation, recreating the activity, a gesture that spans a change of the selected recording, and, from version 0.3, a recording that plays on while its voice is isolated.

## Credits and licence

This is an independent sample app. It is not made or endorsed by Inworld AI. Its audio decoding loop comes from the [CMGAN Android sample](../cmgan/) in this repository.

Voice Isolator code and weights are by Inworld AI under the Apache License 2.0. The Kotlin host follows the publisher's offline package at commit `c73b3fab81a870410cbac50d2f05f25edc4d10aa`. LiteRT conversion by litert-community. [LICENSE](LICENSE) and [NOTICE](NOTICE) in this folder are the publisher's. [Publisher source](https://github.com/inworld-ai/voice-isolator/tree/c73b3fab81a870410cbac50d2f05f25edc4d10aa/src/inworld/voice_isolation)

The four examples were made for this app. The speech is synthesized with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0) from a made-up script. **Talking over music** uses the same voice note as `street-voice-note`; a script generated its music for this app, with no existing song. The street noise is a public-domain recording from Wikimedia Commons ([Sunday_in_the_city_street_noise1.ogg](https://commons.wikimedia.org/wiki/File:Sunday_in_the_city_street_noise1.ogg)). The wind noise is generated. **About** in the app lists the same sources.
