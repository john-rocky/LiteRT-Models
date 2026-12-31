# Cover First

Before you send a screenshot, this Android app can cover private details in it for you. Choose a screenshot, press **Cover private details**, and black bars cover names, addresses, phone numbers, e-mail addresses, order and booking numbers, codes and card numbers. The app has no internet permission, so the picture stays on the phone until you share it. It can miss something, so check the picture before you share it.

It needs Android 12 or newer on an arm64 phone. It was tried on a Snapdragon Galaxy S26 (Android 16) and a Pixel 11 Pro (Android 17).

## Install

You need about 2.6 GB of free storage. You can delete the downloaded file after the install.

1. On the phone, open the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/cover-first-0.1) and download `cover-first-0.1.apk` (859 MB) under **Assets**. If Chrome warns you, tap **Download anyway**.
2. Open the downloaded file. If Android says that your phone is not allowed to install apps from this source, tap **Settings** and turn on the switch. Then tap **Install**. If a Galaxy phone blocks the install, turn off **Settings > Security and privacy > Auto Blocker**, install the app, and turn it on again.
3. Open **Cover First**. The first start took about 6 seconds on the Galaxy S26, because the app copies and loads its models.

The models are inside the APK, so nothing is downloaded after the install.

## Use

1. Choose a screenshot in the app, or share one to the app.
2. Press **Cover private details**.
3. Check the picture. The bars turn see-through for about two seconds, so you can read what they cover, and then they are solid again. (With animations switched off on the phone, they stay solid.) Tap a line to cover it, or tap a bar to take it off.
4. Press **Share**. The app makes a new PNG in which the bars are solid black and part of the picture, even if you press it while they are see-through on the screen. Send that picture, not a screenshot of the app: a screenshot taken while the bars are see-through shows the words under them.

## When it does not work

- A private detail is still visible: the app can miss one. Tap its line to cover it.
- A tap does not cover a word: the app did not read that word, so it cannot cover it. Cover it in another editor before you send the picture.
- "Crop it, then choose it again" on screen: the picture's long side is more than three times its short side.
- Faces, QR codes and barcodes stay as they are. The app covers text only.
- It was tried with English screens only. Photos of paper, handwriting and other languages were not tried.

## How it works

Three models run on the phone's CPU with LiteRT 2.3.0:

| Job | Model |
|---|---|
| Reads the text | [PP-OCRv6-Small-LiteRT](https://huggingface.co/litert-community/PP-OCRv6-Small-LiteRT), PaddlePaddle's PP-OCRv6 Small |
| Finds private details | [LFM2.5-Encoder-350M-PII-Detector](https://huggingface.co/litert-community/LFM2.5-Encoder-350M-PII-Detector), Liquid AI's LFM2.5 Encoder 350M PII Detector, the int8 file |
| Finds people's names | [GLiNER2.5-Small-LiteRT](https://huggingface.co/litert-community/GLiNER2.5-Small-LiteRT), Fastino's GLiNER2.5 Small |

For the output of the private-details model, the app uses Liquid AI's own decoder, ported to Kotlin. It also has our own rules for some things the models miss: codes, half-hidden card numbers, the rest of an address, who speaks in a chat, and where a parcel was left.

The app starts reading when the picture opens. On the Galaxy S26, with the app already open, the bars were ready 0.6 to 0.9 seconds after a screenshot was opened (six readings of two screenshots).

## What it covered and what it missed

We tried the app on 39 made-up phone screens in English that it had never seen: chats, deliveries, bank messages, e-mails, bookings, tickets, and five screens with nothing private at all. An AI model wrote them, and they were drawn as screenshots.

- On 36 of the 39 screens, no private word stayed visible.
- On the other three screens, four words stayed visible: a car plate stuck to the car's name, an e-mail address broken over two lines (one word in the count), and a short pick-up code of two parts.
- About 6 in 100 words that were not private were covered too (59 of 986).

Four rules were added after this count: three for exactly these misses, and one for the place where a parcel was left. No new set of unseen screens has been counted since.

## Build it yourself

You need JDK 17 and the Android SDK (platform 35, build tools 35.0.0). From this folder:

```bash
bash get_models.sh
./gradlew :app:assembleRelease
```

`get_models.sh` downloads the 17 model files in `models.tsv` from Hugging Face (853 MB) and checks their SHA-256. Run it again if a download stops: the files that are right stay.

## Licenses

- The app's code, except the ported decoder: Apache-2.0.
- The ported decoder and the LFM2.5 Encoder 350M PII Detector: Liquid AI's LFM Open License v1.0, with a copy in [`licenses/`](licenses/). It allows commercial use only below 10 million US dollars of annual revenue (section 5).
- PP-OCRv6 Small and GLiNER2.5 Small: Apache-2.0.
