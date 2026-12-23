# Photo search with Mistral-Multimodal-Embed-1B

Type how you remember a photo, such as **the guitar we left on the balcony chair**, and tap **Find**. The app ranks the photos by how well each one matches your words and shows the best match as the large tile at the top of the results. It runs [Mistral-Multimodal-Embed-1B](https://huggingface.co/litert-community/Mistral-Multimodal-Embed-1B) with LiteRT on the phone's CPU. After a one-time model download, indexing and search need no network: the app uses the network only to download the models.

It was tested on a Pixel 11 Pro. It needs Android 13 or newer on an arm64 phone.

## Before you install

- When you tap **Download models**, the app downloads about 2.4 GB of model files, once. Use Wi-Fi.
- The app comes with 195 sample photos and indexes them while it is open. On the Pixel 11 Pro, indexing took 39 minutes, a median of 11.4 seconds per photo. You can search as soon as some photos are indexed.
- Photos you add are copied into the app's private storage and indexed the same way. Uninstalling the app removes them, the models and the index.
- This is a debug build: while it is open it keeps the screen on, and it can show over the lock screen.

## Install

Download `photosearch-0.1-debug.apk` from the [release page](https://github.com/john-rocky/LiteRT-Models/releases/tag/photosearch-0.1). With the phone connected over USB debugging, run from the folder that holds the file:

```bash
adb install photosearch-0.1-debug.apk
```

Or open the file on the phone and allow installs from that source. Then open **Photo Search** and tap **Download models**.

## When it does not work

- If the download stops or a file does not match its expected SHA-256, the **Download models** button comes back. Tap it again; files that already match are kept.
- A phrase can be at most 144 tokens, counting the start and end tokens. A longer phrase shows a message when you search.
- Photos indexed after your search are not ranked until you search again. While the app is indexing, a progress bar and a count show how far it is.

## Use it

- Type a phrase and tap **Find**.
- The three leading photos show their cosine similarity to your phrase.
- The photo icon opens the Android photo picker to add your own photos. The **ⓘ** icon lists each sample photo's contributor and source page; tapping one opens its page.

## Speed

On a Pixel 11 Pro in airplane mode, with all 195 sample photos indexed, four searches started from the command line took 0.56 to 0.96 seconds as the app measures it, from the text model's call to the end of ranking; the screen shows these times rounded, as "Found in 0.6 s" or "Found in 1.0 s". The text model takes almost all of it.

| Phrase | Top photo | Search time |
|---|---|---|
| eggs Benedict on the polka dot plate | eggs Benedict on a polka dot plate | 0.96 s (first search), 0.56 s (repeated) |
| the fried egg on my stack of pancakes | pancakes with a fried egg | 0.56 s |
| the guitar we left on the balcony chair | a guitar on a balcony chair | 0.56 s |

In a separate screen recording, the first search after the app started showed its result about 3.4 seconds after the tap on **Find** (the app's own timer, which does not count loading the text model, showed 1.1 s), and two later searches about 0.6 seconds after it.

## Launch from the command line

```bash
adb shell am start -n com.johnrocky.photosearch/.MainActivity \
  --es query "'the guitar we left on the balcony chair'" --ez autostart true
```

- `query` (string): the phrase to search for. The double and single quotes keep the phrase in one piece on the phone's shell.
- `autostart` (boolean): waits until every photo is indexed and its thumbnail is loaded, shows the unsorted grid for a moment and then searches.
- `from_current` (boolean): with `autostart`, keeps the current result on screen, if there is one, instead of starting from the unsorted grid.

When the result of a search started this way is on screen, the app writes a JSON record with the phrase, the phone model, the top ten photo IDs with their scores and the search times in milliseconds. It appends the record to `files/take.jsonl` in the app's private storage and logs it under the tag `PhotoSearchTake`, which any app with logcat access can read.

## Build

Use JDK 17 and Android SDK 36 with build-tools 36.0.0. From this folder:

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

A build signed with your own debug key cannot replace the release APK: uninstall it first.

## How it works

- LiteRT 2.2.0 runs the model's text and vision parts on four CPU threads. Both return a vector of 1,024 numbers. The app checks every model file against its [expected SHA-256](app/src/main/assets/models.tsv) before it opens it.
- A search turns the phrase into a vector and ranks the stored photo vectors by cosine similarity.
- The tokenizer reads the model's `tokenizer.json` and adds the start and end tokens; the phrase is padded to 144 tokens with a matching attention mask.
- Each photo is scaled so its long edge is 448 pixels, and both sides are rounded up to multiples of 28. A patch mask tells the vision part which patches hold the photo.
- Photo vectors are stored in SQLite, keyed by the SHA-256 of the photo file, so the same file is not indexed twice.

## Tests

`./gradlew :app:testDebugUnitTest` runs the JVM tests. Some of them need reference files that are not in this repository, so from a fresh checkout those tests fail. On a Linux machine, `tools/compare.py` checked the vectors made from the app's Kotlin tokenizer and photo preprocessing against vectors saved from an earlier run of the model on the same photos and phrases: all 195 photo vectors and 40 phrase vectors matched, each with a cosine similarity of at least 0.99999.

## Photo credits

The 195 sample photos come from the [WordPress Photo Directory](https://wordpress.org/photos/), where each one is published under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). They are stored with a 1,080-pixel long edge. [photos.tsv](app/src/main/assets/photos.tsv) lists each photo's page, contributor, licence and SHA-256. It has 200 rows; the five marked "excluded by ID" are not in the app.

## Licence

The app is under this repository's MIT licence. The model is [Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) by Mistral AI, under the Apache 2.0 licence; the LiteRT files the app downloads are published by litert-community under the same licence. This app is an independent sample and is not made or endorsed by Mistral AI.
