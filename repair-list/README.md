# Repair List

Photograph what is broken, add a voice note (where, who fixes it, by when), and [MiniCPM-o 5.5](https://huggingface.co/litert-community/MiniCPM-o-5_5) writes a repair list on your Mac.

The list says **Nothing broken seen** for undamaged things, and sometimes for broken ones.

The list can be wrong: read it before you send it.

## What you need

A Mac with an Apple M chip and at least 48 GB of memory (estimated; tried only on an M4 Max with 128 GB), 19.5 GB of disk, and Chrome.

Photos and notes stay on your Mac.

## Start it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). In a new Terminal window, run:

```bash
curl -L https://github.com/john-rocky/LiteRT-Models/archive/refs/heads/main.tar.gz | tar -xz --strip-components 1 LiteRT-Models-main/repair-list
bash repair-list/start.sh
```

The first start downloads the model, with a progress bar. When the Terminal says **Ready**, open http://localhost:8000 in Chrome. Press **Try the example**, then **Write the list**. On the M4 Max, this takes 7.5 s, about as long as the three notes play. The first list after a start takes 10–25 s more.

Control + C stops it; `bash repair-list/start.sh` starts it again.

To get the disk space back, delete `~/.litert-lm/models/MiniCPM-o-5_5/` and `~/.litert-lm/cache/huggingface/litert-community/MiniCPM-o-5_5/`.

## Your own files

Press **Clear**, then drop in photos (JPEG, PNG, WebP) and voice notes (WAV, M4A, MP3, FLAC, at most 30 seconds). Name a pair alike: `1.jpg`, `1.wav`. Tried only in English.

Or press **Record: where, who, by when** (tried only with a simulated microphone).

Photograph from close by: the model sees 896×896 pixels.

Press **Copy list** before closing: the page keeps nothing.

Turn iPhone HEIC photos into JPEG, in their folder (`IMG_1.HEIC` stays, `IMG_1.jpg` is added):

```bash
sips -s format jpeg *.HEIC --out .
```

## How it works

The page sends the note to `litert-lm serve` and gets its words. Then it sends photo and note and gets the row.

## Our trial

20 photos not used to build the page, with 10 notes that were (a computer's voice):

- 10 broken: damage named right in 7, wrong in 1, missed in 2.
- 10 undamaged: **Nothing broken seen** in all.
- Where: right in 20 of 20. Who: 18 of 20. By when: 20 of 20.

## License

Page: Apache 2.0. Model: OpenBMB's, Apache 2.0. Example photos: [photos-public-domain.com](https://www.photos-public-domain.com), public domain. Voice: Kokoro-82M, Apache 2.0.

The page is not made or endorsed by OpenBMB or Google.
