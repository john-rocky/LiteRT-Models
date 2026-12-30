# Converting TinyASR to LiteRT

We ran it on Linux, on x86-64 processors with AVX2, with Python 3.12. One pack took 8 to 15 minutes and 5 GB of memory with 24 threads.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python convert.py ja out/ja
```

The first argument is a folder name under [`checkpoints/float32`](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/checkpoints/float32) of the original. The script downloads two forms of the same pack at a fixed commit. The 32-bit weights go into the file for a GPU. The files for a CPU hold most of the author's 4-bit weights as they are. Their other matrices have 8 bits with one scale for each row, so some of them are rounded again. The small convolutions keep the 32-bit weights.

`zapformer.py` and `zipformer.py` are the two networks of TinyASR, written again from the author's training code (Apache-2.0) in a form that a phone's GPU can run as a whole:

- Every window has a fixed length. The padding is marked by an input, not by a shape.
- In `zapformer.py`, the means over the past are one constant triangular matrix instead of a running sum, so no value grows with the length and 16-bit floats are enough. All layers of the same length share it.
- The relative positions are a constant table, and the shift between rows is a padding and two changes of shape.
- In `zipformer.py`, the correction of the convolution at the end of a sound is a small convolution over an end mark instead of a lookup.

The script compares the 32-bit files and the files for a CPU with the network and stops when they differ. It does not compare `encoder_fp16.tflite`.

To hear your own files, take [`tinyasr.py`](https://huggingface.co/litert-community/TinyASR/blob/main/tinyasr.py): `python tinyasr.py --pack out/ja ja recording.wav`. The app takes only files with the sizes that stand in `app/src/main/assets/packs.json`: write yours there, build the app, start it once, and put the folder into `/sdcard/Android/data/com.tinyasrlive/files/`.
