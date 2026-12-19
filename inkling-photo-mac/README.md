# Inkling-2-Mini photo questions for Mac, on the Mac's GPU

**This is a personal project, not a Google product.**

A local web page where you put in a photo, type a question, and [Inkling-2-Mini](https://huggingface.co/litert-community/Inkling-2-Mini) answers beside the photo. The model runs on the Mac's GPU through Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime. 

![The page after a question about the example receipt](screenshot.jpg)

```bash
git clone --depth 1 https://github.com/john-rocky/LiteRT-Models.git
cd LiteRT-Models/inkling-photo-mac
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-app.txt huggingface_hub
.venv/bin/hf download litert-community/Inkling-2-Mini Inkling-2-Mini_mixed_int4_moe_gpu.litertlm --local-dir ~/models
.venv/bin/python inkling_photo.py --model ~/models/Inkling-2-Mini_mixed_int4_moe_gpu.litertlm
```

The page opens at http://127.0.0.1:8766/. Drop a photo on the left, or click there to choose one, then press **Ask**. `examples/receipt.jpg` is a receipt drawn for this sample; the shop does not exist.

## When it goes wrong

Small print can be misread. Check every figure in an answer against the picture. On `examples/receipt.jpg`:

- **"How much did I pay, and how much did the member discount save me?"**, answered 8 times over three starts of the program, every time with the same figures: 23.02 paid, 2.56 saved and the 25.58 subtotal, as printed.
- **"List what I bought with each price, then the total I paid."**, answered 3 times over two starts. Every answer gives the six items, their prices, the subtotal, the discount and the total as printed, with one figure wrong: it gives the oat milk as "2 × 2.40", where the receipt prints "2 x 2.49".

Asking the same question again gave the same answer every time, so asking again does not fix a misread.

Limits the program sets:

- One picture and one question at a time. Each question starts a new conversation: the model does not see earlier questions or answers. A second question sent while the model is answering gets "The model is busy with another question."
- A picture file larger than 20 MiB is refused.
- A reply has at most 1,024 tokens, and the model's thinking counts toward them: when the limit runs out during the thinking, the answer comes back empty. `--no-think` turns the thinking off.

Keep the LiteRT-LM version in `requirements-app.txt` (`litert-lm-nightly` 0.21.0.dev20261213). The model card reports that with `litert-lm` 0.20.1 the model file replies with only `!` characters.

## What you need

- An Apple Silicon Mac. Tested on a Mac Studio M4 Max (128 GB) with macOS 27.0. No other Mac was tried.
- Python 3.12 (tested with 3.12.13), and a browser for the page.
- About 37 GB of free disk: 19.91 GB for the model file and 17.01 GB of cache files, which LiteRT-LM writes next to the model file.

## How it works

- **Pictures are padded to a square**, with black at the right and bottom, before they reach the model. The model card reports that LiteRT-LM 0.19.2 stretched every picture to 640 × 640 without keeping its proportions.
- **What stays on the Mac:** the page, the model and your pictures. The page is served on 127.0.0.1 only. The picture is written to a temporary file for the model and deleted after the answer.

## Options

```
--model FILE       the .litertlm file (required): Inkling-2-Mini_mixed_int4_moe_gpu.litertlm
--port N           default 8766
--no-think         turn the model's thinking off
```

Set the environment variable `NO_BROWSER=1` to start without opening a browser.
