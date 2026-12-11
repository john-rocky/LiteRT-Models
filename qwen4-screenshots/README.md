# Qwen4 screenshot search (Mac, LiteRT-LM)

Ask one question about a whole folder of screenshots, such as "find the screenshot with my flight confirmation number". Every screenshot goes to the model in one prompt, and the page shows the one it names, with the answer. The model, Qwen4-35B-A3B, runs on your Mac with LiteRT-LM, and nothing is sent to another machine.

**Device:** a Mac with Apple Silicon and 36 GB+ memory, as the [model card](https://huggingface.co/litert-community/Qwen4-35B-A3B) asks. Tested on a Mac Studio (M4 Max, 128 GB) with 150 screenshots in one folder. You also need Python 3, `uv` (the model card also gives a pip install) and disk space for the 29.4 GB model file and the caches LiteRT-LM writes next to it on the first GPU load.

## Run

1. Start the model server once and leave it running. The `echo` line replaces `~/.litert-lm/config.json`; if you already have one, set those values in it instead. `max_num_tokens` is how long a prompt (with its answer) may be; more screenshots need a bigger value and more memory.

   ```bash
   uv tool install litert-lm-nightly
   litert-lm import --from-huggingface-repo=litert-community/Qwen4-35B-A3B qwen4-35b-a3b.litertlm qwen4-35b-a3b
   mkdir -p ~/.litert-lm
   echo '{"default": {"backend": "gpu", "vision_backend": "gpu", "max_num_tokens": 131072}}' > ~/.litert-lm/config.json
   litert-lm serve
   ```

2. In another terminal, get this folder and point it at your screenshots:

   ```bash
   git clone --depth 1 --filter=blob:none --sparse https://github.com/john-rocky/LiteRT-Models
   cd LiteRT-Models && git sparse-checkout set qwen4-screenshots && cd qwen4-screenshots
   python3 server.py ~/Desktop/Screenshots
   ```

   Open the address it prints, type your question and press **Ask**.

## When it does not work

- **`Failed to modify graph with delegate` on the first question:** the disk is too full for the cache the GPU writes next to the model on its first load (about 18 GB for this model). Free space and ask again.
- **The answer stops or the server errors on a big folder:** the screenshots together are longer than `max_num_tokens`. Raise it in step 1 and restart `litert-lm serve`, or copy fewer screenshots into a new folder.
- **The page says the model named a file that is not in the folder:** the model made up a name. Ask again with more words from the screenshot you want (the app, the place, the date).
- **A wrong screenshot or a wrong number:** the model can misread small text. Open the screenshot before you rely on what it shows.
- **HEIC or PDF files:** the page reads `.png`, `.jpg` and `.jpeg` only. Save them as PNG or JPEG first.

## How it works

- `server.py`: serves the page, makes a JPEG of each screenshot with its long side at 768 px (once per file, in `~/.cache/qwen4-screenshots`), sends all of them with your question to `litert-lm serve` (OpenAI-compatible chat completions) as one message, and passes the answer to the page as it streams. It also reads the bytes it and the model server send to other machines (`nettop`: their TCP and UDP flows, loopback left out), which the page shows.
- `page/index.html`: shows the folder as a grid, then the screenshot the answer names, large, with the answer under it.
