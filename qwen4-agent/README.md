# Qwen4 Downloads agent (Mac, LiteRT-LM)

A local agent that tidies a copy of your Downloads folder. The model decides which images to open, sorts the files into folders, renames receipts by date and shop, and writes `expenses.csv`. The model, Qwen4-35B-A3B, runs on your Mac with LiteRT-LM, and the agent talks only to that local model server.

**Device:** a Mac with Apple Silicon and 36 GB+ memory, as the [model card](https://huggingface.co/litert-community/Qwen4-35B-A3B) asks. Tested on a Mac Studio (M4 Max, 128 GB). You also need Git, Python 3, `uv` (the model card also gives a pip install) and disk space for the 29.4 GB model file, the caches LiteRT-LM writes next to it on the first GPU load (18.4 GB on the test Mac) and the copied files.

## Run

1. Start the model server once and leave it running (these commands are from the model card). The `echo` line replaces `~/.litert-lm/config.json`; if you already have one, set those two backends in it instead.

   ```bash
   uv tool install litert-lm-nightly
   litert-lm import --from-huggingface-repo=litert-community/Qwen4-35B-A3B qwen4-35b-a3b.litertlm qwen4-35b-a3b
   mkdir -p ~/.litert-lm
   echo '{"default": {"backend": "gpu", "vision_backend": "gpu"}}' > ~/.litert-lm/config.json
   litert-lm serve
   ```

2. In another terminal, outside your Downloads folder, get this folder without the repository's other samples and run it:

   ```bash
   git clone --depth 1 --filter=blob:none --sparse https://github.com/john-rocky/LiteRT-Models
   cd LiteRT-Models && git sparse-checkout set qwen4-agent && cd qwen4-agent
   python3 tidy.py ~/Downloads
   ```

   A page opens in your browser (if it does not, open the address the script prints). Press **Run**.

Your Downloads folder is not changed. Up to 60 of the most recently modified files at its top level (hidden files and subfolders are skipped) are copied, as APFS clones when they can be, and the agent works on the copy. The result is in `qwen4-tidy-runs/<time>/work/Downloads`, under the folder you ran the script from.

## When it does not work

- **"No model server answered":** start `litert-lm serve` (step 1) and check that `curl http://127.0.0.1:9379/v1/models` lists `qwen4-35b-a3b` as a model `id` (on another port, use that port). If your server is on another port of this Mac, pass it, for example `python3 tidy.py ~/Downloads --server 127.0.0.1:9380`.
- **Big folders:** only the `--limit` most recently modified files at the top level are taken (default 60). Each image the model looks at makes its prompt longer.
- **Wrong rows:** the model can misread a receipt or leave one out of `expenses.csv`. At the end, the page shows each row of `expenses.csv` next to an image it picks by the row's date and shop name. The pick is a guess and can be wrong or missing, so open the receipt itself when in doubt. A receipt left out has no row, so also check that every receipt has one.

## How it works

- `agent.py`: the agent loop. It talks to `litert-lm serve` (OpenAI-compatible chat completions with tools). Its tools are `list_dir`, `view_image`, `read_text`, `make_dir`, `move_file` and `write_file`; their paths must stay inside the copy, and `view_image` keeps the resized image it sends in the run's `.img` folder. Each image goes to the model after its own file name. Each tool call runs as soon as the model writes it.
- `server.py`: serves the page, starts the agent when you press Run, and passes its steps to the page. It reads two values from macOS: the Mac's GPU use (`ioreg`), and the bytes the model server and the agent send to other machines (`nettop`, sampled: their TCP and UDP flows, loopback left out).
- `tidy.py`: copies the newest files, starts `server.py` and opens the page (`page/index.html`).

The receipts in the demo video: [CREDITS.md](CREDITS.md).
