# MiniCPM5 coding agent for Mac: tries to fix failing tests, on the Mac's GPU

**This is a personal project, not a Google product.**

A local web page where [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) works on a copy of a Python project: it reads the code, runs commands, edits files and runs the tests, to make the failing tests pass. The model runs on the Mac's GPU through Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime. The page is served on 127.0.0.1 only, and the model's commands run in a macOS sandbox with no network. It needs an Apple Silicon Mac, Python 3.12 or newer and about 17 GB of free disk ([What you need](#what-you-need)).

![The page after a run on the bundled example (with --no-think)](screenshot.jpg)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-app.txt huggingface_hub
.venv/bin/hf download mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT MiniCPM5-15B-A2.5B_16k.litertlm --local-dir ~/models
.venv/bin/python minicpm5_agent.py --model ~/models/MiniCPM5-15B-A2.5B_16k.litertlm
```

The page opens at http://127.0.0.1:8765/. Press **Run** to try the bundled example, or put your own project's folder and test command in the boxes first.

It does not work on a project whose tests need the network or files in your home folder outside the project. Packages that are only in the project's `.venv` or `venv` are missing too: the copy leaves those folders out, and `python3` on the sandbox's `PATH` is macOS's `/usr/bin/python3`. A project with more than 50 MiB of files is refused (the folders the copy leaves out are not counted).

OpenBMB's original MiniCPM5 LiteRT-LM file holds 4,096 tokens. In our 4 runs of this app with it on the bundled example (`--context 4096 --gpu-cache off`, 2 with thinking on and 2 with `--no-think`), the model's last non-empty response came after 3 commands and stopped unfinished, then it gave two empty responses; at the end no project file had changed and the tests still failed. Use the 16,384-token file below.

## What you need

- An Apple Silicon Mac. Tested on a Mac Studio M4 Max (128 GB) with macOS 27.0, where top showed the app's process using up to about 6.4 GiB of memory with the GPU cache (about 14 GiB without it).
- Python 3.12 or newer (`requirements-app.txt` pins numpy 2.5.5, which needs it; the `/usr/bin/python3` of macOS 27.0 is 3.9.6; tested with 3.12.13), and a browser for the page. Put its name or path in place of `python3.12` in the first command above.
- About 17 GB of free disk: 8.3 GB for the model file and about 8 GB of GPU cache files, which LiteRT-LM writes next to the model file on the first start and reads on later starts.

## The model

The file is 8,288,837,552 bytes, sha256 `7f32ca272770e667507d30a600c4791b64199c34680baa443fcfffa0a35c7ccc` ([model card](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT)). Its weights are those of `sparse_mixed/minicpm5-sparse_mixed.litertlm` in OpenBMB's [MiniCPM5-15B-A2.5B-LiteRT](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-LiteRT). What differs for this app:

- **A 16,384-token context.** The file contents and test output the model reads with its commands, and its own replies, stay in the conversation (long outputs are shortened).
- **fp32 activations declared.** Without a declaration LiteRT-LM computes in fp16 on the GPU. fp16 cannot hold every token position past 2,048, and at fp16 this model copies lines out of long inputs far worse (the model card's checks).

## What the page shows

- **Task** (left): the project folder, what to do, and the command that runs the tests. The defaults run the bundled example, `examples/invoice_app`: five unit tests, all failing, with the bugs in `invoice/core.py`.
- **Tests** (left): the app runs the test command itself before the first step, after every step in which the model called a tool, and at the end, and shows the counts it reads from the `unittest` or `pytest` output (`?` when it finds none).
- **Steps** (left, and each step in the middle): the model's reasoning (folded when its text is done; click to open), the commands it runs and their output.
- **Changes** (right): the working copy's unstaged changes to the files git tracks (`git diff`), and **Download the patch**.

The model's edits happen on a copy of your folder in a temporary folder, made a git repository so the page can show the diff. To keep the fix, download the patch and apply it in your project with `git apply`.

## In our runs

On the bundled example, in each of 5 runs: the five failing tests passed, the model ended the run itself, and the final diff contained no changes to test files. The fixes differed between runs.

## How it works

- **The loop is this app's own, with [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6's SWE-bench prompts**: its system and task prompts, one `bash` tool, and its way to finish: the model runs a command whose output starts with `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`. The prompts say the shell is macOS and the project is the working copy. A run also ends after 30 steps (`--max-steps`), when the context window is full, on **Stop**, or on an error.
- **One conversation, one session.** The first prompt is rendered with MiniCPM5's own chat template (`prompts/minicpm5_chat_template.jinja`), with the `bash` tool declared. After every step the command output goes back as a tool response and the model continues in the same LiteRT-LM session, so the earlier steps stay in its context.
- **Thinking on.** Each step starts with the model's reasoning, as the template does by default. `--no-think` turns it off.
- **The sandbox.** Each command (the model's and the test command) runs as `bash -c` under macOS `sandbox-exec` with a profile that denies the network, denies reads of your home folder, and allows writes only to the working copy, the system's temporary folders and three device files (`/dev/null`, `/dev/tty`, `/dev/dtracehelper`). Commands see `/usr/bin`, `/bin`, `/usr/sbin`, `/sbin` and `/opt/homebrew/bin`. A command of the model is stopped after 60 seconds, the test command after 120.
- **The model on the GPU.** The engine runs on the GPU with fp32 activations and, by default, a 16,384-token context for the whole run. `--gpu-cache DIR` puts the GPU cache files elsewhere; `--gpu-cache off` turns them off (more memory in our runs: see [What you need](#what-you-need)).

## Options

```
--project DIR      the folder to work on (copied; default: examples/invoice_app)
--task TEXT        what to ask for
--test-cmd CMD     the command that runs the tests (default: python3 -m unittest -q)
--max-steps N      default 30
--context N        tokens of context for the whole run (default 16384, the file's maximum)
--no-think         turn MiniCPM5's thinking off
--gpu-cache WHERE  model (next to the model file, default), a folder, or off
--port N           default 8765
--hide-user        the page draws your macOS account name as a grey box wherever it shows it, except in the
                   three boxes of the form (on screen only: the page's data and the patch keep the name)
--headless         no page: run once on --project and print each command (its first 160 characters), the test
                   counts and how the run ended
--record DIR       with --headless: write run.json and checks.json to DIR (a new folder)
--autoplay         start a run once the page has loaded
```

## Recorder: the checks without the page

```bash
.venv/bin/python minicpm5_agent.py --model ~/models/MiniCPM5-15B-A2.5B_16k.litertlm --headless --record runs/take1
```

It writes every event of the run to `runs/take1/run.json`, and `checks.json` with the result of five checks: the tests failed at the start; at the end none fails and at least one passes; the model ended the run itself; the final diff changes no test file (a path under `tests/` or containing `/test`); and the files of the original folder are unchanged. The exit status is 0 when all five pass.

## Third-party files

- `prompts/mswe_swebench_2.4.6.json`: the system and task prompts of mini-swe-agent 2.4.6 (`swebench.yaml`), MIT License, `prompts/LICENSE-mini-swe-agent.md`.
- `prompts/minicpm5_chat_template.jinja`: MiniCPM5's chat template, from [openbmb/MiniCPM5-15B-A2.5B-MLX](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX), Apache License 2.0.
- `examples/invoice_app`: written for this sample.
