# LiteRT-LM Chat for Mac — 9B and 27B models on the Mac's GPU

**This is a personal project, not a Google product.**

A SwiftUI chat app for Apple Silicon Macs. Open one `.litertlm` file, type a question, and the answer streams from the Mac's GPU through Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime, version 0.20.0 of its Swift package.

With Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen) and a model file ([Get a model](#get-a-model)), one line builds the app and opens it:

```bash
xcodegen generate && xcodebuild -project LiteRTLMChat.xcodeproj -scheme LiteRTLMChat -configuration Release -derivedDataPath build build && open build/Build/Products/Release/LiteRTLMChat.app
```

The app is signed to run locally, so no Apple developer account is needed. A file made for another LiteRT-LM version does not run here: for the 9B models, take the `_v0200` file, not the `_v0190` one.

![The app after two turns with Qwen3.8-27B, on LiteRT-LM 0.18.1](screenshot.jpg)

## What you need

- An Apple Silicon Mac with memory for the model on top of macOS and your other apps: the engine's peak was about 8 GB with a 9B file and about 24 GB with Qwen3.8-27B, on a 128 GB Mac (a 32 GB Mac was not tried). The app refuses a file whose engine would not fit, by an estimate of 1.65 × the file size.
- macOS 14 or later, Xcode and XcodeGen (`brew install xcodegen`).
- Free disk: about 5 GB for the LiteRT-LM package that the first build downloads, and 6 GB for a 9B model file or 16 GB for Qwen3.8-27B.

## Get a model

`Qwen3.8-27B_wi4b32_32k.litertlm`, the file the Qwen3.8-27B card recommends for LiteRT-LM 0.20.0, was not tried here.

| Model | File | Bytes | sha256 |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/litert-community/Qwen3.5-9B) | `Qwen3.5-9B_mixed_int4_gpu_composite_v0200.litertlm` | 6,025,003,008 | `921388ae832dad358e3198a7db45f292095beb644cee8b719ee3aadd64565afc` |
| [Ornith-1.0-9B](https://huggingface.co/litert-community/Ornith-1.0-9B) | `Ornith-1.0-9B_mixed_int4_gpu_composite_v0200.litertlm` | 6,025,297,920 | `6395458b618fbfc92cbe81edd43c14a387514733898450b019644681603bb8e6` |
| [Qwen3.8-27B](https://huggingface.co/litert-community/Qwen3.8-27B) | `Qwen3.8-27B_mixed_int4.litertlm` | 15,379,595,264 | `c3a33a2c17b57d198849adda94298728375e4d30d5fa522b03e8a5ccb620032e` |

```bash
pip install -U huggingface_hub
hf download litert-community/Qwen3.5-9B Qwen3.5-9B_mixed_int4_gpu_composite_v0200.litertlm --local-dir ~/models
hf download litert-community/Ornith-1.0-9B Ornith-1.0-9B_mixed_int4_gpu_composite_v0200.litertlm --local-dir ~/models
hf download litert-community/Qwen3.8-27B Qwen3.8-27B_mixed_int4.litertlm --local-dir ~/models
```

## When something goes wrong

| What happened | What the window says |
|---|---|
| The name does not end in `.litertlm` | **Not a .litertlm file** |
| The file is cut short (a download that stopped early) | **The engine stopped**: a bus error, and the file's size to check against the model card |
| The engine process stopped (force-quit, or ended by macOS for memory) | **The engine stopped**, with what was written kept |
| The file was made for another LiteRT-LM version | **The engine could not be built**, or **The engine stopped** by signal 11 (SIGSEGV); the engine log has the reason |

During an answer, **Stop** keeps what was written and ends the conversation. **New conversation** ends that engine and builds a new one.

## Checked in this app

Mac Studio M4 Max with 128 GB, macOS 27.0, Xcode 27.0, LiteRT-LM 0.20.0, 2026-11-30, with the recorder below:

| File | The model card's 8 questions | Three turns ("very big") | Engine peak memory | WebGPU validation errors |
|---|---|---|---|---|
| `Qwen3.5-9B_mixed_int4_gpu_composite_v0200.litertlm` | 8/8 | "Colossal", kept through the three replies | 7.96 GB | 0 |
| `Ornith-1.0-9B_mixed_int4_gpu_composite_v0200.litertlm` | 8/8 | "Enormous", kept through the three replies | 8.13 GB | 0 |
| `Qwen3.8-27B_mixed_int4.litertlm` | 8/8, the card's answers word for word | the card's three replies, word for word | 23.79 GB | 0 |

`checks/card_3turn.json` expects Qwen3.8-27B's replies, so for the 9B files the table gives their cards' own check: the word stays through the three turns, with no chat marker in the text.

## How it works

- **One engine process per conversation.** The cost is an engine build for every conversation: 199–240 s for Qwen3.8-27B with LiteRT-LM 0.18.1, not yet measured with 0.20.0.
- **Greedy decoding.** The app sets no sampler and the three files declare none, so LiteRT-LM uses top-k 1 on the GPU, the most likely token at every step ([`runtime/engine/engine_settings.cc`](https://github.com/google-ai-edge/LiteRT-LM/blob/v0.20.0/runtime/engine/engine_settings.cc#L516-L531)).
- **Long answers on the GPU.** On the GPU, LiteRT-LM's sampler also writes the next decode step's inputs (`Sampler will handle decode input tensors.` in the engine log, 0.18.1 and 0.20.0). With 0.19.0 that path broke long code answers of Qwen3.5-4B-3D-Coder on a Mac GPU ([its model card](https://huggingface.co/litert-community/Qwen3.5-4B-3D-Coder)), and the Swift package cannot turn it off. The longest answer in the runs for this page had 1,334 tokens, and its Python parsed.
- **WebGPU errors are surfaced.** On LiteRT-LM 0.18.1 a WebGPU validation error did not stop the engine, but the answers after it could be wrong. The window shows a warning at the first one in the engine's log.

[docs/details.md](docs/details.md) has the rest: how the app works, the failure cases run on 2026-11-30, and the measurements with LiteRT-LM 0.18.1.

## Recorder: the checks without clicking

```bash
APP=build/Build/Products/Release/LiteRTLMChat.app/Contents/MacOS/LiteRTLMChat
MODEL=~/models/Qwen3.5-9B_mixed_int4_gpu_composite_v0200.litertlm
"$APP" --model "$MODEL" --autoplay checks/card_8q.json --run-out run_8q.json
"$APP" --model "$MODEL" --autoplay checks/card_3turn.json --run-out run_3turn.json
```

The recorder types into the same field and presses the same buttons as a person, then writes a run JSON: every answer and its check, LiteRT-LM's counters, and each engine's build time, peak memory and WebGPU errors. `checks/card_8q.json` asks the model cards' eight questions, each in a new conversation. A script can also press Stop or New conversation, or close the window, partway through an answer, and open the same file again. The format is at the top of `Sources/Autoplay.swift`.

Other options: `-logDirectory <dir>`, `-runtimeLog info`, `-windowFrame "x,y,w,h"`, `-windowFloating YES`, and `-assumePhysicalMemoryGB 16`, which shows the not-enough-memory screen on a Mac that has enough.

## Logs

`~/Library/Logs/LiteRTLMChat/engine-*.log`, one per conversation, with LiteRT-LM's messages.

## Files

| File | What it does |
|---|---|
| `Sources/ChatModel.swift` | The window's state |
| `Sources/ChatView.swift`, `MarkdownText.swift` | The window, Markdown and math |
| `Sources/EngineClient.swift` | Starts the engine process and writes its log |
| `Sources/EngineHost.swift` | The engine process: LiteRT-LM `Engine` and `Conversation` |
| `Sources/Autoplay.swift` | The recorder and the answer checks |
| `checks/` | Recorder scripts |
| `project.yml` | XcodeGen project, LiteRT-LM package version 0.20.0 |
