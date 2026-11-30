# LiteRT-LM Chat for Mac: details

## How it works

- **One engine process per conversation.** The window starts its own executable again as a headless engine host (`--engine-host`) and talks to it in newline-delimited JSON. An engine that fails ends only its own process: if it runs the Mac out of memory, macOS ends that process, not the window, and the window says what happened.
- **Stop ends the conversation**, because LiteRT-LM does not support reusing a session after a cancel ([`runtime/core/session_advanced.h`](https://github.com/google-ai-edge/LiteRT-LM/blob/v0.20.0/runtime/core/session_advanced.h#L195-L197)). On 0.18.1 the next message failed with "Task cancelled".
- **GPU, no cache.** The engine runs on the GPU, WebGPU on Metal, with LiteRT-LM's cache off (`cacheDir ":nocache"`). With the cache on, LiteRT-LM writes about 16 GB of caches next to Qwen3.8-27B's file, and a run with it was not faster (236 s against 232 s, LiteRT-LM's command-line tool, 2026-10-21).
- **Thinking off.** The three files in the README's table run with thinking off in this app. The window shows an answer's text only: no thought channel, no tool calls.
- **Bus errors are caught.** A file cut short raises a bus error (SIGBUS) when LiteRT-LM reads its weights from the mapped file. The engine process catches it, logs it and exits, so macOS writes no crash report, and the window says what to check.
- **No App Nap while an engine runs**, so a window that is not in front keeps up with the answer.

## A file made for another LiteRT-LM version

With a 9B model's `_v0190` file on 0.20.0, the engine log says `ShortConvStep supports only a channels-last conv_state [1, 3, H], but got [1, 8192, 3]`, and the window says **The engine could not be built**. In 6 of 20 runs on 2026-11-30, the engine process crashed instead, by signal 11 (SIGSEGV) inside LiteRT-LM's `litert_lm_engine_create`, and macOS wrote a crash report.

## The failure cases, 2026-11-30

Every case in the README's table under [When something goes wrong](../README.md#when-something-goes-wrong) was run with LiteRT-LM 0.20.0 on 2026-11-30, and each ended with its text in the window.

## Measured with LiteRT-LM 0.18.1

With LiteRT-LM 0.18.1 and Qwen3.8-27B's file as published on 2026-10-23 (sha256 `7396292ecec0741f166fb57ed65198c34a3f854b40e01951310e0b94f79d449f`, before the model card's 2026-11-03 metadata update), on a Mac Studio M4 Max with 128 GB and macOS 27.0, 2026-10-23 and 24, ten recorder runs with 20 engines. Not measured again on 0.20.0:

| | |
|---|---|
| Engine build | 199–240 s |
| Time to the first token, prompts of 19–53 tokens | 0.91–1.84 s |
| Decode, answers of 301–942 tokens | 18.29–18.53 tok/s |
| Engine peak memory | 24.95 GB |
