#!/usr/bin/env python3
"""Run the two Linux executables on each WAV, saving both outputs and timings."""
import argparse
import array
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("wavs", nargs="+", type=Path)
    args = parser.parse_args()
    binaries = Path(__file__).resolve().parents[1] / ".native/host"
    env = dict(os.environ, LD_LIBRARY_PATH=str(binaries))
    args.output.mkdir(parents=True, exist_ok=True)
    cache = binaries.parent / "host-cache"
    cache.mkdir(exist_ok=True)
    for path in args.wavs:
        with wave.open(str(path)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            samples = array.array("h", wav.readframes(wav.getnframes()))
        if sys.byteorder != "little":
            raise RuntimeError("The host driver expects a little-endian CPU")
        pcm = array.array("f", (v / 32768 for v in samples)).tobytes()
        reference = args.output / (path.stem + ".runner.txt")
        actual = args.output / (path.stem + ".wrapper.txt")
        commands = {
            "runner": [binaries / "omni_runner", "--backend=cpu", "--model_name=whisper",
                       f"--model_path={args.model}", f"--audio_path={path}",
                       f"--cache_dir={cache}", f"--output_path={reference}"],
            "wrapper": [binaries / "host", args.model, cache, actual],
        }
        row = {"input": path.name, "audio_seconds": len(samples) / 16000}
        for label, command in commands.items():
            start = time.monotonic()
            with (args.output / f"{path.stem}.{label}.log").open("wb") as log:
                subprocess.run(command, input=pcm if label == "wrapper" else b"", env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            row[label + "_wall_seconds"] = time.monotonic() - start
        row["same_text"] = actual.read_bytes() == reference.read_bytes()
        row["text"] = reference.read_text().removesuffix("\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not row["same_text"]:
            raise SystemExit(f"Text mismatch on {path}: inspect {reference} and {actual}")

if __name__ == "__main__":
    main()
