#!/usr/bin/env python3
"""Writes OUT_DIR/sample.wav (copy it to the app's app/src/main/assets/) and OUT_DIR/clips.json (its record):
one sentence we wrote, read by the Kokoro-82M voice af_heart (Apache-2.0 weights, `kokoro` 0.9.4 package),
resampled to 16 kHz mono 16-bit PCM, given one linear gain that brings the active RMS
(the 20 ms frames above -50 dBFS before the gain) to -20 dBFS.
Kokoro's output varies between runs, so the WAV file a new run writes is not byte-identical to the bundled one.
Usage: make_sample_clip.py OUT_DIR"""
import json
import os
import sys

import numpy as np
import soundfile as sf
from kokoro import KPipeline
from scipy.signal import resample_poly

CLIPS = {
    # the app transcribes one 16 s window, so the clip stays well under 16 s
    "sample": ("af_heart",
               "Every morning the fisherman walks down to the harbor and checks the weather before he takes his small boat out to sea."),
}


def active_rms_db(x):
    f = 320  # 20 ms at 16 kHz
    n = len(x) // f
    fr = x[: n * f].reshape(n, f)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    act = fr[20 * np.log10(rms) > -50]
    return 10 * np.log10((act ** 2).mean() + 1e-12)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    meta = {}
    for name, (voice, text) in CLIPS.items():
        parts = [np.asarray(a, dtype=np.float32) for _, _, a in pipe(text, voice=voice, speed=1.0)]
        gap = np.zeros(int(0.25 * 24000), dtype=np.float32)
        y24 = np.concatenate([gap] + [p for q in parts for p in (q, gap)])
        y = resample_poly(y24, 2, 3).astype(np.float64)  # 24 kHz -> 16 kHz
        gain_db = -20.0 - active_rms_db(y)
        y = y * 10 ** (gain_db / 20)
        peak = float(np.abs(y).max())
        assert peak < 0.99, (name, peak)
        sf.write(os.path.join(out, name + ".wav"), y, 16000, subtype="PCM_16")
        meta[name + ".wav"] = {"voice": voice, "text": text, "sec": round(len(y) / 16000, 2),
                               "gain_db": round(gain_db, 2), "peak": round(peak, 3)}
    json.dump(meta, open(os.path.join(out, "clips.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
