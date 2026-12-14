#!/usr/bin/env python3
"""Make the three bundled clips in app/src/main/res/raw/: two sentences of ours per language, read by a Kokoro-82M
synthetic voice (Apache-2.0 weights), resampled to 16 kHz mono 16-bit PCM and given one linear gain that brings the
active RMS (the 20 ms frames above -50 dBFS before the gain) to -20 dBFS. Also writes clips.json with each clip's
voice, text, length, gain and peak.

    python make_clips.py OUT_DIR

The shipped clips were made with kokoro 0.9.4, misaki 0.9.4 (with fugashi, unidic-lite, pyopenjtalk, jieba, cn2an
and pypinyin for Japanese and Chinese), torch 2.15.0, soundfile 0.14.0 and scipy 1.17.1.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
from kokoro import KPipeline
from scipy.signal import resample_poly

CLIPS = {
    "clip_en": ("a", "af_heart",
                "The small library near the station opens early on weekdays. "
                "Please return your books to the front desk before you leave."),
    "clip_zh": ("z", "zf_xiaobei", "车站附近的小图书馆在工作日很早就开门。离开之前，请把书还到前台。"),
    "clip_ja": ("j", "jf_alpha", "駅の近くの小さな図書館は、平日は朝早くから開いています。帰る前に、本を受付に返してください。"),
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
    meta = {}
    for name, (lang, voice, text) in CLIPS.items():
        pipe = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M")
        parts = [np.asarray(a, dtype=np.float32) for _, _, a in pipe(text, voice=voice, speed=1.0)]
        gap = np.zeros(int(0.25 * 24000), dtype=np.float32)
        y24 = np.concatenate([gap] + [p for q in parts for p in (q, gap)])
        y = resample_poly(y24, 2, 3).astype(np.float64)  # 24 kHz -> 16 kHz
        gain_db = -20.0 - active_rms_db(y)
        y = y * 10 ** (gain_db / 20)
        peak = float(np.abs(y).max())
        assert peak < 0.99, (name, peak)
        path = os.path.join(out, name + ".wav")
        sf.write(path, y, 16000, subtype="PCM_16")
        meta[name + ".wav"] = {"lang": lang, "voice": voice, "text": text, "sec": round(len(y) / 16000, 2),
                               "gain_db": round(gain_db, 2), "peak": round(peak, 3)}
    json.dump(meta, open(os.path.join(out, "clips.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
