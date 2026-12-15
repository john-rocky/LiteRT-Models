#!/usr/bin/env python3
"""Renders the PNGs the LiteRT-Models sample pictures are made from, with FLUX.2 klein 4B (Apache-2.0, black-forest-labs/FLUX.2-klein-4B),
4 steps, guidance 1.0, on the CPU in bfloat16, at the model revision below. One PNG per (name, seed) plus renders.json
with the prompt, size, seed and model revision of each; a (name, seed) whose file name is already a key in OUT_DIR/renders.json is skipped, even if its PNG is missing. Usage: render.py SPEC_JSON OUT_DIR
SPEC_JSON: {"name": {"prompt": "...", "width": W, "height": H, "seeds": [0, 1, 2]}, ...} (W, H multiples of 16)"""
import json
import os
import sys

import torch
from diffusers import Flux2KleinPipeline
MID = "black-forest-labs/FLUX.2-klein-4B"
REV = "e7b7dc27f91deacad38e78976d1f2b499d76a294"


def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    pipe = Flux2KleinPipeline.from_pretrained(MID, revision=REV, torch_dtype=torch.bfloat16)
    meta_path = os.path.join(out, "renders.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for name, s in spec.items():
        for seed in s["seeds"]:
            key = f"{name}_s{seed}.png"
            if key in meta:
                continue
            img = pipe(prompt=s["prompt"], height=s["height"], width=s["width"], guidance_scale=1.0,
                       num_inference_steps=4, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
            img.save(os.path.join(out, key))
            meta[key] = {"model": MID, "revision": REV, "prompt": s["prompt"], "width": s["width"],
                         "height": s["height"], "seed": seed, "steps": 4, "guidance": 1.0}
            json.dump(meta, open(meta_path, "w"), indent=1)
            print(key, flush=True)
    print("RENDER_DONE")


if __name__ == "__main__":
    main()
