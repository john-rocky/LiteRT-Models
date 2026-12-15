#!/usr/bin/env python3
"""Scene B's photo: a picture we made with FLUX.2 klein 4B, shrunk to a long side of 512 px, and its provenance.

    # from d1-3b (the render runs on the CPU, in bfloat16)
    python3 -m venv venv-photo
    venv-photo/bin/python -m pip install torch "diffusers>=0.43" transformers accelerate pillow
    venv-photo/bin/python -I scripts/make_photo.py render cats_s1.png --seed 1 --revision e7b7dc27f91deacad38e78976d1f2b499d76a294
    venv-photo/bin/python -I scripts/make_photo.py shrink cats_s1.png --seed 1 --revision e7b7dc27f91deacad38e78976d1f2b499d76a294

`render` saves a 768 x 512 PNG using PROMPT (below), FLUX.2 klein 4B (black-forest-labs/FLUX.2-klein-4B, Apache-2.0),
four steps, guidance 1.0, and the supplied seed and model revision. If --revision is omitted, it resolves the current
revision on the Hub. It prints the output path, model, resolved revision and seed. `shrink` writes a seed-named RGB JPEG
under fixtures/, using Pillow's LANCZOS resampling to a long side of 512 pixels and optimized JPEG quality 92, with no
EXIF or ICC profile. It records the generation settings, the input hash, and the JPEG hash and dimensions in
fixtures/media_sources.json. The shipped file came from seed 1 at revision e7b7dc27f91deacad38e78976d1f2b499d76a294
(torch 2.15.0 CPU, diffusers 0.43.0). `shrink` refuses to replace an existing JPEG with different bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1]
MODEL = "black-forest-labs/FLUX.2-klein-4B"
PROMPT = ("A realistic photo of two cats lying down together on a soft blanket on a sofa, one ginger tabby and one "
          "grey cat, cozy home, natural light, sharp focus")
WIDTH, HEIGHT, STEPS, GUIDANCE = 768, 512, 4, 1.0
LONG_SIDE = 512
QUALITY = 92


def render(a: argparse.Namespace) -> None:
    import torch
    from diffusers import Flux2KleinPipeline
    from huggingface_hub import HfApi

    rev = a.revision or HfApi().model_info(MODEL).sha
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, revision=rev, torch_dtype=torch.bfloat16)
    img = pipe(prompt=PROMPT, height=HEIGHT, width=WIDTH, guidance_scale=GUIDANCE, num_inference_steps=STEPS,
               generator=torch.Generator("cpu").manual_seed(a.seed)).images[0]
    img.save(a.png, format="PNG")
    print(f"{a.png}: {MODEL} revision {rev}, seed {a.seed}")


def shrink(a: argparse.Namespace) -> None:
    from PIL import Image, __version__ as PIL_VERSION

    raw = Path(a.png).read_bytes()
    im = Image.open(io.BytesIO(raw))
    im.load()
    w0, h0 = im.size
    s = LONG_SIDE / max(w0, h0)
    size = (max(1, round(w0 * s)), max(1, round(h0 * s)))
    buf = io.BytesIO()
    im.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(buf, "JPEG", quality=QUALITY, optimize=True)
    data = buf.getvalue()

    out = D / "fixtures" / f"cats_flux2klein_s{a.seed}.jpg"
    if out.exists() and out.read_bytes() != data:
        raise SystemExit(f"{out} exists with other bytes: not overwritten")
    out.write_bytes(data)

    sources_file = D / "fixtures" / "media_sources.json"
    doc = json.loads(sources_file.read_text()) if sources_file.exists() else {
        "what": "the pictures the demo app shows and sends (scene B), where they come from and how they were made"}
    doc.setdefault("pictures", {})[out.stem] = {
        "file": f"fixtures/{out.name}",
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "size": list(size),
        "source": {"made_by": "FLUX.2 klein 4B with the settings below, which scripts/make_photo.py render uses", "model": MODEL,
                   "model_license": "Apache-2.0", "revision": a.revision, "prompt": PROMPT, "seed": a.seed,
                   "steps": STEPS, "guidance": GUIDANCE, "render_size": [w0, h0],
                   "render_sha256": hashlib.sha256(raw).hexdigest()},
        "made_with": f"Pillow {PIL_VERSION}: convert('RGB'), resize to a long side of {LONG_SIDE} px (LANCZOS), "
                     f"JPEG quality {QUALITY}, optimize, no EXIF or ICC profile written"
    }
    sources_file.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{out}: {size[0]}x{size[1]}, {len(data)} B, sha256 {hashlib.sha256(data).hexdigest()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["render", "shrink"])
    ap.add_argument("png")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--revision", default=None, help="model revision (render: default the Hub's current one)")
    a = ap.parse_args()
    if a.step == "shrink" and not a.revision:
        raise SystemExit("shrink needs --revision (the one render printed)")
    render(a) if a.step == "render" else shrink(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
