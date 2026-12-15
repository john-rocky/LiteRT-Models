# Sample pictures

23 samples in this repository bundle JPEGs made from 21 renders of FLUX.2 klein 4B (Apache-2.0). `ASSETS` in
`make_assets.py` lists each JPEG and the render it comes from.

- `render.py` runs a fixed model revision on the CPU in bfloat16 and writes one PNG per name and seed.
- `renders.json` records each PNG's model, revision, prompt, width, height, seed, inference steps and guidance scale.
- `make_assets.py` writes JPEGs to the samples' `app/src/main/assets/` folders. It scales each PNG until it covers the sample's picture size, then centre-crops it. For the NAFNet deblurring sample, it applies a horizontal motion blur before resizing.

To make them again, run these steps from `tools/media` in a checkout of this repository, with Python 3.11, a CPU build of `torch` (on Linux, from https://download.pytorch.org/whl/cpu), `diffusers` 0.43 or later, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `numpy` and `pillow`. The renderer downloads the model from Hugging Face.

1. Write `spec.json`, one JSON object. For each entry in `renders.json`, the key in `spec.json` is the entry's key without `_s<seed>.png`; copy `prompt`, `width` and `height`, and put the `seed` value in a `seeds` list. The entry for `dinov2_dog_s1.png`:

   ```json
   {
     "dinov2_dog": {
       "prompt": "A realistic photo of a fluffy white Samoyed dog sitting on green grass in a park, looking at the camera, daylight, sharp focus",
       "width": 768,
       "height": 608,
       "seeds": [1]
     }
   }
   ```

2. Run `python render.py spec.json out`, with `out` a new, empty folder.
3. Run `python make_assets.py out ../..`. It overwrites the bundled JPEGs.

Only one of the 21 renders has been made again: on a second Linux machine with Python 3.11, torch 2.15.0 (CPU build), diffusers 0.43.0 and transformers 5.27.1, `render.py` gave `dinov2_dog_s1.png` with the same pixels. The cat photo in `d1-3b` was rendered with the same model revision and settings as these renders; a second render of its prompt and seed, by `d1-3b/scripts/make_photo.py` with a CUDA build of torch, gave slightly different pixels. On macOS with Pillow 12.2.0, `make_assets.py` used the 21 renders to produce JPEGs that match all 23 bundled JPEGs byte for byte.
