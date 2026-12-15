#!/usr/bin/env python3
"""Turns the FLUX.2 klein 4B renders named in ASSETS below (renders.json records how each was made) into the pictures the samples bundle: each render is scaled
to cover the sample's picture size, centre-cropped to it and saved as JPEG quality 90. nafnet's picture is blurred
first with a 15-pixel horizontal box kernel, so the deblurring sample has motion blur to remove.
Usage: make_assets.py RENDER_DIR REPO_ROOT   (RENDER_DIR holds the PNG files render.py wrote)"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# sample picture -> (render, width, height)
ASSETS = {
    "dfine/app/src/main/assets/test_image.jpg": ("detr_giraffe_s5.png", 480, 720),
    "rtdetr/app/src/main/assets/test_image.jpg": ("detr_giraffe_s5.png", 480, 720),
    "dinov2/app/src/main/assets/sample.jpg": ("dinov2_dog_s1.png", 768, 608),
    "vrwkv/app/src/main/assets/sample.jpg": ("dinov2_dog_s1.png", 768, 608),
    "gaze/app/src/main/assets/test_image.jpg": ("gaze_face_s0.png", 448, 448),
    "hsemotion/app/src/main/assets/sample.jpg": ("hsemotion_face_s0.png", 176, 300),
    "lowlight/app/src/main/assets/test_image.jpg": ("lowlight_scene_s0.png", 256, 256),
    "metric3d/app/src/main/assets/test_image.jpg": ("metric3d_scene_s0.png", 448, 448),
    "migan/app/src/main/assets/test_image.jpg": ("migan_object_s1.png", 600, 400),
    "mlsd/app/src/main/assets/test_image.jpg": ("mlsd_building_s0.png", 512, 341),
    "nafnet/app/src/main/assets/test_image.jpg": ("nafnet_scene_s0.png", 256, 256),
    "neuralstyle/app/src/main/assets/test_image.jpg": ("neuralstyle_photo_s0.png", 400, 267),
    "nima/app/src/main/assets/test_image.jpg": ("nima_photo_s0.png", 512, 367),
    "places365/app/src/main/assets/test_image.jpg": ("places365_beach_s0.png", 480, 319),
    "ram/app/src/main/assets/test_image.jpg": ("ram_livingroom_s0.png", 512, 367),
    "rtmanimal/app/src/main/assets/test_image.jpg": ("rtmanimal_square_s1.png", 560, 560),
    "rtmface/app/src/main/assets/test_image.jpg": ("rtmface_face_s0.png", 420, 630),
    "rtmpose/app/src/main/assets/test_image.jpg": ("rtmpose_person_s0.png", 420, 525),
    "rtmw/app/src/main/assets/test_image.jpg": ("rtmw_person_s0.png", 420, 525),
    "rtmhand/app/src/main/assets/test_image.jpg": ("rtmhand_square_s0.png", 339, 339),
    "saliency/app/src/main/assets/test_image.jpg": ("saliency_subject_s0.png", 420, 525),
    "tddfa/app/src/main/assets/test_image.jpg": ("tddfa_face_s0.png", 480, 640),
    "yunet/app/src/main/assets/test_image.jpg": ("yunet_faces_s0.png", 640, 360),
}
BLUR = {"nafnet/app/src/main/assets/test_image.jpg": 15}


def cover(im, w, h):
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def box_blur_h(im, k):
    a = np.asarray(im, dtype=np.float32)
    pad = np.pad(a, ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0), (0, 0))), axis=1)
    out = (c[:, k:, :] - c[:, :-k, :]) / k
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def main():
    src, root = Path(sys.argv[1]), Path(sys.argv[2])
    for rel, (name, w, h) in ASSETS.items():
        im = Image.open(src / name).convert("RGB")
        if rel in BLUR:
            im = box_blur_h(im, BLUR[rel])
        im = cover(im, w, h)
        im.save(root / rel, quality=90)
        print(rel, name, im.size)


if __name__ == "__main__":
    main()
