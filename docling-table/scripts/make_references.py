"""The two preparations compared in the README, for each PNG in SRC_DIR: (a) the picture as it is, (b) the picture
centred on a white square with a border of max(16, round(0.04 x the longer side)). The (b)
files, renamed reference-<name>.png, are the ones in app/src/test/resources/.

    python make_references.py SRC_DIR OUT_DIR      # writes OUT_DIR/a/*.png and OUT_DIR/b/*.png
"""
from pathlib import Path
from PIL import Image
import sys
src, out = map(Path, sys.argv[1:])
for mode in ('a','b'):
    folder = out/mode
    folder.mkdir(parents=True,exist_ok=True)
    for path in sorted(src.glob("*.png")):
        photo = Image.open(path).convert("RGB")
        if mode == 'b':
            longer = max(photo.size)
            side = longer + 2*max(16,round(.04*longer))
            padded = Image.new("RGB",(side,side),"white")
            padded.paste(photo,((side-photo.width)//2,(side-photo.height)//2))
            photo = padded
        photo.save(folder/path.name)
