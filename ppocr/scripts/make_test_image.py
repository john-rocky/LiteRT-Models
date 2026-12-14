"""Draw app/src/main/assets/test_image.png, the picture the app reads at launch.

Three lines of dark text on a light grey 640x640 square, set in DejaVu Sans (free font licence).
Needs Pillow and the DejaVu fonts (Debian / Ubuntu: apt install fonts-dejavu-core).

    python scripts/make_test_image.py app/src/main/assets/test_image.png
"""
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LINES = [  # (text, font size, y given to draw.text, grey level)
    ("Hello OCR 2026", 44, 210, 20),
    ("PP-OCRv5 on GPU", 44, 300, 20),
    ("LiteRT CompiledModel", 34, 395, 50),
]


def main(out):
    img = Image.new("RGB", (640, 640), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    for text, size, y, grey in LINES:
        draw.text((50, y), text, font=ImageFont.truetype(FONT, size), fill=(grey, grey, grey))
    img.save(out)


if __name__ == "__main__":
    main(sys.argv[1])
