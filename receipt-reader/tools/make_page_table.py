#!/usr/bin/env python3
"""Draw the two built-in example pictures page_en.png and table.png.

Every word and number in them is made up here. No outside image is used.
Fonts: Times and Helvetica as shipped with macOS.

Usage: make_page_table.py <assets dir>
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
TIMES = "/System/Library/Fonts/Times.ttc"
HELV = "/System/Library/Fonts/Helvetica.ttc"


def wrap(draw, text, font, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = (line + " " + w).strip()
        if draw.textlength(trial, font=font) <= width:
            line = trial
        else:
            lines.append(line)
            line = w
    lines.append(line)
    return lines


def page():
    W, H = 1240, 1754  # A4 at 150 dpi
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    head = ImageFont.truetype(HELV, 44, index=1)
    body = ImageFont.truetype(TIMES, 27)
    x, y, width = 110, 110, W - 220
    d.text((x, y), "Hillside Library Reading Club 2026", font=head, fill="black")
    y += 100
    paras = [
        "The club met on 24 evenings between February and November. Members read 18 novels "
        "and 6 collections of short stories, and the average group had 14 readers. The busiest "
        "evening was in June, when 31 people came to talk about a book set on a fishing island.",
        "Each meeting began with tea at 18:30 and ended by 20:00. Books were chosen by a vote "
        "of the members two months ahead, so that the library could order enough copies. "
        "Large-print copies were available for every title.",
        "Next year the club will add a second group on Saturday mornings. The first meeting "
        "is planned for 9 January 2027, and new members can sign up at the front desk.",
    ]
    for p in paras:
        for line in wrap(d, p, body, width):
            d.text((x, y), line, font=body, fill="black")
            y += 39
        y += 20
    im.save(os.path.join(OUT, "page_en.png"))


def table():
    rows = [
        ("Month", "Meetings", "Readers", "Books"),
        ("March", "3", "41", "2"),
        ("June", "2", "52", "2"),
        ("September", "3", "38", "3"),
        ("November", "2", "29", "1"),
    ]
    font_b = ImageFont.truetype(HELV, 24, index=1)
    font = ImageFont.truetype(HELV, 24)
    widths = [190, 150, 140, 120]
    rh, x0, y0 = 51, 12, 12
    W, H = x0 * 2 + sum(widths), y0 * 2 + rh * len(rows)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    for r, row in enumerate(rows):
        x = x0
        for c, cell in enumerate(row):
            y = y0 + r * rh
            d.rectangle((x, y, x + widths[c], y + rh), outline="black", width=1)
            d.text((x + 12, y + 13), cell, font=font_b if r == 0 else font, fill="black")
            x += widths[c]
    im.save(os.path.join(OUT, "table.png"))


page()
table()
print("wrote page_en.png and table.png to", OUT)
