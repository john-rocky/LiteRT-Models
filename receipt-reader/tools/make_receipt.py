#!/usr/bin/env python3
"""Render a made-up German supermarket receipt as a photo-like JPEG.

Everything in the picture is generated here: the store, address, items and
prices are invented, the paper and background are drawn with noise. No
outside image is used, so the picture is our own work.

Usage: make_receipt.py <out.jpg>
"""
import random
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

random.seed(20261215)
OUT = sys.argv[1]

MONO = "/System/Library/Fonts/Menlo.ttc"
f_body = ImageFont.truetype(MONO, 30)
f_big = ImageFont.truetype(MONO, 46, index=1)  # bold
f_head = ImageFont.truetype(MONO, 54, index=1)
f_small = ImageFont.truetype(MONO, 24)

W = 760  # paper width in px
COLS = 36  # characters per line at f_body

items = [
    ("Vollkornbrot 750g", 1, 2.49),
    ("Bergkaese 200g", 1, 3.79),
    ("Bio Milch 1L", 2, 1.29),
    ("Aepfel Elstar 1kg", 1, 2.99),
    ("Kaffee Bohnen 500g", 1, 7.49),
    ("Tomaten Rispe", 1, 2.19),
    ("Mineralwasser 6x1,5L", 1, 3.54),
    ("Pfand", 6, 0.25),
]
total = round(sum(q * p for _, q, p in items), 2)


def eur(x):
    return f"{x:.2f}".replace(".", ",")


lines = []  # (text, font, align)
lines.append(("KORN & KANNE", f_head, "c"))
lines.append(("Am Muehlbach 7", f_body, "c"))
lines.append(("Neustadt", f_body, "c"))
lines.append(("Tel. 0000 000000", f_body, "c"))
lines.append(("", f_body, "l"))
lines.append(("EUR".rjust(COLS), f_body, "l"))
for name, q, p in items:
    amt = eur(q * p) + " A"
    if q > 1:
        lines.append((name, f_body, "l"))
        lines.append((f"  {q} x {eur(p)}".ljust(COLS - len(amt)) + amt, f_body, "l"))
    else:
        lines.append((name.ljust(COLS - len(amt)) + amt, f_body, "l"))
lines.append(("-" * COLS, f_body, "l"))
lines.append((f"{'SUMME EUR':<14}{eur(total):>8}", f_big, "l"))
lines.append(("=" * COLS, f_body, "l"))
lines.append(("Geg. Karte".ljust(COLS - 6) + eur(total).rjust(6), f_body, "l"))
lines.append(("", f_body, "l"))
net = round(total / 1.07, 2)
lines.append(("MwSt   Netto   Steuer  Brutto", f_body, "l"))
lines.append((f"A 7%  {eur(net):>6}  {eur(total - net):>6}  {eur(total):>6}", f_body, "l"))
lines.append(("", f_body, "l"))
lines.append(("21.11.2026  14:32  Kasse 2  Bon 4817", f_body, "l"))
lines.append(("", f_body, "l"))
lines.append(("Vielen Dank fuer Ihren Einkauf!", f_body, "c"))
lines.append(("", f_body, "l"))
lines.append(("Sample receipt. Store and items", f_small, "c"))
lines.append(("are made up.", f_small, "c"))

# Measure and draw the paper.
pad_x, pad_top, gap = 44, 60, 12
heights = [max(f.getbbox("Ag")[3], 24) for _, f, _ in lines]
H = pad_top * 2 + sum(h + gap for h in heights)
paper = Image.new("L", (W, H), 246)
d = ImageDraw.Draw(paper)
y = pad_top
for (t, f, a), h in zip(lines, heights):
    tw = d.textlength(t, font=f)
    x = (W - tw) / 2 if a == "c" else pad_x
    # thermal print: slightly uneven darkness per line
    d.text((x, y), t, font=f, fill=random.randint(18, 40))
    y += h + gap
# paper grain and faint fold
px = paper.load()
for _ in range(W * H // 6):
    i, j = random.randrange(W), random.randrange(H)
    v = px[i, j]
    if v > 200:
        px[i, j] = max(200, v - random.randint(0, 14))
fold = H * 0.46
for j in range(H):
    k = abs(j - fold)
    if k < 40:
        for i in range(W):
            px[i, j] = max(0, px[i, j] - int((40 - k) / 6))
paper = paper.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB")
# zig-zag tear at top and bottom
mask = Image.new("L", (W, H), 255)
md = ImageDraw.Draw(mask)
for edge in (0, H):
    pts = []
    for i in range(0, W + 20, 20):
        pts.append((i, edge + (random.randint(0, 9) if edge == 0 else -random.randint(0, 9))))
    poly = pts + ([(W, 0), (0, 0)] if edge == 0 else [(W, H), (0, H)])
    md.polygon(poly, fill=0)

# Background: dark table with soft noise, receipt slightly rotated, warm light.
BW, BH = int(W * 1.32), int(H * 1.12)
bg = Image.effect_noise((BW, BH), 22).convert("RGB")
tint = Image.new("RGB", (BW, BH), (58, 52, 47))
bg = Image.blend(tint, bg, 0.12).filter(ImageFilter.GaussianBlur(2))
shadow = Image.new("L", (W, H), 0)
shadow.paste(mask, (0, 0))
rot = random.uniform(-2.2, -1.6)
paper_r = paper.rotate(rot, expand=True, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
mask_r = mask.rotate(rot, expand=True, resample=Image.BICUBIC)
ox, oy = (BW - paper_r.width) // 2, (BH - paper_r.height) // 2
sh = Image.new("L", (BW, BH), 0)
sh.paste(mask_r, (ox + 14, oy + 18))
sh = sh.filter(ImageFilter.GaussianBlur(18))
bg = Image.composite(Image.new("RGB", (BW, BH), (20, 18, 16)), bg, sh.point(lambda v: v * 0.7))
bg.paste(paper_r, (ox, oy), mask_r)
# light falloff from the upper left
light = Image.radial_gradient("L").resize((BW * 2, BH * 2)).crop((0, 0, BW, BH))
light = light.point(lambda v: 255 - v // 4)
bg = Image.composite(bg, Image.new("RGB", (BW, BH), (0, 0, 0)), light)
bg.save(OUT, quality=90)
print(OUT, bg.size, "total", eur(total))
