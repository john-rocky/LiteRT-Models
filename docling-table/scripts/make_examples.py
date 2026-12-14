"""The three example tables in app/src/main/assets/examples/ (made-up names and numbers), drawn with Pillow and
DejaVu Sans, plus cells.json with each table's cell text.

    pip install pillow==13.0.0     # the version that made the shipped files; DejaVuSans.ttf must be installed
    python make_examples.py OUT_DIR

On Ubuntu x86-64 with Pillow 13.0.0 and fonts-dejavu-core 2.37-8 the output is byte-identical to the shipped PNGs.
"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json, sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
cases = {
    "shift-week": ((1200,900), "Front desk shifts", [238,218,218,218,218], 118, 60, [
        ["Name","Mon","Tue","Wed","Thu"], ["Ava","9-17","off","12-20","9-17"],
        ["Ben","off","9-17","9-17","12-20"], ["Cleo","12-20","9-17","off","9-17"],
        ["Dev","9-17","12-20","9-17","off"]]),
    "lab-results": ((1200,800), "", [315,185,380,250], 130, 60, [
        ["Sample","pH","Temp (°C)","Result"], ["S-01","7.2","22.5","pass"],
        ["S-02","6.8","21.4","pass"], ["S-03","5.4","26.3","fail"], ["S-04","7.1","23.2","pass"]]),
    "price-list": ((900,1000), "", [405,200,225], 137, 54, [
        ["Item","Size","Price"], ["Oat bread","500 g","3.20"], ["Rye roll","90 g","1.40"],
        ["Fig bun","80 g","1.60"], ["Corn loaf","400 g","3.50"], ["Plum tart","120 g","2.80"]])
}
for name,(size,title,widths,rowh,pt,rows) in cases.items():
    page = Image.new("RGB",size,"white")
    draw = ImageDraw.Draw(page)
    edges = [(size[0]-sum(widths))//2]
    for w in widths:
        edges.append(edges[-1]+w)
    top = (size[1] - len(rows)*rowh)//2 + (45 if title else 0)
    font = ImageFont.truetype("DejaVuSans.ttf",pt)
    if title:
        draw.text((edges[0],top-55),title,font=font,fill="black",anchor="lm")
    for x in edges:
        draw.line((x,top,x,top+rowh*len(rows)),fill="black",width=3)
    for i in range(len(rows)+1):
        draw.line((edges[0],top+i*rowh,edges[-1],top+i*rowh),fill="black",width=3)
    for i,row in enumerate(rows):
        for j,cell in enumerate(row):
            draw.text(((edges[j]+edges[j+1])//2,top+(i+.5)*rowh),cell,font=font,anchor="mm",fill="black")
    page.save(out/(name+".png"))
(out/"cells.json").write_text(json.dumps({n:c[-1] for n,c in cases.items()},ensure_ascii=False,indent=2)+"\n")
