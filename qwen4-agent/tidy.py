"""Tidy a copy of a folder with Qwen4-35B-A3B running on your Mac (LiteRT-LM), and watch it work in the browser.

  python3 tidy.py [folder] [--limit 60] [--port 8767] [--out ./qwen4-tidy-runs] [--autorun]

The folder (default ~/Downloads) is never changed. The newest --limit files at its top level are copied (APFS clones
when they can be) into <out>/<time>/original-copy, and the agent tidies a second copy in <out>/<time>/work/Downloads.
Needs `litert-lm serve` with the model already running on http://127.0.0.1:9379 (see README.md).
"""
import argparse
import datetime
import json
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("folder", nargs="?", default="~/Downloads")
ap.add_argument("--limit", type=int, default=60, help="newest files at the folder's top level to copy (default 60)")
ap.add_argument("--port", type=int, default=8767)
ap.add_argument("--out", default="qwen4-tidy-runs")
ap.add_argument("--server", default="127.0.0.1:9379", help="litert-lm serve address")
ap.add_argument("--autorun", action="store_true", help="press Run as soon as the page opens")
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()

SETUP = """No model server answered at http://{0}/v1/models. Start it first (from the model card):
  uv tool install litert-lm-nightly
  litert-lm import --from-huggingface-repo=litert-community/Qwen4-35B-A3B qwen4-35b-a3b.litertlm qwen4-35b-a3b
  mkdir -p ~/.litert-lm && echo '{{"default": {{"backend": "gpu", "vision_backend": "gpu"}}}}' > ~/.litert-lm/config.json
  litert-lm serve"""
try:
    models = json.loads(urllib.request.urlopen(f"http://{a.server}/v1/models", timeout=5).read())
except Exception:
    sys.exit(SETUP.format(a.server))
ids = [m.get("id") for m in models.get("data", [])]
if "qwen4-35b-a3b" not in ids:
    sys.exit(f"The model server answers but has no model 'qwen4-35b-a3b' (it has {ids}).\n" + SETUP.format(a.server))

src = pathlib.Path(a.folder).expanduser().resolve()
if not src.is_dir():
    sys.exit(f"Not a folder: {src}")
files = sorted((p for p in src.iterdir() if p.is_file() and not p.name.startswith(".")),
               key=lambda p: p.stat().st_mtime, reverse=True)[:a.limit]
if not files:
    sys.exit(f"No files at the top level of {src}")
run = (pathlib.Path(a.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
seed = run / "original-copy"
seed.mkdir(parents=True)
for p in files:
    if subprocess.run(["cp", "-c", str(p), str(seed / p.name)], capture_output=True).returncode != 0:
        shutil.copy2(p, seed / p.name)
print(f"Copied the {len(files)} newest files of {src} to {seed}. The original folder is not touched.")

server = subprocess.Popen([sys.executable, str(HERE / "server.py"), "--seed", str(seed), "--run", str(run),
                           "--port", str(a.port), "--upstream", a.server])
url = f"http://127.0.0.1:{a.port}/" + ("?autoplay=1" if a.autorun else "")
for _ in range(40):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{a.port}/agent/seed", timeout=1)
        break
    except Exception:
        time.sleep(0.25)
print(f"Open {url}  (Ctrl-C to stop). The tidied copy will be in {run / 'work' / 'Downloads'}")
if not a.no_browser:
    webbrowser.open(url)
try:
    server.wait()
except KeyboardInterrupt:
    server.terminate()
