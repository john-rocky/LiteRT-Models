"""Ask one question over a whole folder of screenshots, in one prompt, to a model on this Mac.

Serves page/index.html, lists the folder's images, shrinks each to 768 px on its long side (sips on macOS, Pillow
elsewhere), sends them all with the question to `litert-lm serve` (OpenAI-compatible chat completions) when the
page's Ask button asks, passes the answer to the page as it streams, and counts the bytes this process and the model
server send to other machines (nettop: their TCP and UDP flows, loopback left out, sampled every 0.5 s).

  python3 server.py <folder> [--port 8769] [--upstream 127.0.0.1:9379] [--pid <model server pid>]
                    [--run <folder for logs>] [--note "Made-up screenshots"]
"""
import argparse
import base64
import hashlib
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import threading
import time
import urllib.request
from urllib.parse import parse_qsl, unquote, urlsplit

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--port", type=int, default=8769)
ap.add_argument("--upstream", default="127.0.0.1:9379")
ap.add_argument("--pid", type=int, default=0, help="model server pid (default: the process listening on --upstream)")
ap.add_argument("--run", default="", help="folder for answer.txt, events.jsonl and stats.jsonl (default: ./qwen4-screenshots-runs/<time>)")
ap.add_argument("--note", default="", help="a line for the page's footer")
ap.add_argument("--model", default="qwen4-35b-a3b")
args = ap.parse_args()

HERE = pathlib.Path(__file__).resolve().parent
PAGE = HERE / "page"
FOLDER = pathlib.Path(args.folder).expanduser().resolve()
RUN = pathlib.Path(args.run or f"qwen4-screenshots-runs/{time.strftime('%Y%m%d-%H%M%S')}").resolve()
RUN.mkdir(parents=True, exist_ok=True)
CACHE = pathlib.Path.home() / ".cache" / "qwen4-screenshots" / hashlib.sha1(str(FOLDER).encode()).hexdigest()[:12]
CACHE.mkdir(parents=True, exist_ok=True)
EVENTS = RUN / "events.jsonl"
IMAGE_EXT = {".png", ".jpg", ".jpeg"}
FORM = ("\nAnswer in exactly two lines:\nFile: <the file name of the screenshot>\n"
        "Answer: <the answer, written exactly as it appears in the screenshot>")


def files():
    return sorted(p for p in FOLDER.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT and not p.name.startswith("."))


def small(p):
    """The image the model gets: a JPEG with the long side 768 px, made once per file version."""
    st = p.stat()
    out = CACHE / (hashlib.sha1(f"{p.name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16] + ".jpg")
    if not out.exists():
        if shutil.which("sips"):
            subprocess.run(["sips", "-Z", "768", "-s", "format", "jpeg", str(p), "--out", str(out)], check=True, capture_output=True)
        else:
            from PIL import Image
            im = Image.open(p).convert("RGB"); im.thumbnail((768, 768)); im.save(out, quality=88)
    return out


def content(question):
    fs = files()
    parts = [{"type": "text", "text": f"Here are {len(fs)} screenshots from my Screenshots folder. Each one follows its file name."}]
    for p in fs:
        parts.append({"type": "text", "text": f"File: {p.name}"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(small(p).read_bytes()).decode()}})
    parts.append({"type": "text", "text": question.strip() + FORM})
    return parts


def server_pid():
    if args.pid:
        return args.pid
    port = args.upstream.rsplit(":", 1)[1]
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 0
    return int(out.split()[0]) if out.split() else 0


SEEN = {}


def sent_off_mac(pid):
    for mode in ("tcp", "udp"):
        out = subprocess.run(["nettop", "-L", "1", "-n", "-m", mode, "-p", str(pid)],
                             capture_output=True, text=True).stdout.splitlines()
        for line in out[1:]:
            cols = line.split(",")
            if len(cols) < 6 or "<->" not in cols[1]:
                continue
            remote = cols[1].split("<->")[-1]
            if cols[2] == "lo0" or remote.startswith(("127.", "::1", "[::1]")):
                continue
            key = (pid, mode + " " + cols[1])
            SEEN[key] = max(SEEN.get(key, 0), int(cols[5] or 0))
    return sum(SEEN.values())


state = {"running": False}
lock = threading.Lock()


def sampler():
    spid = server_pid()
    log = open(RUN / "stats.jsonl", "a")
    while True:
        t = time.time()
        s = {"t": t, "server_pid": spid}
        try:
            for p in [x for x in (spid, os.getpid()) if x]:
                s["sent"] = sent_off_mac(p)
        except FileNotFoundError:  # nettop is macOS only
            s["sent"] = None
        with lock:
            state.update(s)
        log.write(json.dumps(s) + "\n")
        log.flush()
        time.sleep(max(0.0, 0.5 - (time.time() - t)))


def event(**kw):
    kw["t"] = time.time()
    with lock, open(EVENTS, "a") as f:
        f.write(json.dumps(kw) + "\n")


def ask(question):
    text = []
    try:
        parts = content(question)
        (RUN / "question.txt").write_text(question)
        (RUN / "files.txt").write_text("\n".join(p.name for p in files()) + "\n")
        body = {"model": args.model, "messages": [{"role": "user", "content": parts}], "temperature": 0.0,
                "reasoning_effort": "none", "max_tokens": 300, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(f"http://{args.upstream}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        event(ev="sent", files=len(files()))
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    event(ev="usage", usage=ev["usage"])
                for ch in ev.get("choices") or []:
                    d = (ch.get("delta") or {}).get("content") or ""
                    if d:
                        text.append(d)
                        event(ev="delta", d=d)
        (RUN / "answer.txt").write_text("".join(text))
        event(ev="done")
    except Exception as e:  # shown on the page
        event(ev="error", error=f"{type(e).__name__}: {e}")
    finally:
        with lock:
            state["running"] = False


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        q = dict(parse_qsl(urlsplit(self.path).query))
        if path == "/stats":
            with lock:
                return self._send(200, json.dumps(state).encode(), "application/json")
        if path == "/event":  # the page's own marks (answer done, the shown file), for cutting a recording
            q["server_t"] = time.time()
            with lock, open(RUN / "page.events.jsonl", "a") as f:
                f.write(json.dumps(q) + "\n")
            return self._send(200, b"ok", "text/plain")
        if path == "/info":
            return self._send(200, json.dumps({"note": args.note, "files": [p.name for p in files()]}).encode(), "application/json")
        if path == "/image":
            # Only a name from the folder's own list (a symlinked screenshot is served too).
            f = next((p for p in files() if p.name == q.get("name", "")), None)
            if f is None:
                event(ev="image_404", name=q.get("name", ""))
                return self._send(404, b"no file", "text/plain")
            return self._send(200, small(f).read_bytes(), "image/jpeg")
        if path == "/events":
            start = int(q.get("from", "0"))
            lines = EVENTS.read_text().splitlines() if EVENTS.exists() else []
            with lock:
                running = state["running"]
            body = {"lines": [json.loads(x) for x in lines[start:] if x.strip()], "next": len(lines), "running": running}
            return self._send(200, json.dumps(body).encode(), "application/json")
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (PAGE / name).resolve()
        if PAGE not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
        self._send(200, f.read_bytes(), types.get(f.suffix, "application/octet-stream"))

    def do_POST(self):
        if urlsplit(self.path).path != "/ask":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        question = (json.loads(self.rfile.read(n) or b"{}").get("question") or "").strip()
        if not question:
            return self._send(400, b"empty question", "text/plain")
        with lock:
            if state["running"]:
                return self._send(409, b"already running", "text/plain")
            state["running"] = True
        EVENTS.write_text("")
        threading.Thread(target=ask, args=(question,), daemon=True).start()
        self._send(200, b"ok", "text/plain")


threading.Thread(target=sampler, daemon=True).start()
print(f"Open http://127.0.0.1:{args.port}/  (folder: {FOLDER}, {len(files())} images; logs: {RUN})", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
