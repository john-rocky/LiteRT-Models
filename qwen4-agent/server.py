"""The page's server: serves page/index.html, lists the folder the agent will tidy, starts the agent when the page's Run
button asks, streams the agent's events to the page, serves image thumbnails, and reads two live values from macOS:

  GPU busy      = IOAccelerator "Device Utilization %" (ioreg; the whole Mac's GPU)
  Sent off Mac  = bytes_out summed over the TCP/UDP flows of the model server and of the agent on any interface but
                  lo0 (nettop), sampled every 0.5 s

  python3 server.py --seed <folder to tidy> --run <work folder> [--port 8767] [--upstream 127.0.0.1:9379]
                    [--pid <model server pid>] [--events <file>] [--log <stats.jsonl>] [--agent-args "..."]
Normally started by tidy.py.
"""
import argparse
import http.server
import json
import pathlib
import re
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qsl, unquote, urlsplit

ap = argparse.ArgumentParser()
ap.add_argument("--seed", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--port", type=int, default=8767)
ap.add_argument("--upstream", default="127.0.0.1:9379")
ap.add_argument("--pid", type=int, default=0, help="model server pid (default: the process listening on --upstream)")
ap.add_argument("--events", default="")
ap.add_argument("--log", default="")
ap.add_argument("--agent-args", default="")
ap.add_argument("--note", default="", help="a line for the page's footer (e.g. 'Made-up test files')")
ap.add_argument("--labels", default="", help="JSON {file name: label} shown next to that image in the row-by-row check")
args = ap.parse_args()


def machine():
    """'Mac Studio (Apple M4 Max, 128 GB)' from system_profiler, or '' if it cannot be read."""
    try:
        hw = json.loads(subprocess.run(["system_profiler", "-json", "SPHardwareDataType"], capture_output=True,
                                       text=True, timeout=20).stdout)["SPHardwareDataType"][0]
        return f'{hw.get("machine_name", "Mac")} ({hw.get("chip_type", "").replace("Apple ", "")}, {hw.get("physical_memory", "")})'
    except Exception:
        return ""


INFO = {"machine": machine(), "note": args.note, "labels": json.load(open(args.labels)) if args.labels else {}}

HERE = pathlib.Path(__file__).resolve().parent
PAGE = HERE / "page"
SEED = pathlib.Path(args.seed).resolve()
RUN = pathlib.Path(args.run).resolve()
RUN.mkdir(parents=True, exist_ok=True)
CACHE = RUN / ".page-cache"
CACHE.mkdir(exist_ok=True)
EVENTS = pathlib.Path(args.events) if args.events else RUN / "agent.events.jsonl"
LOG = pathlib.Path(args.log) if args.log else RUN / "stats.jsonl"
PAGE_EVENTS = pathlib.Path(str(LOG).replace(".jsonl", "") + ".events.jsonl")
IMG = re.compile(r"\.(jpe?g|png|heic|gif|webp|tiff?)$", re.I)


def server_pid():
    if args.pid:
        return args.pid
    port = args.upstream.rsplit(":", 1)[1]
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout
    return int(out.split()[0]) if out.split() else 0


def gpu_busy():
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else None


SEEN = {}  # (pid, flow) -> most bytes_out seen; a flow that closes keeps its last count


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
            SEEN[(pid, mode + " " + cols[1])] = max(SEEN.get((pid, mode + " " + cols[1]), 0), int(cols[5] or 0))
    return sum(SEEN.values()), len(SEEN)


AGENT = {"proc": None}
state = {}
lock = threading.Lock()


def agent_pids():
    p = AGENT["proc"]
    return [p.pid] if p is not None and p.poll() is None else []


def sampler():
    spid = server_pid()
    logf = open(LOG, "a")
    while True:
        t = time.time()
        s = {"t": t, "gpu": gpu_busy(), "server_pid": spid}
        s["sent"], s["flows"] = sent_off_mac(spid) if spid else (None, None)
        for p in agent_pids():
            s["sent"], s["flows"] = sent_off_mac(p)
        s["agent_running"] = bool(agent_pids())
        with lock:
            state.update(s)
        logf.write(json.dumps(s) + "\n")
        logf.flush()
        time.sleep(max(0.0, 0.5 - (time.time() - t)))


def image_copy(name, size):
    """A JPEG of the seed image, at most `size` px on its long side (0 = full size), made once with sips."""
    src = (SEED / name).resolve()
    if SEED not in src.parents or not src.is_file() or not IMG.search(name):
        return None
    out = CACHE / f"{size}" / (name + ".jpg")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", str(src), "--out", str(out)]
        if size:
            cmd[1:1] = ["-Z", str(size)]
        subprocess.run(cmd, capture_output=True)
    return out if out.exists() else None


TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".js": "text/javascript",
         ".css": "text/css", ".png": "image/png", ".jpg": "image/jpeg"}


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
        if path == "/event":
            q["server_t"] = time.time()
            with open(PAGE_EVENTS, "a") as f:
                f.write(json.dumps(q) + "\n")
            return self._send(200, b"ok", "text/plain")
        if path == "/agent/info":
            return self._send(200, json.dumps(INFO).encode(), "application/json")
        if path == "/agent/seed":
            names = sorted(p.name for p in SEED.iterdir() if p.is_file() and not p.name.startswith("."))
            return self._send(200, json.dumps(names).encode(), "application/json")
        if path == "/agent/events":
            start = int(q.get("from", "0"))
            lines = EVENTS.read_text().splitlines() if EVENTS.exists() else []
            body = {"lines": [json.loads(x) for x in lines[start:] if x.strip()], "next": len(lines),
                    "running": bool(agent_pids())}
            return self._send(200, json.dumps(body).encode(), "application/json")
        for prefix, size in (("/thumbs/", 360), ("/full/", 0)):
            if path.startswith(prefix) and path.endswith(".jpg"):
                f = image_copy(path[len(prefix):-4], size)
                return self._send(200, f.read_bytes(), "image/jpeg") if f else self._send(404, b"no image", "text/plain")
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (PAGE / name).resolve()
        if PAGE not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

    def do_POST(self):
        if urlsplit(self.path).path != "/agent/start":
            return self._send(404, b"not found", "text/plain")
        if agent_pids():
            return self._send(409, b"already running", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        try:
            task = (json.loads(self.rfile.read(n) or b"{}").get("task") or "").strip()
        except ValueError:
            task = ""
        EVENTS.write_text("")
        cmd = [sys.executable, str(HERE / "agent.py"), str(SEED), str(RUN / "work"), str(EVENTS),
               "--port", args.upstream.rsplit(":", 1)[1]] + (["--task", task] if task else []) + args.agent_args.split()
        AGENT["proc"] = subprocess.Popen(cmd, stdout=open(str(EVENTS) + ".stdout", "w"), stderr=subprocess.STDOUT)
        with open(PAGE_EVENTS, "a") as f:
            f.write(json.dumps({"ev": "agent_start", "pid": AGENT["proc"].pid, "server_t": time.time()}) + "\n")
        self._send(200, b"ok", "text/plain")


threading.Thread(target=sampler, daemon=True).start()
print(f"page: http://127.0.0.1:{args.port}/  (folder: {SEED}; work copy: {RUN / 'work'})", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
