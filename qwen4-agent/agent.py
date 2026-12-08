"""A small agent loop around `litert-lm serve` (OpenAI chat completions with tools) that tidies one folder.

  python3 agent.py <seed folder> <run folder> <events.jsonl> [--port 9379] [--max-steps 60]

The seed folder is copied (an APFS clone when it can be) to <run folder>/Downloads and only that copy changes; the
model sees only that folder. Tools: list_dir, view_image, read_text, make_dir, move_file, write_file. view_image
attaches the image (scaled to at most 768 px) in a user message after the tool results, because tool results are text;
each image follows its own file name. Each tool call runs as soon as the model has written it. Every step is appended
to events.jsonl for the page.
"""
import argparse
import base64
import json
import pathlib
import shutil
import subprocess
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("seed"); ap.add_argument("run"); ap.add_argument("events")
ap.add_argument("--port", type=int, default=9379)
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--temperature", type=float, default=0.0)
DEFAULT_TASK = ("Tidy my Downloads: put every file into a folder for its kind. Name each receipt by its date and shop, "
                "and list them in expenses.csv.")
ap.add_argument("--task", default=DEFAULT_TASK, help="the request, as typed on the page")
a = ap.parse_args()


def clone(src, dst):
    """Copy one file: an APFS clone (instant, no extra space) when src and dst share a volume, else a normal copy."""
    if subprocess.run(["cp", "-c", src, dst], capture_output=True).returncode != 0:
        shutil.copy2(src, dst)


RUN = pathlib.Path(a.run).resolve()
ROOT = RUN / "Downloads"
shutil.rmtree(RUN, ignore_errors=True)
RUN.mkdir(parents=True)
shutil.copytree(a.seed, ROOT, copy_function=clone)
CACHE = RUN / ".img"
CACHE.mkdir()
EV = open(a.events, "a")


def event(kind, **kw):
    EV.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **kw}) + "\n")
    EV.flush()


def inside(p):
    p = p.strip()
    for pre in ("~/Downloads", "Downloads", "~"):  # the model may name the folder itself
        if p == pre or p.startswith(pre + "/"):
            p = p[len(pre):]
            break
    q = (ROOT / p.lstrip("/")).resolve()
    if q != ROOT and ROOT not in q.parents:
        raise ValueError(f"{p} is outside the folder")
    return q


def rel(q):
    return str(q.relative_to(ROOT)) if q != ROOT else "."


pending_images = []


def t_list_dir(path="."):
    q = inside(path)
    return json.dumps(sorted(x.name + ("/" if x.is_dir() else "") for x in q.iterdir() if not x.name.startswith(".")))


def t_view_image(path):
    q = inside(path)
    small = CACHE / (q.name + ".jpg")
    subprocess.run(["sips", "-Z", "768", "-s", "format", "jpeg", str(q), "--out", str(small)], check=True,
                   capture_output=True)
    pending_images.append((rel(q), base64.b64encode(small.read_bytes()).decode()))
    return f"The image {rel(q)} is attached below."


def t_read_text(path):
    return inside(path).read_text(errors="replace")[:4000]


def t_make_dir(path):
    inside(path).mkdir(parents=True, exist_ok=True)
    return "ok"


def t_move_file(src, dst):
    s, d = inside(src), inside(dst)
    if not s.exists():
        return f"error: {src} does not exist"
    d.parent.mkdir(parents=True, exist_ok=True)
    s.rename(d)
    return "ok"


def t_write_file(path, content):
    q = inside(path)
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text(content)
    return "ok"


IMPL = {"list_dir": t_list_dir, "view_image": t_view_image, "read_text": t_read_text, "make_dir": t_make_dir,
        "move_file": t_move_file, "write_file": t_write_file}


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
TOOLS = [
    fn("list_dir", "List the files and folders in a folder of ~/Downloads.", {"path": S}, ["path"]),
    fn("view_image", "Look at an image file.", {"path": S}, ["path"]),
    fn("read_text", "Read a text file.", {"path": S}, ["path"]),
    fn("make_dir", "Create a folder.", {"path": S}, ["path"]),
    fn("move_file", "Move or rename a file.", {"src": S, "dst": S}, ["src", "dst"]),
    fn("write_file", "Write a text file.", {"path": S, "content": S}, ["path", "content"]),
]
SYSTEM = ("You are a file assistant on the user's Mac. You can only see ~/Downloads; paths are relative to it. "
          "Use the tools to do the job. Camera-style names such as IMG_2041.jpg say nothing about the content, so look at "
          "those images before you decide. Right after you look at images, write one line for each image that matters to the "
          "job, with what you read in it (for a receipt: file name, date, shop, total), and work from those lines. "
          "Keep each file's extension when you rename it. "
          "When calls do not depend on each other, make several tool calls at once. "
          "When the job is done, reply with one short sentence.")
TASK = a.task
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
event("task", text=TASK, files=json.loads(t_list_dir(".")))


def run_call(c):
    name = c["function"]["name"]
    try:
        args = json.loads(c["function"]["arguments"] or "{}")
        out = IMPL[name](**args)
    except Exception as e:  # the model sees the error and can retry
        args, out = c["function"]["arguments"], f"error: {e}"
    event("tool", step=STEP[0], name=name, args=args, result=out if len(out) < 600 else out[:600] + "…")
    return out


STEP = [0]


def chat():
    body = {"model": "qwen4-35b-a3b", "messages": msgs, "tools": TOOLS, "temperature": a.temperature,
            "reasoning_effort": "none", "max_tokens": 8192, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, calls, results, usage = "", [], [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content"):
                    text += delta["content"]
                    event("text_delta", text=delta["content"])
                for tc in delta.get("tool_calls") or []:
                    calls.append(tc)
                    event("call_delta", name=tc["function"]["name"], args=tc["function"]["arguments"])
                    results.append(run_call(tc))
    return text, calls, results, usage


for step in range(a.max_steps):
    event("thinking", step=step)
    STEP[0] = step
    text, calls, results, usage = chat()
    event("reply", step=step, text=text, calls=[{"name": c["function"]["name"], "args": c["function"]["arguments"]}
                                                for c in calls], usage=usage)
    msgs.append({"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {})})
    if not calls:
        break
    for c, out in zip(calls, results):
        msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
    if pending_images:
        parts = []
        for p, b64 in pending_images:  # each image follows its own file name, so the model never maps by position
            parts.append({"type": "text", "text": f"Image file {p}:"})
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
        msgs.append({"role": "user", "content": parts})
        pending_images.clear()
event("done", tree=sorted(rel(p) + ("/" if p.is_dir() else "") for p in ROOT.rglob("*") if ".img" not in p.parts))
json.dump(msgs, open(RUN / "messages.json", "w"), indent=1, default=str)
