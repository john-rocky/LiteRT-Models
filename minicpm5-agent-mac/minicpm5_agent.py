#!/usr/bin/env python3
"""MiniCPM5 coding agent for the Mac: MiniCPM5-15B-A2.5B reads a project, runs its tests, edits the code and runs the
tests again until they pass. The model runs on the Mac's GPU through LiteRT-LM; the agent's shell runs in a macOS
sandbox with no network, no writes outside a temporary copy of the project and no reads of your home folder.

  python minicpm5_agent.py --model MiniCPM5-15B-A2.5B_16k.litertlm            # opens http://127.0.0.1:8765
  python minicpm5_agent.py --model ... --headless --project examples/invoice_app   # no browser, prints each step
  python minicpm5_agent.py --model ... --headless --record runs/take1               # + run.json and checks.json

Your project folder is never modified: the agent works on a copy in a temporary folder (a git repository, so the page
shows the change as a diff and offers it as a patch).

The agent loop follows mini-swe-agent 2.4.6 (MIT, prompts/LICENSE-mini-swe-agent.md): its SWE-bench system and
instance prompts, one bash tool, the model's XML tool-call format, the tool output wrapped in <tool_response>, and the
"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" line that ends a run. The prompt is rendered with MiniCPM5's own chat template
(prompts/minicpm5_chat_template.jinja, from openbmb/MiniCPM5-15B-A2.5B-MLX, Apache-2.0)."""
import argparse
import hashlib
import html
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import getpass
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parent
CALL = re.compile(r'<function name="([^"]+)">(.*?)</function>', re.S)
PARAM = re.compile(r'<param name="([^"]+)">(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.S)
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Execute a bash command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
    "required": ["command"]}}}
DEFAULT_TASK = ("The test suite of this project fails: `python3 -m unittest -q` reports failing tests. Find the bugs in "
                "the source code and fix them so that every test passes. The tests describe the intended behaviour.")
COPY_LIMIT = 50 * 2**20  # bytes: a project larger than this is refused (the agent works on a copy)
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache", ".pytest_cache"}


# ------------------------------------------------------------------------------------------------ prompt
def render_first_prompt(task, workdir, thinking=True):
    """mini-swe-agent's SWE-bench prompts for this folder, through MiniCPM5's chat template; no leading BOS (the
    LiteRT-LM session adds it)."""
    t = json.loads((HERE / "prompts/mswe_swebench_2.4.6.json").read_text())
    inst = jinja2.Template(t["instance_template"]).render(task=task)
    for old, new in (("/testbed", workdir), ("You have a full Linux shell environment",
                                             "You have a full macOS shell environment")):
        if old not in inst:
            raise RuntimeError(f"instance prompt has no {old!r}")
        inst = inst.replace(old, new)
    messages = [{"role": "system", "content": t["system_template"].strip()}, {"role": "user", "content": inst}]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    text = env.from_string((HERE / "prompts/minicpm5_chat_template.jinja").read_text()).render(
        messages=messages, tools=[BASH_TOOL], add_generation_prompt=True, enable_thinking=thinking,
        bos_token="<s>", eos_token="<|im_end|>")
    if not text.startswith("<s>"):
        raise RuntimeError("the chat template did not start with <s>")
    return text[len("<s>"):]


# ------------------------------------------------------------------------------------------------ the shell
def sandbox_profile(workdir):
    w = os.path.realpath(workdir)
    home = os.path.realpath(os.path.expanduser("~"))
    return f"""(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath "{home}"))
(deny file-write*)
(allow file-write* (subpath "{w}") (subpath "/private/tmp") (subpath "/private/var/folders") (literal "/dev/null")
  (literal "/dev/tty") (literal "/dev/dtracehelper"))
"""


def run_bash(cmd, workdir, timeout=60):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin", "HOME": workdir, "PAGER": "cat",
           "MANPAGER": "cat", "GIT_PAGER": "cat", "LANG": "en_US.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "GIT_CEILING_DIRECTORIES": os.path.dirname(os.path.realpath(workdir)), "PIP_PROGRESS_BAR": "off"}
    try:
        p = subprocess.run(["/usr/bin/sandbox-exec", "-p", sandbox_profile(workdir), "/bin/bash", "-c", cmd],
                           cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        return {"returncode": p.returncode, "output": p.stdout + p.stderr, "exception_info": ""}
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return {"returncode": -1, "output": out, "exception_info": f"The command timed out after {timeout} seconds."}


def observation(o):
    s = f"<exception>{o['exception_info']}</exception>\n" if o["exception_info"] else ""
    s += f"<returncode>{o['returncode']}</returncode>\n"
    out = o["output"]
    if len(out) < 10000:
        return s + f"<output>\n{out}</output>"
    return s + ("<warning>\nThe output of your last command was too long.\nPlease try a different command that produces "
                "less output.\nIf you're looking at a file you can try use head, tail or sed to view a smaller number "
                "of lines selectively.\nIf you're using grep or find and it produced too much output, you can use a "
                "more selective search pattern.\nIf you really need to see something from the full command's output, "
                "you can redirect output to a file and then search in that file.\n</warning>"
                f"<output_head>\n{out[:5000]}\n</output_head>\n<elided_chars>\n{len(out) - 10000} characters elided\n"
                f"</elided_chars>\n<output_tail>\n{out[-5000:]}\n</output_tail>")


def parse_calls(text):
    calls = []
    for name, body in CALL.findall(text):
        args = {k: (cdata if cdata else html.unescape(plain)) for k, cdata, plain in PARAM.findall(body)}
        calls.append({"name": name, "arguments": args})
    return calls


def test_status(output):
    """Counts from unittest or pytest output: (passed, failed) or None."""
    m = re.search(r"Ran (\d+) tests?", output)
    if m:
        ran = int(m.group(1))
        bad = sum(int(x) for x in re.findall(r"(?:failures|errors)=(\d+)", output.split(m.group(0))[-1]))
        return ran - bad, bad
    p = re.search(r"(\d+) passed", output)
    f = re.search(r"(\d+) (?:failed|errors?)", output)
    if p or f:
        return int(p.group(1)) if p else 0, int(f.group(1)) if f else 0
    return None


def snapshot(folder):
    """sha256 of every file under folder (the folders a copy skips are skipped)."""
    folder = Path(folder)
    return {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.rglob("*")
            if f.is_file() and not (set(f.relative_to(folder).parts) & SKIP_DIRS)}


# ------------------------------------------------------------------------------------------------ one run
class Run:
    """One agent run on a copy of a project. Every event goes to self.events (and to listeners); the page replays them."""

    def __init__(self, project, task, test_cmd, max_steps):
        self.project, self.task, self.test_cmd, self.max_steps = Path(project).resolve(), task, test_cmd, max_steps
        self.events, self.lock, self.cond = [], threading.Lock(), threading.Condition()
        self.done, self.cancelled, self.session = False, False, None
        self.workdir, self.original = None, {}

    def emit(self, kind, **data):
        with self.cond:
            self.events.append({"kind": kind, "t": round(time.time(), 2), **data})
            self.cond.notify_all()

    def copy_project(self):
        size = sum(f.stat().st_size for f in self.project.rglob("*")
                   if f.is_file() and not (set(f.relative_to(self.project).parts) & SKIP_DIRS))
        if size > COPY_LIMIT:
            raise RuntimeError(f"the project holds {size / 2**20:.0f} MiB of files; this demo copies at most "
                               f"{COPY_LIMIT / 2**20:.0f} MiB")
        self.original = snapshot(self.project)
        self.workdir = os.path.realpath(tempfile.mkdtemp(prefix="minicpm5-agent-"))
        dst = os.path.join(self.workdir, self.project.name)
        shutil.copytree(self.project, dst, ignore=shutil.ignore_patterns(*SKIP_DIRS))
        self.workdir = dst
        git = ["git", "-C", dst, "-c", "user.name=minicpm5-agent", "-c", "user.email=agent@localhost"]
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "before the agent", "--allow-empty"], check=True)

    def diff(self):
        return subprocess.run(["git", "-C", self.workdir, "diff", "--no-color"], capture_output=True,
                              text=True).stdout

    def check_tests(self):
        r = run_bash(self.test_cmd, self.workdir, timeout=120)
        st = test_status(r["output"])
        self.emit("tests", passed=st[0] if st else None, failed=st[1] if st else None, returncode=r["returncode"],
                  tail=r["output"][-1500:])
        return st

    def run(self, engine, thinking=True, max_output_tokens=4096):
        try:
            self.copy_project()
            self.emit("start", project=str(self.project), workdir=self.workdir, task=self.task, test_cmd=self.test_cmd)
            self.check_tests()
            gen = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
            pending = render_first_prompt(self.task, self.workdir, thinking)
            self.session = engine.create_session(apply_prompt_template=False, max_output_tokens=max_output_tokens)
            empty, submitted, end = 0, False, "step limit"
            for step in range(1, self.max_steps + 1):
                if self.cancelled:
                    end = "stopped"
                    break
                self.emit("step", n=step)
                self.emit("input", n=step, text=pending)  # the exact text prefilled (recorded; the page ignores it)
                try:
                    self.session.run_prefill([pending])
                except Exception as ex:  # noqa: BLE001 - a full context window ends the run
                    end = "the context window is full" if "context window" in str(ex) else f"prefill failed: {ex}"
                    break
                text = ""
                for chunk in self.session.run_decode_async():
                    piece = chunk.texts[0] if chunk.texts else ""
                    if piece:
                        text += piece
                        self.emit("delta", n=step, text=piece)
                    if self.cancelled:
                        self.session.cancel_process()
                        break
                self.emit("said", n=step, text=text)
                empty = empty + 1 if not text else 0
                if empty >= 2:
                    end = "the context window is full"
                    break
                calls = parse_calls(text)
                results = []
                for c in calls:
                    cmd = c["arguments"].get("command")
                    if c["name"] != "bash" or cmd is None:
                        r = {"returncode": -1, "output": "", "exception_info": f"unknown tool or arguments: {c}"}
                    else:
                        self.emit("command", n=step, command=cmd)
                        r = run_bash(cmd, self.workdir)
                        submitted = submitted or r["output"].lstrip().startswith(SUBMIT)
                    results.append(r)
                    self.emit("output", n=step, returncode=r["returncode"], output=r["output"][-6000:],
                              exception=r["exception_info"])
                if calls:
                    d = self.diff()
                    self.emit("diff", n=step, diff=d)
                    self.check_tests()
                if submitted:
                    end = "submitted"
                    break
                if not calls:
                    obs = ("<error>\nNo tool call found in your response.\n</error>\nEvery response needs to use the "
                           "'bash' tool at least once to execute commands.")
                    pending = f"<|im_end|>\n<|im_start|>user\n{obs}<|im_end|>\n<|im_start|>assistant\n{gen}"
                else:
                    parts = "".join(f"\n<tool_response>\n{observation(r)}\n</tool_response>" for r in results)
                    pending = f"<|im_end|>\n<|im_start|>user{parts}<|im_end|>\n<|im_start|>assistant\n{gen}"
            st = self.check_tests()
            self.emit("end", reason=end, submitted=submitted, diff=self.diff(), workdir=self.workdir,
                      passed=st[0] if st else None, failed=st[1] if st else None)
        except Exception as ex:  # noqa: BLE001 - shown on the page
            self.emit("end", reason=f"error: {ex}", submitted=False, diff="", workdir=self.workdir,
                      passed=None, failed=None)
        finally:
            self.session = None
            with self.cond:
                self.done = True
                self.cond.notify_all()


# ------------------------------------------------------------------------------------------------ checks (recorder)
def checks(run, project):
    """What a recorded run must show: the tests pass at the end, the agent ended the run itself, the tests were not
    edited, the original folder was not touched."""
    end = next(e for e in reversed(run.events) if e["kind"] == "end")
    first = next(e for e in run.events if e["kind"] == "tests")
    changed = re.findall(r"^diff --git a/(\S+)", end["diff"], re.M)
    after = snapshot(run.workdir)
    c = {"failing_at_start": (first["failed"] or 0) > 0, "all_pass_at_end": end["failed"] == 0 and bool(end["passed"]),
         "agent_submitted": end["submitted"], "tests_unchanged": not any(f.startswith("tests/") or "/test" in f
                                                                         for f in changed),
         "files_changed": changed, "original_untouched": snapshot(project) == run.original}
    c["new_files"] = sorted(set(after) - set(run.original))
    c["pass"] = all(c[k] for k in ("failing_at_start", "all_pass_at_end", "agent_submitted", "tests_unchanged",
                                    "original_untouched"))
    return c


# ------------------------------------------------------------------------------------------------ the page
class App:
    def __init__(self, engine, args):
        self.engine, self.args, self.run, self.lock = engine, args, None, threading.Lock()

    def start(self, project, task, test_cmd):
        with self.lock:
            if self.run and not self.run.done:
                raise RuntimeError("a run is still going")
            if not Path(project).expanduser().is_dir():
                raise RuntimeError(f"no such folder: {project}")
            self.run = Run(Path(project).expanduser(), task or DEFAULT_TASK, test_cmd, self.args.max_steps)
            threading.Thread(target=self.run.run, args=(self.engine, not self.args.no_think), daemon=True).start()


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/events"):
                return self.events()
            if self.path == "/defaults":
                return self.send(200, json.dumps({"project": str(app.args.project), "task": app.args.task,
                                                  "test_cmd": app.args.test_cmd, "model": Path(app.args.model).name,
                                                  "autoplay": app.args.autoplay,
                                                  "hide_user": getpass.getuser() if app.args.hide_user else "",
                                                  "think": not app.args.no_think}),
                                    "application/json")
            if self.path == "/patch":
                return self.send(200, app.run.diff() if app.run and app.run.workdir else "", "text/x-diff")
            if self.path in ("/", "/index.html"):
                return self.send(200, (HERE / "web/index.html").read_text(), "text/html; charset=utf-8")
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                if self.path == "/run":
                    app.start(body.get("project") or app.args.project, body.get("task"),
                              body.get("test_cmd") or app.args.test_cmd)
                elif self.path == "/stop" and app.run:
                    app.run.cancelled = True
                return self.send(200, "{}", "application/json")
            except Exception as ex:  # noqa: BLE001
                return self.send(400, json.dumps({"error": str(ex)}), "application/json")

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            seen, run = 0, None
            try:
                while True:
                    if app.run is not run:
                        run, seen = app.run, 0
                        self.wfile.write(b"event: reset\ndata: {}\n\n")
                    if run is None:
                        time.sleep(0.3)
                        continue
                    with run.cond:
                        if seen >= len(run.events):
                            run.cond.wait(timeout=15)
                        new = run.events[seen:]
                    seen += len(new)
                    for e in new:
                        self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
                    if not new:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the MiniCPM5-15B-A2.5B .litertlm file (16,384-token form)")
    ap.add_argument("--project", default=str(HERE / "examples/invoice_app"), help="the folder to work on (copied)")
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--test-cmd", default="python3 -m unittest -q", help="the command that runs the project's tests")
    ap.add_argument("--context", type=int, default=16384, help="tokens of context (at most the file's KV length)")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--no-think", action="store_true", help="turn MiniCPM5's thinking off")
    ap.add_argument("--gpu-cache", default="model", help="where LiteRT-LM keeps its GPU cache (about 8 GB): 'model' = "
                    "next to the model file (default), a folder, or 'off'")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--autoplay", action="store_true", help="start a run on --project as soon as the page connects")
    ap.add_argument("--hide-user", action="store_true",
                    help="the page draws your macOS account name as a grey box in commands and output (for recordings)")
    ap.add_argument("--headless", action="store_true", help="no page: run once on --project and print each step")
    ap.add_argument("--record", help="with --headless: write run.json and checks.json to this folder")
    a = ap.parse_args()
    if not a.model.endswith(".litertlm") or not Path(a.model).is_file():
        sys.exit(f"--model must be an existing .litertlm file: {a.model}")
    if a.record and Path(a.record).exists():
        sys.exit(f"--record must name a new folder: {a.record} exists")
    import litert_lm
    print("Loading the model on the GPU ...", flush=True)
    # The GPU cache: on its first start LiteRT-LM writes about 8 GB of GPU data next to the model file (or in
    # --gpu-cache DIR) and reads it on later starts; the app's process then used about half the memory it used with
    # the cache off. fp32 activations: at the runtime's default (fp16) the rotary position of a token past 2,048 is
    # not held exactly and long inputs are misread (the 16k file declares fp32 too; naming it here keeps other files
    # right).
    kw = {} if a.gpu_cache == "model" else {"cache_dir": ":nocache" if a.gpu_cache == "off" else a.gpu_cache}
    engine = litert_lm.Engine(a.model, backend=litert_lm.Backend.GPU(), max_num_tokens=a.context,
                              activation_data_type=litert_lm.ActivationDataType.from_str("fp32"), **kw)
    if a.headless:
        run = Run(Path(a.project), a.task, a.test_cmd, a.max_steps)
        t = threading.Thread(target=run.run, args=(engine, not a.no_think), daemon=True)
        t.start()
        seen = 0
        while True:
            with run.cond:
                if seen >= len(run.events) and not run.done:
                    run.cond.wait(timeout=5)
                new = run.events[seen:]
            seen += len(new)
            for e in new:
                if e["kind"] == "command":
                    print(f"[{e['n']}] $ {e['command'][:160]}", flush=True)
                elif e["kind"] == "tests":
                    print(f"    tests: {e['passed']} passed, {e['failed']} failed", flush=True)
                elif e["kind"] == "end":
                    print(f"END {e['reason']} (submitted {e['submitted']}) in {e['workdir']}", flush=True)
            if run.done and seen >= len(run.events):
                break
        if a.record:
            out = Path(a.record)
            out.mkdir(parents=True, exist_ok=False)
            json.dump(run.events, open(out / "run.json", "w"), indent=1)
            c = checks(run, a.project)
            json.dump(c, open(out / "checks.json", "w"), indent=1)
            print("CHECKS", json.dumps(c), flush=True)
            sys.exit(0 if c["pass"] else 1)
        return
    app = App(engine, a)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Open {url}", flush=True)
    if not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
