"""Ask Inkling-2-Mini about a photo, on this Mac's GPU: a local web page, the answer streams in beside the photo.

The model runs through LiteRT-LM (litert-lm-nightly, Metal on macOS). The page is served on 127.0.0.1 only.
Pictures are padded to a square (black at the right and bottom) before they reach the model: the model card reports
that LiteRT-LM 0.19.2 stretched every picture to 640 x 640 without keeping its proportions.
"""
import argparse
import base64
import io
import json
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
MAX_PICTURE_BYTES = 20 * 1024 * 1024
# The page sends the picture as base64 inside JSON, which makes it a third larger; the rest is room for the question.
MAX_REQUEST_BYTES = MAX_PICTURE_BYTES * 4 // 3 + 1024 * 1024
TOO_LARGE = "The picture is larger than 20 MiB."
MAX_OUTPUT_TOKENS = 1024
# Inkling-2-Mini's replies carry its own markers (<|message_model|>, <|content_text|>, <|end_message|>).
MARKER = re.compile(r"<\|[a-z_]+\|>")


def square_png(data):
    """Returns the picture as PNG bytes, padded to a square with black at the right and bottom.

    Transparent parts become white; of an animated picture, the first frame is used.
    """
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    side = max(im.size)
    sq = Image.new("RGB", (side, side))
    sq.paste((255, 255, 255), (0, 0, *im.size))
    sq.paste(im, mask=im.getchannel("A"))
    out = io.BytesIO()
    sq.save(out, "PNG")
    return out.getvalue()


class App:
    """Holds the engine and answers one question at a time."""

    def __init__(self, engine, think):
        self.engine = engine
        self.think = think
        self.lock = threading.Lock()
        self.cancel = threading.Event()

    def ask(self, image_png, question, emit):
        """Streams the reply of one question about one picture: emit(kind, text) for 'thinking' and 'answer'.

        Returns True when Stop ended the reply early.
        """
        import litert_lm

        if not self.lock.acquire(blocking=False):
            raise RuntimeError("The model is busy with another question.")
        self.cancel.clear()
        path, stopped = None, False
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                path = f.name
                f.write(image_png)
            conv = self.engine.create_conversation(
                thinking_config=litert_lm.ThinkingConfig(enable_thinking=self.think))
            msg = {"role": "user", "content": [{"type": "image", "path": path}, {"type": "text", "text": question}]}
            try:
                for chunk in conv.send_message_async(msg, max_output_tokens=MAX_OUTPUT_TOKENS):
                    if self.cancel.is_set():
                        conv.cancel_process()
                        stopped = True
                        break
                    thought = (chunk.channels or {}).get("thinking", "")
                    if thought:
                        emit("thinking", thought)
                    text = MARKER.sub("", str(chunk.contents))
                    if text:
                        emit("answer", text)
            finally:
                # A stopped conversation cannot take another message; a new one is opened per question.
                conv.close()
        finally:
            try:
                if path:
                    os.unlink(path)
            finally:
                self.lock.release()
        return stopped


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.send(200, (HERE / "web/index.html").read_text(), "text/html; charset=utf-8")
            self.send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path == "/stop":
                app.cancel.set()
                return self.send(200, "{}", "application/json")
            if self.path != "/ask":
                return self.send(404, "not found", "text/plain")
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_REQUEST_BYTES:
                # Read the body before answering: a reply sent while the browser is still uploading reaches it as
                # a dropped connection instead of this message.
                while size > 0:
                    chunk = self.rfile.read(min(size, 1 << 20))
                    if not chunk:
                        break
                    size -= len(chunk)
                return self.send(413, json.dumps({"error": TOO_LARGE}), "application/json")
            body = json.loads(self.rfile.read(size) or b"{}")
            question = (body.get("question") or "").strip()
            try:
                data = base64.b64decode(body.get("image", ""))
                if len(data) > MAX_PICTURE_BYTES:
                    return self.send(413, json.dumps({"error": TOO_LARGE}), "application/json")
                png = square_png(data)
            except Exception:  # noqa: BLE001
                return self.send(400, json.dumps({"error": "That file could not be read as a picture."}),
                                 "application/json")
            if not question:
                return self.send(400, json.dumps({"error": "Type a question first."}), "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def emit(kind, text):
                self.wfile.write(f"data: {json.dumps({'kind': kind, 'text': text})}\n\n".encode())
                self.wfile.flush()

            try:
                stopped = app.ask(png, question, emit)
                emit("end", "stopped" if stopped else "")
            except (BrokenPipeError, ConnectionResetError):
                app.cancel.set()
            except Exception as ex:  # noqa: BLE001
                try:
                    emit("error", str(ex))
                except (BrokenPipeError, ConnectionResetError):
                    pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Inkling-2-Mini_mixed_int4_moe_gpu.litertlm")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-think", action="store_true", help="turn the model's thinking off")
    a = ap.parse_args()
    if not a.model.endswith(".litertlm") or not Path(a.model).is_file():
        raise SystemExit(f"--model must be an existing .litertlm file: {a.model}")
    import litert_lm

    print("Loading the model on the GPU ...", flush=True)
    engine = litert_lm.Engine(a.model, backend=litert_lm.Backend.GPU(), vision_backend=litert_lm.Backend.GPU(),
                              max_num_images=1)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(App(engine, not a.no_think)))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Open {url}", flush=True)
    if not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
