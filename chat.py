"""Local chat UI for blip models.  Usage: python chat.py [--port 8000]  ->  http://127.0.0.1:8000

No extra dependencies: stdlib HTTP server + the model. Output streams one character at a time.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from blip.model import CharModel

ROOT = Path(__file__).parent
PAGE = (ROOT / "blip" / "chat.html").read_bytes()
_models: dict[str, CharModel] = {}
_lock = threading.Lock()


def checkpoints():
    return sorted(p.name for p in ROOT.glob("*.pt"))


def get_model(name):
    if name not in checkpoints():  # only files we listed: no path tricks
        raise ValueError(f"unknown checkpoint: {name}")
    with _lock:
        if name not in _models:
            _models[name] = CharModel(ROOT / name)
        return _models[name]


def info(name):
    m = get_model(name)
    c = m.model.config
    return {
        "name": name,
        "params": m.model.num_params(),
        "vocab": "".join(m.chars).replace("\n", "⏎"),
        "context": c.block_size,
        "layers": c.n_layer,
        "embd": c.n_embd,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/api/models":
            try:
                self._json([info(n) for n in checkpoints()])
            except Exception as e:
                self._json({"error": str(e)}, 500)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/api/generate":
            return self._json({"error": "not found"}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            m = get_model(req["ckpt"])
            prompt = str(req.get("prompt", ""))
            tokens = max(1, min(int(req.get("tokens", 200)), 2000))
            temp = max(0.05, min(float(req.get("temperature", 0.8)), 2.0))
            stop_newline = bool(req.get("stop_newline", True))
        except Exception as e:
            return self._json({"error": str(e)}, 400)

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Connection", "close")  # HTTP/1.0: body streams until close
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            out = 0
            for ch in m.stream(prompt, tokens, temp):
                if stop_newline and ch == "\n" and out > 0:
                    break
                if ch == "\n" and out == 0:
                    continue
                self.wfile.write(ch.encode())
                self.wfile.flush()
                out += 1
        except (BrokenPipeError, ConnectionResetError):
            pass  # user hit stop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = p.parse_args()
    if not checkpoints():
        raise SystemExit("no *.pt checkpoints found — run train.py first")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"blip chat on http://127.0.0.1:{a.port}  (models: {', '.join(checkpoints())})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
