"""Local chat UI for blip models.  Usage: python chat.py [--port 8000]  ->  http://127.0.0.1:8000

No extra dependencies: stdlib HTTP server + the model. Output streams one character at a time.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from blip import search as web
from blip.model import CharModel

ROOT = Path(__file__).parent


def load_env(path=ROOT / ".env"):
    """KEY=VALUE lines from a git-ignored .env (e.g. BRAVE_API_KEY); real environment variables win."""
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


load_env()
PAGE_PATH = ROOT / "blip" / "chat.html"  # read on each request, so page edits show on reload
_models: dict[tuple, CharModel] = {}
_lock = threading.Lock()


# Brand name per checkpoint. Signal-themed ladder: each one reaches a little further.
# Future presets: 1m -> "Pulse", 1b -> "Beacon".
MODEL_NAMES = {
    "ckpt_1k.pt": "Spark",            # 896 params, first flicker of text
    "ckpt_chat.pt": "Ping",           # v1.0, first replies
    "ckpt_chat_v1.1.pt": "Chirp",     # v1.1, friendly chat + memory
    "ckpt_chat_v1.2.pt": "Sonar",     # v1.2, sends out a search, listens for the result
    "ckpt_chat_v1.3.pt": "Relay",     # v1.3, hands sums, time and lookups to its tools
}


def label(name):
    return MODEL_NAMES.get(name) or name.removeprefix("ckpt_").removesuffix(".pt")


def checkpoints():
    return sorted(p.name for p in ROOT.glob("*.pt"))


def get_model(name):
    if name not in checkpoints():  # only files we listed: no path tricks
        raise ValueError(f"unknown checkpoint: {name}")
    key = (name, (ROOT / name).stat().st_mtime)
    with _lock:
        if key not in _models:
            _models[key] = CharModel(ROOT / name)
        return _models[key]


def info(name):
    m = get_model(name)
    c = m.model.config
    return {
        "name": name,
        "label": label(name),
        "params": m.model.num_params(),
        "vocab": "".join(m.chars).replace("\n", "⏎"),
        "context": c.block_size,
        "layers": c.n_layer,
        "embd": c.n_embd,
        "system_prompt": m.system_prompt,
        "can_search": m.system_prompt is not None and "=" in m.stoi,  # v1.2+ trained with search + math
        "search_provider": web.provider(),
        "has_tools": bool(m.system_prompt) and "%" in m.chars,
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
            PAGE = PAGE_PATH.read_bytes()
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
        if self.path not in ("/api/generate", "/api/chat"):
            return self._json({"error": "not found"}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            m = get_model(req["ckpt"])
            tokens = max(1, min(int(req.get("tokens", 200)), 2000))
            temp = max(0.05, min(float(req.get("temperature", 0.8)), 2.0))
            if self.path == "/api/chat":
                if not m.system_prompt:
                    raise ValueError("this checkpoint was not trained for chat (no system prompt)")
                roles = {"blip": "blip", "result": "result"}
                msgs = [{"role": roles.get(x["role"], "user"), "content": str(x["content"])}
                        for x in req["messages"]][-60:]
                if not msgs or msgs[-1]["role"] != "user":
                    raise ValueError("last message must be from the user")
                use_search = bool(req.get("search", True))
                finder = (lambda q: web.search(q, set(m.chars))) if use_search else None
                events = chat_events(m, msgs, tokens, temp, finder)
                ctype = "application/x-ndjson"
            else:
                events = completion(m, str(req.get("prompt", "")), tokens, temp,
                                    bool(req.get("stop_newline", True)))
                ctype = "text/plain; charset=utf-8"
        except Exception as e:
            return self._json({"error": str(e)}, 400)

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Connection", "close")  # HTTP/1.0: body streams until close
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for chunk in events:
                self.wfile.write(chunk.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # user hit stop


def chat_events(m, msgs, tokens, temp, finder):
    """One JSON object per line: {"dropped": n}, {"tool": "search"|"calc"|"clock", "q": arg} (searches also
    send {"search": q}), {"result": text, "url": u}, {"t": chars}."""
    yield json.dumps({"dropped": m.chat_prompt(msgs)[1]}) + "\n"
    for ev in m.chat(msgs, tokens, temp, search=finder):
        if ev[0] == "text":
            yield json.dumps({"t": ev[1]}) + "\n"
        elif ev[0] == "search":
            yield json.dumps({"tool": "search", "q": ev[1], "search": ev[1]}) + "\n"
        elif ev[0] == "tool":
            yield json.dumps({"tool": ev[1], "q": ev[2]}) + "\n"
        else:
            yield json.dumps({"result": ev[1], "url": ev[2]}) + "\n"


def completion(m, prompt, tokens, temp, stop_newline):
    out = 0
    for ch in m.stream(prompt, tokens, temp):
        if ch == "\n" and out == 0:
            continue
        if ch == "\n" and stop_newline:
            return
        out += 1
        yield ch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = p.parse_args()
    if not checkpoints():
        raise SystemExit("no *.pt checkpoints found — run train.py first")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"blip chat on http://127.0.0.1:{a.port}  (models: {', '.join(checkpoints())}; search: {web.provider()})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
