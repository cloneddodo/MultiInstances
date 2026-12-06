"""Oracle mock of an OpenAI-compatible server, for testing the harness
without a GPU. It reads the ledger lines out of the prompt and answers the
four questions correctly, streamed as SSE, with a fake usage block.

  python tests/mock_server.py --port 8000 [--reject-over 40000] [--delay 0.05]

--reject-over N   answer HTTP 400 "maximum context length" when the prompt
                  has more than N characters (simulates the capacity cliff)
--delay S         seconds between streamed tokens (gives TTFT/decode shape)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_LEDGER = re.compile(r"^LEDGER (TAG-\d\d) = (\d+)$", re.M)
_Q = re.compile(r"q([123]): What is the value of (TAG-\d\d)\?")
_SUM = re.compile(r"value of (TAG-\d\d) plus the value of (TAG-\d\d)\?")


def oracle(prompt: str) -> str:
    vals = {t: int(v) for t, v in _LEDGER.findall(prompt)}
    lines = [f"q{q}: {vals[t]}" for q, t in _Q.findall(prompt)]
    a, b = _SUM.search(prompt).groups()
    lines.append(f"q4: {vals[a]} + {vals[b]} = {vals[a] + vals[b]}")
    return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    reject_over = None
    delay = 0.0

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/tokenize":
            text = body.get("content") or body.get("prompt") or ""
            out = json.dumps({"tokens": [0] * (len(text) // 3)}).encode()   # pretend 3 chars/token
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)
            return
        prompt = body["messages"][-1]["content"]
        if self.reject_over and len(prompt) > self.reject_over:
            msg = json.dumps({"error": {"message": "This model's maximum context length is exceeded"}})
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(msg.encode())
            return
        text = oracle(prompt)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        tokens = re.findall(r"\S+\s*", text)
        for tok in tokens:
            chunk = {"choices": [{"delta": {"content": tok}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(self.delay)
        usage = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": len(prompt) // 3,
                           "completion_tokens": len(tokens)}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reject-over", type=int, default=None)
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    Handler.reject_over = a.reject_over
    Handler.delay = a.delay
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
