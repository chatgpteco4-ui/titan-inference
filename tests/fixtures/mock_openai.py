"""A deterministic mock OpenAI-compatible completion server for protocol tests.

PROVENANCE: hand-written test double (synthetic contract test). It exercises process
lifecycle, readiness, effective-configuration read-back, SSE streaming, usage accounting and
the quality check. It is NOT an inference engine and produces no evidence about one.

Behaviour: at most ``parallel`` requests decode concurrently (others queue); TTFT is a fixed
prefill delay; each further token costs ``token_ms * (1 + 0.15 * active)``; output text is a
deterministic function of the prompt so greedy outputs are reproducible.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    parallel = 1
    n_ctx = 1024
    token_ms = 2.0
    prefill_ms = 5.0
    active = 0
    lock = threading.Lock()
    slots: threading.Semaphore


def _words(prompt: str, n: int) -> list[str]:
    h = hashlib.sha256(prompt.encode()).digest()
    return [f" w{h[i % len(h)] + i}" for i in range(n)]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt: str, *args: object) -> None:  # keep test output quiet
        return

    def _json(self, code: int, obj: object) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/props":
            self._json(
                200,
                {
                    "total_slots": State.parallel,
                    "build_info": "mock-0",
                    "default_generation_settings": {"n_ctx": State.n_ctx},
                },
            )
        elif self.path == "/v1/models":
            self._json(200, {"data": [{"id": "mock"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/completions":
            self._json(404, {"error": "not found"})
            return
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        n = int(req.get("max_tokens", 16))
        prompt = str(req.get("prompt", ""))
        words = _words(prompt, n)
        with State.slots:
            with State.lock:
                State.active += 1
            try:
                if not req.get("stream"):
                    time.sleep((State.prefill_ms + n * State.token_ms) / 1000.0)
                    self._json(
                        200,
                        {
                            "choices": [{"text": "".join(words), "finish_reason": "length"}],
                            "usage": {"completion_tokens": n, "prompt_tokens": len(prompt.split())},
                        },
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(State.prefill_ms / 1000.0)
                for i, w in enumerate(words):
                    if i:
                        time.sleep(State.token_ms * (1 + 0.15 * State.active) / 1000.0)
                    chunk = {"choices": [{"text": w, "index": 0, "finish_reason": None}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                final = {
                    "choices": [{"text": "", "index": 0, "finish_reason": "length"}],
                    "usage": {"completion_tokens": n, "prompt_tokens": len(prompt.split())},
                }
                self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            finally:
                with State.lock:
                    State.active -= 1


def serve(port: int, parallel: int, n_ctx: int, token_ms: float = 2.0) -> None:
    State.parallel = parallel
    State.n_ctx = n_ctx
    State.token_ms = token_ms
    State.slots = threading.Semaphore(parallel)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    print(f"mock server listening on 127.0.0.1:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":  # pragma: no cover
    serve(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
