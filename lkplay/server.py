"""Tiny local web server (stdlib only): serves the GUI, a JSON API and an
event stream (SSE). Bound to 127.0.0.1 so only this computer can reach it."""
import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/favicon.ico":
                svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="8" y="8" width="16" '
                       'height="16" rx="3" fill="#1fd1a8" transform="rotate(45 16 16)"/></svg>')
                self._send(200, svg, "image/svg+xml")
            elif self.path == "/api/state":
                self._send(200, app.state())
            elif self.path == "/events":
                self._events()
            else:
                self._send(404, {"error": "not found"})

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = app.bus.subscribe()
            try:
                self.wfile.write(b": hello\n\n")
                self.wfile.flush()
                while True:
                    try:
                        kind, payload = q.get(timeout=10)
                        msg = "data: " + json.dumps(dict(payload, t=kind)) + "\n\n"
                    except queue.Empty:
                        msg = ": keepalive\n\n"
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                app.bus.unsubscribe(q)

        def do_POST(self):
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and origin.split("://", 1)[-1] != host:
                return self._send(403, {"error": "bad origin"})
            if self.path.startswith("/lesson_upload"):
                return self._lesson_upload()
            if self.path.startswith("/upload"):
                return self._upload()
            if not self.path.startswith("/api/"):
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, app.call(self.path[5:], data))
            except KeyError as e:
                self._send(404, {"error": f"unknown call {e}"})
            except (ValueError, TypeError) as e:
                self._send(400, {"error": str(e)})

        def _lesson_upload(self):
            """A MIDI file picked in the lesson screen: parsed in memory, kept in the lessons folder."""
            from urllib.parse import parse_qs, urlparse
            from . import smf
            q = parse_qs(urlparse(self.path).query)
            name = (q.get("name") or ["lesson"])[0]
            if name.lower().endswith((".mid", ".midi")):
                name = name.rsplit(".", 1)[0]
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > smf.MAX_BYTES:
                return self._send(400, {"error": "empty or too large"})
            try:
                data = self.rfile.read(n)
                app.lesson.load_bytes(data, name)
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            self._send(200, {"ok": True})

        def _upload(self):
            """Browser file picker -> raw body -> library import."""
            from urllib.parse import parse_qs, urlparse
            import shutil
            import tempfile
            q = parse_qs(urlparse(self.path).query)
            name = (q.get("name") or ["My instrument"])[0]
            kind = (q.get("kind") or [None])[0]
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 2 * 1024 ** 3:
                return self._send(400, {"error": "empty or too large"})
            fd, tmp = tempfile.mkstemp(prefix="lkplay-up-")
            try:
                with os.fdopen(fd, "wb") as f:
                    left = n
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise ValueError("upload cut off")
                        f.write(chunk)
                        left -= len(chunk)
                app.library.import_file(tmp, name, kind, delete_after=True)
            except (ValueError, OSError) as e:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return self._send(400, {"error": str(e)})
            self._send(200, {"ok": True})

    return Handler


def start_server(app, port=8765, host="127.0.0.1"):
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
