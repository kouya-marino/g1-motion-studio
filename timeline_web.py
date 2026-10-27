"""Side HTTP server for the draggable timeline page.

The page lives in an <iframe srcdoc> inside viser's GUI (viser's add_html cannot run
scripts, an iframe can). It talks to this server directly: SSE for state/playhead going
out, POST /edit for edits coming in.
"""
import html
import json
import logging
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "web" / "timeline.html"
_CORS = {"Access-Control-Allow-Origin": "*",
         "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
         "Access-Control-Allow-Headers": "Content-Type"}


MAX_BODY = 64 * 1024                # bytes; a timeline edit is well under 1 KiB


def origin_ok(origin: Optional[str], host: Optional[str]) -> bool:
    """Only the editor's own page may talk to us: no Origin (not a browser page) or "null", or an
    Origin whose hostname is the one this request was sent to. The page is a srcdoc iframe of the
    editor (origin http://<host>:8080) calling http://<host>:<port>, so the hostnames match."""
    if origin is None or origin.strip() == "null":
        return True
    try:
        o = urlsplit(origin.strip()).hostname
        h = urlsplit("//" + (host or "").strip()).hostname
    except ValueError:
        return False
    return bool(o) and o == h


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TimelineServer:
    def __init__(self, host: str, port: int, on_edit: Callable[[dict], None]):
        self.host, self.port, self.on_edit = host, port, on_edit
        self._httpd = None
        self._thread = None
        self._lock = threading.Lock()
        self._subs = []
        self._state = None
        self._playhead = None

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._httpd is not None:
            return
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, ctype=None, body=b""):
                self.send_response(code)
                for k, v in _CORS.items():
                    self.send_header(k, v)
                if ctype:
                    self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_OPTIONS(self):
                self._send(204)

            def _origin_ok(self):
                return origin_ok(self.headers.get("Origin"), self.headers.get("Host"))

            def do_POST(self):
                if self.path != "/edit":
                    return self._send(404)
                if not self._origin_ok():
                    return self._send(403)
                try:
                    n = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    return self._send(400)
                if n < 0:
                    return self._send(400)
                if n > MAX_BODY:
                    self.close_connection = True         # the body is not read
                    return self._send(413)
                try:
                    body = json.loads(self.rfile.read(n).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("body must be an object")
                except (ValueError, UnicodeDecodeError):
                    return self._send(400)
                threading.Thread(target=outer._run_edit, args=(body,), daemon=True).start()
                self._send(204)

            def do_GET(self):
                if self.path != "/events":
                    return self._send(404)
                if not self._origin_ok():
                    return self._send(403)
                self.send_response(200)
                for k, v in _CORS.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q = queue.Queue()
                with outer._lock:
                    if outer._state is not None:
                        q.put(("state", outer._state))
                    if outer._playhead is not None:
                        q.put(("playhead", outer._playhead))
                    outer._subs.append(q)
                try:
                    while True:
                        try:
                            item = q.get(timeout=10)
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                            continue
                        if item is None:
                            break
                        ev, data = item
                        self.wfile.write(("event: %s\ndata: %s\n\n" % (ev, json.dumps(data))).encode())
                        self.wfile.flush()
                except Exception:
                    pass
                finally:
                    with outer._lock:
                        if q in outer._subs:
                            outer._subs.remove(q)

        self._httpd = _Server((self.host, self.port), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is None:
            return
        with self._lock:
            for q in self._subs:
                q.put(None)
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)
        self._httpd = self._thread = None

    # ---- editor -> page --------------------------------------------------
    def _broadcast(self, ev: str, data) -> None:
        with self._lock:
            for q in self._subs:
                q.put((ev, data))

    def publish(self, state: dict) -> None:
        with self._lock:
            self._state = state
        self._broadcast("state", state)

    def playhead(self, t: Optional[float]) -> None:
        data = {"t": t}
        with self._lock:
            self._playhead = data
        self._broadcast("playhead", data)

    # ---- page -> editor --------------------------------------------------
    def _run_edit(self, body: dict) -> None:
        try:
            self.on_edit(body)
        except Exception:
            log.exception("timeline on_edit failed for %r", body)

    # ---- markup ----------------------------------------------------------
    def iframe_html(self, height_px: int = 130) -> str:
        page = PAGE.read_text(encoding="utf-8").replace("{{PORT}}", str(self.port))
        doc = html.escape(page, quote=True)
        return ('<iframe srcdoc="%s" style="width:100%%;height:%dpx;border:0;display:block">'
                '</iframe>' % (doc, height_px))
