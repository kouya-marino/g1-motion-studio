"""Side HTTP server for the draggable timeline page.

The page lives in an <iframe srcdoc> inside viser's GUI (viser's add_html cannot run
scripts, an iframe can). It talks to this server directly: SSE for state/playhead going
out, POST /edit for edits coming in.

Channels: the arm editor's timeline is the default channel "arm" (GET /events, POST /edit);
other channels (the Whole body tab's keyframe timeline: "wb") use /<name>/events and
/<name>/edit, each with its own state, playhead and edit callback, on the same server and
the same page (MODE in the page picks the channel and its lanes).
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


ARM = "arm"                         # the default channel: the arm editor's timeline


class _Channel:
    def __init__(self, on_edit: Callable[[dict], None]):
        self.on_edit = on_edit
        self.subs = []
        self.state = None
        self.playhead = None


class TimelineServer:
    def __init__(self, host: str, port: int, on_edit: Callable[[dict], None]):
        self.host, self.port = host, port
        self._httpd = None
        self._thread = None
        self._lock = threading.Lock()
        self._ch = {ARM: _Channel(on_edit)}

    @property
    def on_edit(self) -> Callable[[dict], None]:
        return self._ch[ARM].on_edit

    def add_channel(self, name: str, on_edit: Callable[[dict], None]) -> None:
        """Another timeline on this server: /<name>/events and /<name>/edit."""
        if not name.isalnum() or name == ARM:
            raise ValueError(f"bad channel name {name!r}")
        with self._lock:
            self._ch[name] = _Channel(on_edit)

    def _route(self, path: str, what: str) -> Optional[str]:
        """The channel of a request path ('/events' -> arm, '/wb/events' -> wb), else None."""
        if path == "/" + what:
            return ARM
        with self._lock:
            names = [n for n in self._ch if n != ARM]
        return next((n for n in names if path == f"/{n}/{what}"), None)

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
                ch = outer._route(self.path, "edit")
                if ch is None:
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
                threading.Thread(target=outer._run_edit, args=(body, ch), daemon=True).start()
                self._send(204)

            def do_GET(self):
                name = outer._route(self.path, "events")
                if name is None:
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
                    ch = outer._ch[name]
                    if ch.state is not None:
                        q.put(("state", ch.state))
                    if ch.playhead is not None:
                        q.put(("playhead", ch.playhead))
                    ch.subs.append(q)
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
                        if q in ch.subs:
                            ch.subs.remove(q)

        self._httpd = _Server((self.host, self.port), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is None:
            return
        with self._lock:
            for ch in self._ch.values():
                for q in ch.subs:
                    q.put(None)
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)
        self._httpd = self._thread = None

    # ---- editor -> page --------------------------------------------------
    def _set(self, channel: str, ev: str, data) -> None:
        """Remember the channel's latest state / playhead (sent to new pages) and send it to its pages."""
        with self._lock:
            ch = self._ch[channel]
            setattr(ch, ev, data)
            for q in ch.subs:
                q.put((ev, data))

    def publish(self, state: dict, channel: str = ARM) -> None:
        self._set(channel, "state", state)

    def playhead(self, t: Optional[float], channel: str = ARM) -> None:
        self._set(channel, "playhead", {"t": t})

    # ---- page -> editor --------------------------------------------------
    def _run_edit(self, body: dict, channel: str = ARM) -> None:
        try:
            self._ch[channel].on_edit(body)
        except Exception:
            log.exception("timeline on_edit failed for %r", body)

    # ---- markup ----------------------------------------------------------
    def iframe_html(self, height_px: int = 130, mode: str = ARM) -> str:
        if mode not in self._ch:
            raise ValueError(f"no timeline channel {mode!r}")
        page = (PAGE.read_text(encoding="utf-8").replace("{{PORT}}", str(self.port))
                .replace("{{MODE}}", mode))
        doc = html.escape(page, quote=True)
        return ('<iframe srcdoc="%s" style="width:100%%;height:%dpx;border:0;display:block">'
                '</iframe>' % (doc, height_px))
