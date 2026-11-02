"""Timeline side server: SSE state/playhead out, edits in, CORS."""
import http.client
import json
import socket
import threading
import time

import pytest

from studio.timeline_web import TimelineServer

STATE = {"total": 3.0, "selected": "a1", "grid": 0.1, "min": 0.2,
         "lanes": {"right": [{"id": "a1", "name": "reach", "kind": "pose",
                              "start": 0.0, "duration": 1.0}], "left": []}}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def srv():
    got = []
    s = TimelineServer("127.0.0.1", _free_port(), got.append)
    s.got = got
    s.start()
    yield s
    s.stop()


def _post(s, body, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=3)
    c.request("POST", "/edit", body if raw else json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    r.read()
    return r.status, r


def _first_event(s):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=3)
    c.request("GET", "/events")
    r = c.getresponse()
    ev = data = None
    while True:
        line = r.fp.readline().decode().rstrip("\n")
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
        elif line == "" and ev:
            break
    c.close()
    return ev, json.loads(data)


def test_edit_post_reaches_callback(srv):
    status, _ = _post(srv, {"op": "select", "id": "a1"})
    assert status == 204
    t0 = time.time()
    while not srv.got and time.time() - t0 < 1:
        time.sleep(0.01)
    assert srv.got == [{"op": "select", "id": "a1"}]


def test_state_sent_on_connect(srv):
    srv.publish(STATE)
    for _ in range(2):
        ev, data = _first_event(srv)
        assert ev == "state" and data == STATE


def test_cors_and_bad_json(srv):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3)
    c.request("OPTIONS", "/edit")
    r = c.getresponse()
    r.read()
    assert r.getheader("Access-Control-Allow-Origin") == "*"
    status, r = _post(srv, "{nope", raw=True)
    assert status == 400 and r.getheader("Access-Control-Allow-Origin") == "*"
    status, _ = _post(srv, "[1]", raw=True)
    assert status == 400
    time.sleep(0.1)
    assert srv.got == []


def test_callback_exception_does_not_kill_server():
    def boom(_):
        raise RuntimeError("x")
    s = TimelineServer("127.0.0.1", _free_port(), boom)
    s.start()
    try:
        assert _post(s, {"op": "select", "id": "a"})[0] == 204
        time.sleep(0.1)
        assert _post(s, {"op": "select", "id": "a"})[0] == 204
    finally:
        s.stop()


def test_playhead_event_and_restart_frees_port():
    port = _free_port()
    s = TimelineServer("127.0.0.1", port, lambda b: None)
    s.start()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    c.request("GET", "/events")
    r = c.getresponse()
    time.sleep(0.1)
    s.playhead(1.5)
    ev = data = None
    while data is None:
        line = r.fp.readline().decode().strip()
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            data = json.loads(line[5:])
    assert ev == "playhead"
    assert data == {"t": 1.5}
    s.stop()
    s2 = TimelineServer("127.0.0.1", port, lambda b: None)
    s2.start()
    s2.stop()


def test_iframe_html_embeds_page_and_port(srv):
    h = srv.iframe_html(150)
    assert h.startswith("<iframe") and "srcdoc=" in h and "height:150px" in h
    assert "{{PORT}}" not in h and str(srv.port) in h
    assert "<script>" not in h and "&lt;script&gt;" in h


def _req(s, method, path, body=b"", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=3)
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    if r.getheader("Content-Type") != "text/event-stream":
        r.read()
    status = r.status
    c.close()
    return status


def test_origin_check(srv):
    body = json.dumps({"op": "select", "id": "a1"})
    ct = {"Content-Type": "application/json"}
    # the real page: srcdoc iframe of the editor at http://<host>:8080, Host <host>:<port>
    assert _req(srv, "POST", "/edit", body, dict(ct, Origin="http://127.0.0.1:8080")) == 204
    assert _req(srv, "POST", "/edit", body, dict(ct, Origin="null")) == 204
    for bad in ("http://evil.example", "http://127.0.0.2:8080", "garbage"):
        assert _req(srv, "POST", "/edit", body, dict(ct, Origin=bad)) == 403
        assert _req(srv, "GET", "/events", headers={"Origin": bad}) == 403
    time.sleep(0.2)
    assert srv.got == [{"op": "select", "id": "a1"}] * 2


def test_content_length_capped(srv):
    for n, code in (("-1", 400), ("abc", 400), (str(64 * 1024 + 1), 413)):
        assert _req(srv, "POST", "/edit", b"{}", {"Content-Type": "application/json",
                                                   "Content-Length": n}) == code
    time.sleep(0.1)
    assert srv.got == []
