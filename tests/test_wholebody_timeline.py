"""Whole body tab, keyframe timeline: the timeline server's "wb" channel (the arm channel unchanged), the
state the panel publishes (lanes, starts, holds) and the page's edits (select, duration, order, delete,
undo, redo) applied to the same keyframe model. No robot, no browser."""
import http.client
import json
import socket
import time

import numpy as np
import pytest

from studio import wholebody as wb
from test_wholebody_arms import ARMS, squat
from test_wholebody_points import points_panel
from studio.timeline_web import TimelineServer


@pytest.fixture(scope="module")
def checker():
    return wb.Checker()


# ── server channels ──

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def srv():
    arm, wbe = [], []
    s = TimelineServer("127.0.0.1", _free_port(), arm.append)
    s.add_channel("wb", wbe.append)
    s.arm, s.wbe = arm, wbe
    s.start()
    yield s
    s.stop()


def _post(s, path, body):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=3)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    r.read()
    c.close()
    return r.status


def _first_event(s, path):
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=3)
    c.request("GET", path)
    r = c.getresponse()
    assert r.status == 200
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


def _wait(lst, n=1):
    t0 = time.time()
    while len(lst) < n and time.time() - t0 < 1:
        time.sleep(0.01)


def test_channels_are_separate(srv):
    assert _post(srv, "/wb/edit", {"op": "undo"}) == 204
    assert _post(srv, "/edit", {"op": "select", "id": "a"}) == 204
    _wait(srv.wbe)
    _wait(srv.arm)
    assert srv.wbe == [{"op": "undo"}] and srv.arm == [{"op": "select", "id": "a"}]
    srv.publish({"who": "arm"})
    srv.publish({"who": "wb"}, channel="wb")
    assert _first_event(srv, "/events") == ("state", {"who": "arm"})
    assert _first_event(srv, "/wb/events") == ("state", {"who": "wb"})
    srv.playhead(1.0, channel="wb")
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=3)      # the arm page: still its own state
    c.request("GET", "/events")
    r = c.getresponse()
    assert r.status == 200
    c.close()


@pytest.mark.parametrize("path", ["/nope/edit", "/arm/edit", "/wb/x", "/wb/edit/x", "/wb/edit/", "/wb/edit?x=1"])
def test_unknown_channel_paths(srv, path):
    assert _post(srv, path, {"op": "undo"}) == 404


def test_double_slash_is_not_a_channel(srv):
    """Checked on the router: http.server itself collapses a leading // on newer Pythons."""
    assert srv._route("//wb/edit", "edit") is None and srv._route("//wb/events", "events") is None


def test_iframe_mode(srv):
    h = srv.iframe_html(160, mode="wb")
    assert "height:160px" in h and "{{MODE}}" not in h and "MODE = &#x27;wb&#x27;" in h
    assert "MODE = &#x27;arm&#x27;" in srv.iframe_html()
    with pytest.raises(ValueError):
        srv.iframe_html(mode="legs")
    with pytest.raises(ValueError):
        srv.add_channel("arm", lambda b: None)


# ── panel ──

def three_keyframes(pnl, checker):
    p = squat(checker)
    pnl.wb.add("down", 3.0, p)
    q = p.copy()
    q.arms["right"] = ARMS["right"] + np.array([0, 0, 0, 0.2, 0, 0, 0])
    pnl.wb.add("reach", 1.0, q)
    r = q.copy()
    r.hands["right"] = 0.0
    pnl.wb.add("grip", 1.0, r)
    pnl._changed()
    return [k.id for k in pnl.wb.keyframes]


def state(pnl):
    return pnl.app.timeline_server.states["wb"][-1]


def test_state_lanes_starts_and_holds(checker):
    pnl = points_panel(checker)
    ids = three_keyframes(pnl, checker)
    st = state(pnl)
    assert st["total"] == pytest.approx(5.0) and st["min"] == wb.config.WB_MIN_DURATION
    assert list(st["lanes"]) == ["legs", "left", "right", "hands"]
    for lane in st["lanes"].values():
        assert [b["id"] for b in lane] == ids and [b["start"] for b in lane] == [0.0, 3.0, 4.0]
        assert [b["index"] for b in lane] == [0, 1, 2]
    hold = {k: [b["hold"] for b in v] for k, v in st["lanes"].items()}
    assert hold == {"legs": [False, True, True], "left": [False, True, True], "right": [False, False, True],
                    "hands": [True, True, False]}


def test_edits_from_the_timeline(checker):
    pnl = points_panel(checker)
    a, b, c = three_keyframes(pnl, checker)
    pnl._on_timeline_edit({"op": "select", "id": b})
    assert pnl.sel == b and state(pnl)["selected"] == b and pnl.kf_name.value == "reach"
    assert np.allclose(pnl.pose.arms["right"], pnl.wb.find(b).pose.arms["right"])
    pnl._on_timeline_edit({"op": "set_duration", "id": b, "duration": 1.73})
    assert pnl.wb.find(b).duration == pytest.approx(1.7) and state(pnl)["total"] == pytest.approx(5.7)
    pnl._on_timeline_edit({"op": "move", "id": c, "index": 0})        # standing -> squat in 1 s: refused
    assert [k.id for k in pnl.wb.keyframes] == [a, b, c] and pnl.app.said[-1]
    pnl._on_timeline_edit({"op": "move", "id": c, "index": 1})
    assert [k.id for k in pnl.wb.keyframes] == [a, c, b] and pnl.sel == c
    assert [x["id"] for x in state(pnl)["lanes"]["legs"]] == [a, c, b]
    pnl._on_timeline_edit({"op": "undo"})
    assert [k.id for k in pnl.wb.keyframes] == [a, b, c]
    pnl._on_timeline_edit({"op": "redo"})
    assert [k.id for k in pnl.wb.keyframes] == [a, c, b]
    pnl._on_timeline_edit({"op": "delete", "id": b})
    assert [k.id for k in pnl.wb.keyframes] == [a, c] and pnl.sel is None
    assert pnl.kf_pick.options[1:] == ["1. down (3.0 s)", "2. grip (1.0 s)"]   # the list follows


def test_refused_timeline_edits_keep_the_model(checker):
    pnl = points_panel(checker)
    a, b, c = three_keyframes(pnl, checker)
    n = len(pnl.app.timeline_server.states["wb"])
    pnl._on_timeline_edit({"op": "set_duration", "id": a, "duration": 0.5})   # standing -> squat in 0.5 s
    assert pnl.wb.find(a).duration == 3.0
    assert len(pnl.app.timeline_server.states["wb"]) == n + 1                  # republished: the page snaps back
    for bad, msg in [({"op": "move", "id": a, "index": 7}, "outside"), ({"op": "select", "id": "zz"}, "no such"),
                     ({"op": "set_duration", "id": a, "duration": "x"}, "bad timeline edit"),
                     ({"op": "set_duration", "id": a}, "bad timeline edit"), ({"op": "jump", "id": a}, "unknown")]:
        pnl._on_timeline_edit(bad)
        assert msg in pnl.app.said[-1]
    assert [k.id for k in pnl.wb.keyframes] == [a, b, c] and pnl.wb.find(a).duration == 3.0
    pnl._playing = True
    pnl._on_timeline_edit({"op": "delete", "id": a})
    assert "playing" in pnl.app.said[-1] and len(pnl.wb.keyframes) == 3
