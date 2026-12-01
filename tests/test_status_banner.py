"""Status lines become coloured notifications: refusals red, warnings orange, success green, progress nothing."""
import pytest

from studio import status_banner as sb


@pytest.mark.parametrize("msg", [
    "collision at 7.7 s: right hand (palm) 0.8 cm from the table top (min 1 cm) (blocks 'back above table' R)",
    "dry run refused: see the Robot log",
    "that position is out of reach with this hand orientation",
    "'back above table': too fast (3.7 rad/s, limit 3.0); make it longer",
    "'back above table': the right hand's straight line cannot be followed (out of reach or an arm flip)",
    "robot run ended with code 1: see the Robot log",
    "table changed, but the sequence hits it: collision at 2.0 s",
    "no arm/approach can pick at (0.35, -0.20, 0.16): out of reach",
    "run the dry run first (the sequence or options changed since)",
])
def test_errors_are_red(msg):
    assert sb.status_level(msg) == sb.ERROR


@pytest.mark.parametrize("msg", [
    "'p1' moved to (0.30, -0.20, 0.10); late by 0.2 s",
    "Plan pick cancelled",
    "preview is playing",
    "robot pose taken, but it is within 1 cm of the table",
])
def test_warnings_are_orange(msg):
    assert sb.status_level(msg) == sb.WARNING


@pytest.mark.parametrize("msg", [
    "planned: right arm from the front, first raised above the table, water bottle centre (0.35, -0.20, 0.16)",
    "dry run OK: Play on robot is enabled",
    "robot run finished",
    "added 'back above table' (right, joint) at 7.0–8.5 s",
    "loaded session_chips_r1 (6 blocks, 9.5 s)",
    "moved",
    "ok",
    "arms back to home",
])
def test_success_is_green(msg):
    assert sb.status_level(msg) == sb.OK


@pytest.mark.parametrize("msg", [
    "planning: trying right/above (6 of 70) — Cancel planning stops it",
    "reading the robot's arm pose ...",
    "playing on the robot: STOP releases the arms",
    "selected 'grasp' (right, 5.0–6.0 s)",
    "",
])
def test_progress_and_notes_show_nothing(msg):
    assert sb.status_level(msg) is None


class FakeHandle:
    def __init__(self, log):
        self.log, self.removed = log, False

    def remove(self):
        self.removed = True


class FakeClient:
    def __init__(self):
        self.shown = []

    def add_notification(self, title, body, **kw):
        h = FakeHandle(self.shown)
        self.shown.append((title, body, kw, h))
        return h


class FakeServer:
    def __init__(self, n=2):
        self.clients = {i: FakeClient() for i in range(n)}

    def get_clients(self):
        return self.clients


def test_banner_shows_on_every_client_and_replaces_the_previous():
    srv = FakeServer()
    b = sb.Banner(srv)
    assert b.show("dry run refused: see the Robot log") == sb.ERROR
    for c in srv.clients.values():
        title, body, kw, h = c.shown[-1]
        assert kw["color"] == "red" and kw["auto_close_seconds"] is None and "refused" in body
    first = [c.shown[-1][3] for c in srv.clients.values()]
    assert b.show("robot run finished") == sb.OK
    assert all(h.removed for h in first)
    assert all(c.shown[-1][2]["color"] == "green" and c.shown[-1][2]["auto_close_seconds"] == sb.OK_S
               for c in srv.clients.values())


def test_progress_leaves_the_last_banner_and_a_broken_client_is_ignored():
    srv = FakeServer(1)
    b = sb.Banner(srv)
    b.show("robot run finished")
    n = len(srv.clients[0].shown)
    assert b.show("planning: trying right/front (1 of 70)") is None
    assert len(srv.clients[0].shown) == n

    class Broken:
        def add_notification(self, *a, **k):
            raise RuntimeError("tab closed")
    srv.clients[1] = Broken()
    assert b.show("collision at 1.0 s: right hand 0.5 cm from the table top") == sb.ERROR


def test_disabled_banner_shows_nothing():
    srv = FakeServer(1)
    b = sb.Banner(srv, enabled=False)
    assert b.show("dry run refused") == sb.ERROR and srv.clients[0].shown == []
