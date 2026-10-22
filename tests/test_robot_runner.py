"""Editor -> player process: dry run gates Play, STOP sends SIGINT (smooth release), read pose."""
import os
import threading
import time

import pytest

import editor

FAKE = os.path.join(os.path.dirname(__file__), "fake_player.py")


def _runner():
    lines = []
    return editor.RobotRunner(lines.append, player=FAKE), lines


def _wait(cond, timeout=5.0):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        time.sleep(0.02)
    assert cond()


def test_play_needs_a_matching_dry_run():
    r, _ = _runner()
    with pytest.raises(editor.StepError, match="dry run first"):
        r.play("sig-A", ["x.json"], lambda *a: None)
    done = threading.Event()
    r.dry_run("sig-A", ["x.json"], lambda code, out: done.set())
    _wait(done.is_set)
    assert r.dry_ok_for == "sig-A"
    with pytest.raises(editor.StepError):
        r.play("sig-B", ["x.json"], lambda *a: None)          # sequence/options changed


def test_stop_sends_sigint_and_player_releases():
    r, lines = _runner()
    done = threading.Event()
    r.dry_run("s", ["x.json"], lambda c, o: done.set())
    _wait(done.is_set)
    result = {}
    r.play("s", ["x.json"], lambda code, out: result.update(code=code))
    _wait(lambda: any("step 1/1" in l for l in lines))
    assert r.busy and r.dry_ok_for is None                    # each run needs a fresh dry run
    assert r.stop()
    _wait(lambda: "code" in result)
    assert result["code"] == 1 and any("released" in l for l in lines)
    assert not r.stop()                                       # nothing left to stop


def test_read_pose():
    r, _ = _runner()
    got = {}
    r.read_pose("eth0", lambda pose, out: got.update(pose=pose))
    _wait(lambda: "pose" in got)
    assert got["pose"]["right"][3] == 1.0


def test_only_one_process_at_a_time():
    r, _ = _runner()
    done = threading.Event()
    r.dry_run("s", ["x.json"], lambda c, o: done.set())
    _wait(done.is_set)
    r.play("s", ["x.json"], lambda *a: None)
    with pytest.raises(editor.StepError, match="already running"):
        r.read_pose("eth0", lambda *a: None)
    r.stop()


def test_state_lines_go_to_the_view_not_the_log():
    lines, states = [], []
    r = editor.RobotRunner(lines.append, player=FAKE, on_state=states.append)
    r.monitor("eth0")
    _wait(lambda: len(states) >= 3)
    assert states[-1]["waist"] == [0, 0, 0] and not any(l.startswith("STATE") for l in lines)
    r.stop_monitor()
    _wait(lambda: not r.busy)


def test_run_replaces_the_monitor_and_streams_state():
    lines, states = [], []
    r = editor.RobotRunner(lines.append, player=FAKE, on_state=states.append)
    r.monitor("eth0")
    _wait(lambda: len(states) >= 1)
    done = threading.Event()
    r.dry_run("s", ["x.json"], lambda c, o: done.set())     # monitor gives way
    _wait(done.is_set)
    assert r.dry_ok_for == "s"
    r.play("s", ["x.json"], lambda *a: None)
    _wait(lambda: any(st["left"][3] == 0.5 for st in states))  # --stream-state reached the view
    assert r.mode == "play" and r.stop()
