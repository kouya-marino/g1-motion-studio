"""The editor's remote backend (RemoteRunner) against g1_agent.py with the fake player on localhost, the
editor's robot flow on it, the backend choice, and the PC portability (no Unitree SDK, no systemctl)."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from g1 import g1_agent as ba
from core import config
from studio import editor
from g1 import robot_runner as rr
from test_g1_agent import FAKE, TOKEN, Served, _wait

OPEN = {s: 1.0 for s in config.SIDES}
REACH = {"right": np.array([-0.6, -0.3, 0.0, 0.8, 0.0, 0.0, 0.0]),
         "left": np.array([-0.6, 0.3, 0.0, 0.8, 0.0, 0.0, 0.0])}
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def served(tmp_path):
    flags = {"estop": False, "arm": False}
    agent = ba.Agent(player=FAKE, run_dir=str(tmp_path / "robot"), estop=lambda: flags["estop"],
                     arm_server=lambda: flags["arm"], hb_timeout=1.0, session_timeout=3.0)
    os.makedirs(agent.run_dir)
    srv = Served(agent)
    yield srv, flags
    agent.close()
    agent.runner.stop()
    srv.close()


def _runner(srv, **kw):
    lines, states, status = [], [], []
    r = rr.RemoteRunner(lines.append, url=srv.url, token=kw.pop("token", TOKEN), on_state=states.append,
                        on_status=status.append, **kw)
    return r, lines, states, status


def _run_file(tmp_path, text='{"version": 1, "steps": []}'):
    p = tmp_path / ".robot_run_test.json"
    p.write_bytes(text.encode())
    return str(p), hashlib.sha256(text.encode()).hexdigest()


def test_dry_run_play_stop(served, tmp_path):
    srv, _ = served
    r, lines, states, status = _runner(srv)
    try:
        _wait(lambda: r.connected)
        assert "connected (agent" in r.status_text() and "idle" in r.status_text() and status
        path, sha = _run_file(tmp_path)
        args = [path, "--expect-sha256", sha, "--iface", "eth0", "--speed", "0.25", "--no-hands"]
        with pytest.raises(editor.StepError, match="dry run first"):
            r.play("sig", args, lambda *a: None)
        done = threading.Event()
        r.dry_run("sig", args, lambda code, out: done.set())
        assert r.busy and r.mode == "dry"
        _wait(done.is_set)
        assert r.dry_ok_for == "sig" and not r.busy
        with pytest.raises(editor.StepError, match="dry run first"):
            r.play("other", args, lambda *a: None)              # sequence/options changed
        result = {}
        r.play("sig", args, lambda code, out: result.update(code=code, out=out))
        _wait(lambda: any("step 1/1" in l for l in lines))
        assert r.busy and r.mode == "play" and r.dry_ok_for is None
        _wait(lambda: states)                                   # STATE lines reach the 3D view
        assert not any(l.startswith("STATE") for l in lines)
        with pytest.raises(editor.StepError, match="already running"):
            r.read_pose("eth0", lambda *a: None)
        assert r.stop()
        _wait(lambda: "code" in result)
        assert result["code"] == 1 and any("released" in l for l in lines)
        _wait(lambda: not r.busy)
        assert not r.stop()
    finally:
        r.close()


def test_changed_run_file_is_not_uploaded(served, tmp_path):
    srv, _ = served
    r, *_ = _runner(srv)
    try:
        _wait(lambda: r.connected)
        path, sha = _run_file(tmp_path)
        with open(path, "a") as f:
            f.write(" ")
        with pytest.raises(editor.StepError, match="changed"):
            r.dry_run("sig", [path, "--expect-sha256", sha], lambda *a: None)
        with pytest.raises(editor.StepError, match="not supported"):
            r.dry_run("sig", [path, "--expect-sha256", sha, "--force-start"], lambda *a: None)
    finally:
        r.close()


def test_refusal_reaches_the_editor(served, tmp_path):
    srv, flags = served
    r, *_ = _runner(srv)
    try:
        _wait(lambda: r.connected)
        path, sha = _run_file(tmp_path)
        args = [path, "--expect-sha256", sha]
        done = threading.Event()
        r.dry_run("sig", args, lambda code, out: done.set())
        _wait(done.is_set)
        flags["estop"] = True
        with pytest.raises(editor.StepError, match="E-STOP"):
            r.play("sig", args, lambda *a: None)
        assert r.dry_ok_for is None                             # a new dry run is needed
        _wait(lambda: "LATCHED" in r.status_text())
    finally:
        r.close()


def test_read_pose_and_live_view(served):
    srv, _ = served
    r, lines, states, _ = _runner(srv)
    try:
        _wait(lambda: r.connected)
        ended = threading.Event()
        r.monitor("eth0", lambda code, out: ended.set())
        _wait(lambda: len(states) >= 3 and r.mode == "monitor")
        assert states[-1]["waist"] == [0, 0, 0]
        got = {}
        r.read_pose("eth0", lambda pose, out: got.update(pose=pose))   # the live view gives way
        _wait(lambda: "pose" in got)
        assert got["pose"]["right"][3] == 1.0
        _wait(ended.is_set)
        r.monitor("eth0", lambda code, out: ended.set())
        ended.clear()
        r.stop_monitor()
        _wait(ended.is_set)
    finally:
        r.close()


def test_lost_connection_stops_the_run(served, tmp_path):
    """The editor (PC) disappears mid-run: the agent misses the heartbeat and stops the run."""
    srv, _ = served
    r, lines, _, _ = _runner(srv)
    path, sha = _run_file(tmp_path)
    args = [path, "--expect-sha256", sha]
    done = threading.Event()
    _wait(lambda: r.connected)
    r.dry_run("sig", args, lambda code, out: done.set())
    _wait(done.is_set)
    result = {}
    r.play("sig", args, lambda code, out: result.update(code=code))
    _wait(lambda: srv.agent.runner.mode == "play")
    r.close()                                                   # heartbeat and stream gone
    _wait(lambda: result.get("code") == -1)                     # the editor is told at once
    t0 = time.time()
    _wait(lambda: not srv.agent.runner.busy, timeout=4)
    assert time.time() - t0 < 2.5
    assert any("no heartbeat" in l for l in srv.agent.lines)


def test_wrong_or_missing_token(served, tmp_path):
    srv, _ = served
    r, *_ = _runner(srv, token="wrong" * 10)
    try:
        _wait(lambda: r.error is not None)
        assert not r.connected and "not connected" in r.status_text()
        with pytest.raises(editor.StepError):
            r.monitor("eth0")
    finally:
        r.close()
    r = rr.RemoteRunner(lambda l: None, url=srv.url, token_file=str(tmp_path / "none.token"))
    assert "no token" in r.status_text()
    path, sha = _run_file(tmp_path)
    with pytest.raises(editor.StepError, match="no agent token"):
        r.dry_run("s", [path, "--expect-sha256", sha], lambda *a: None)
    assert not r.stop()
    r.close()


def test_backend_choice(monkeypatch):
    assert config.ROBOT_BACKEND == "remote" or "MOTION_STUDIO_ROBOT" in __import__("os").environ   # remote is the default
    assert isinstance(rr.make_runner(lambda l: None, backend="local"), rr.LocalRunner)
    assert editor.RobotRunner is rr.LocalRunner
    r = rr.make_runner(lambda l: None, backend="remote")
    try:
        assert isinstance(r, rr.RemoteRunner) and r.url == config.AGENT_URL
    finally:
        r.close()
    with pytest.raises(ValueError):
        rr.make_runner(lambda l: None, backend="cloud")


# ── the editor's robot flow on the remote backend ──

@pytest.fixture(scope="module")
def shared():
    st = editor.Studio()
    return st.arms, st.cc


@pytest.fixture
def app(shared, served, tmp_path, monkeypatch):
    srv, _ = served
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    studio = editor.Studio(*shared)
    studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    a = editor.EditorApp.__new__(editor.EditorApp)          # no viser: only what the robot flow uses
    a.studio, a.lock, a._sig_cache = studio, threading.RLock(), None
    a.said = []
    a._say = a.said.append
    a.robot_log, a.robot_md = [], SimpleNamespace(content="")
    a.backend_md = SimpleNamespace(content="")
    a.run_btn = SimpleNamespace(disabled=True)
    a.iface, a.speed = SimpleNamespace(value="eth0"), SimpleNamespace(value=0.5)
    a.use_hands, a.hold_end, a.ret = SimpleNamespace(value=False), SimpleNamespace(value=False), \
        SimpleNamespace(value=True)
    a.live_view = SimpleNamespace(value=False)
    a._robot_view = False
    a._set_robot_view = lambda on: setattr(a, "_robot_view", on)
    a.runner = rr.RemoteRunner(a._robot_line, url=srv.url, token=TOKEN, on_status=a._on_runner_status)
    _wait(lambda: a.runner.connected)
    yield a, srv
    a.runner.stop()
    a.runner.close()


def test_editor_flow_on_the_agent(app, tmp_path):
    a, srv = app
    assert "connected" in a.backend_md.content
    a._on_dry_run()
    _wait(lambda: not a.runner.busy and a.runner.dry_ok_for is not None)
    _wait(lambda: not a.run_btn.disabled)
    path, sha = a._run
    up = [f for f in os.listdir(srv.agent.run_dir) if f.startswith(ba.AGENT_RUN_PREFIX)]
    assert len(up) == 1                                       # the very bytes the editor wrote
    assert open(os.path.join(srv.agent.run_dir, up[0]), "rb").read() == open(path, "rb").read()
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    assert a.runner.dry_ok_for == a._run_signature()
    a.speed.value = 0.75                                      # an option changed: Play needs a new dry run
    a._invalidate_dry()
    assert a.runner.dry_ok_for is None and a.run_btn.disabled
    a._on_dry_run()
    _wait(lambda: not a.runner.busy and a.runner.dry_ok_for is not None)
    a.runner.play(a._run_signature(), a._run_args(), lambda code, out: a._after_run(code))
    _wait(lambda: any("step 1/1" in l for l in a.robot_log))
    a._on_dry_run()                                           # refused while the player runs
    assert "player is running" in a.said[-1]
    a._on_stop()
    assert "STOP sent" in a.said[-1]
    _wait(lambda: "robot run ended with code 1" in a.said[-1])


# ── PC portability ──

def test_editor_imports_and_builds_without_sdk_or_systemctl(tmp_path):
    """On a PC: no unitree_sdk2py, no systemctl on PATH, the model from MOTION_STUDIO_MODEL_DIR."""
    model = os.path.realpath(os.path.join(HERE, "model", "meshes", ".."))
    code = ("import sys; sys.modules['unitree_sdk2py'] = None\n"
            "import shutil; assert shutil.which('systemctl') is None\n"
            "from core import config\nfrom studio import editor, wholebody\nfrom g1 import robot_runner\n"
            f"assert config.URDF_PATH.startswith({model!r}), config.URDF_PATH\n"
            "st = editor.Studio()\n"
            "r = robot_runner.make_runner(print, backend='remote'); r.close()\n"
            "print('ok')\n")
    env = dict(os.environ, PATH=str(tmp_path), MOTION_STUDIO_MODEL_DIR=model,
               MOTION_STUDIO_AGENT_TOKEN_FILE=str(tmp_path / "none"))
    p = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=300)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout[-2000:]
