"""g1_agent.py with a fake player (tests/fake_player.py) on localhost: nothing here can reach the robot.

Token, one client, dry run -> signature with sha256, Play gates (sha, signature, busy, E-STOP, arm server,
heartbeat), heartbeat loss -> STOP, STOP without a stream, E-STOP during a run -> STOP."""
import hashlib
import json
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from websockets.sync.client import connect

from g1 import g1_agent as ba
from core import config

FAKE = os.path.join(os.path.dirname(__file__), "fake_player.py")
TOKEN = "t" * 64
AUTH = {"Authorization": "Bearer " + TOKEN}
SEQ = json.dumps({"version": 1, "steps": []}, indent=1)
SHA = hashlib.sha256(SEQ.encode()).hexdigest()
OPTS = {"speed": 0.25, "hands": False, "return": True, "hold_at_end": 0.0}


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait(cond, timeout=8.0):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        time.sleep(0.02)
    assert cond()


class Served:
    """The agent's web app on a free localhost port, in a thread."""

    def __init__(self, agent):
        self.agent = agent
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cfg = uvicorn.Config(ba.create_app(agent, TOKEN), host="127.0.0.1", port=self.port, ws="websockets",
                             log_level="warning")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        _wait(lambda: self.server.started)

    def close(self):
        self.server.should_exit = True
        self.thread.join(5)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PLAYER_ARGS", str(tmp_path / "args.jsonl"))
    flags = {"estop": False, "arm": False}
    agent = ba.Agent(player=FAKE, run_dir=str(tmp_path), estop=lambda: flags["estop"],
                     arm_server=lambda: flags["arm"], hand_ports={"left": "/nonexistent", "right": __file__},
                     hb_timeout=1.0, session_timeout=3.0)
    srv = Served(agent)
    yield srv, flags, tmp_path
    agent.close()
    agent.runner.stop()
    srv.close()


class Client:
    """A raw stream client: collects messages; heartbeat on/off."""

    def __init__(self, url, token=TOKEN):
        self.ws = connect("ws" + url[4:] + "/stream", additional_headers={"Authorization": "Bearer " + token},
                          open_timeout=3)
        self.hello = json.loads(self.ws.recv(timeout=3))
        self.session = self.hello.get("session")
        self.msgs = []
        self.beat = threading.Event()
        self.beat.set()
        self.gone = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._beat, daemon=True).start()

    def _read(self):
        try:
            for m in self.ws:
                self.msgs.append(json.loads(m))
        except Exception:
            pass
        self.gone.set()

    def _beat(self):
        while not self.gone.is_set():
            if self.beat.is_set():
                try:
                    self.ws.send(json.dumps({"type": "hb"}))
                except Exception:
                    return
            time.sleep(0.1)

    def headers(self):
        return dict(AUTH, **{"X-Session": self.session})

    def logs(self):
        return [m["line"] for m in self.msgs if m["type"] == "log"]

    def results(self):
        return [m for m in self.msgs if m["type"] == "result"]

    def close(self):
        self.gone.set()
        self.ws.close()


def _dry(srv, c, content=SEQ, sha=SHA, opts=OPTS):
    return httpx.post(srv.url + "/dry-run", headers=c.headers(), timeout=30,
                      json={"content": content, "sha256": sha, "options": opts})


def _play(srv, c, d, **over):
    body = {"run_id": d["run_id"], "sha256": d["sha256"], "signature": d["signature"]}
    body.update(over)
    return httpx.post(srv.url + "/play", headers=c.headers(), json=body, timeout=10)


def test_token_required(env):
    srv, _, _ = env
    assert httpx.get(srv.url + "/status").status_code == 401
    assert httpx.get(srv.url + "/status", headers={"Authorization": "Bearer nope"}).status_code == 401
    r = httpx.post(srv.url + "/stop", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    r = httpx.post(srv.url + "/dry-run", json={"content": SEQ, "sha256": SHA, "options": OPTS})
    assert r.status_code == 401
    st = httpx.get(srv.url + "/status", headers=AUTH).json()["status"]
    assert st["version"] == ba.VERSION and st["busy"] is False and st["estop"] is False
    assert st["hands"] == {"left": False, "right": True}
    with pytest.raises(Exception):
        Client(srv.url, token="wrong")
    assert not srv.agent.session                               # nothing attached


def test_one_client_at_a_time(env):
    srv, _, _ = env
    a = Client(srv.url)
    assert a.hello["type"] == "hello" and a.session
    b = connect("ws" + srv.url[4:] + "/stream", additional_headers=AUTH, open_timeout=3)
    assert json.loads(b.recv(timeout=3))["type"] == "refused"
    b.close()
    r = httpx.post(srv.url + "/read-pose", headers=dict(AUTH, **{"X-Session": "someone-else"}))
    assert r.status_code == 409 and "another client" in r.json()["detail"]
    a.close()
    _wait(lambda: srv.agent.session is None)
    c = Client(srv.url)                                        # free again
    assert c.hello["type"] == "hello"
    c.close()


def test_actions_need_the_stream(env):
    srv, _, _ = env
    r = httpx.post(srv.url + "/dry-run", headers=AUTH, json={"content": SEQ, "sha256": SHA, "options": OPTS})
    assert r.status_code == 409 and "stream" in r.json()["detail"]


def test_dry_run_answers_signature_with_sha_and_builds_the_command_line(env):
    srv, _, tmp = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert d["ok"] and d["code"] == 0 and d["sha256"] == SHA and d["signature"]
    assert any("dry run: nothing sent" in l for l in d["output"])
    path = tmp / d["run_id"]
    assert path.read_bytes() == SEQ.encode()                   # saved as uploaded
    args = json.loads((tmp / "args.jsonl").read_text().splitlines()[-1])
    assert args[:3] == [str(path), "--expect-sha256", SHA] and "--dry-run" in args
    assert "--no-hands" in args and "--force-start" not in args and "--speed" in args
    # the upload must match its sha256; unknown options are refused, never passed on
    assert _dry(srv, c, sha="0" * 64).status_code == 400
    r = _dry(srv, c, opts=dict(OPTS, force_start=True))
    assert r.status_code == 400 and "unknown" in r.json()["detail"]
    assert _dry(srv, c, opts=dict(OPTS, speed=5)).status_code == 400
    _wait(lambda: any(m["type"] == "log" and "dry run: nothing sent" in m["line"] for m in c.msgs))
    c.close()


def test_play_gates(env):
    srv, flags, tmp = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    r = _play(srv, c, d, sha256="1" * 64)
    assert r.status_code == 409 and "dry run first" in r.json()["detail"]
    r = _play(srv, c, d, signature="x" * 64)
    assert r.status_code == 409
    r = _play(srv, c, d, run_id="nope.json")
    assert r.status_code == 409
    flags["estop"] = True
    r = _play(srv, c, d)
    assert r.status_code == 423 and "E-STOP" in r.json()["detail"]
    flags["estop"], flags["arm"] = False, True
    r = _play(srv, c, d)
    assert r.status_code == 409 and config.ARM_SERVER_UNIT in r.json()["detail"]
    flags["arm"] = False
    (tmp / d["run_id"]).write_text(SEQ + " ")                  # changed on disk after the dry run
    r = _play(srv, c, d)
    assert r.status_code == 409 and "changed" in r.json()["detail"]
    d = _dry(srv, c).json()
    r = _play(srv, c, d)
    assert r.status_code == 200 and r.json()["status"]["mode"] == "play"
    _wait(lambda: "--yes" in (tmp / "args.jsonl").read_text().splitlines()[-1])     # the player started
    args = json.loads((tmp / "args.jsonl").read_text().splitlines()[-1])
    assert args[:3] == [str(tmp / d["run_id"]), "--expect-sha256", SHA]
    assert _play(srv, c, d).status_code == 409                 # busy (and the dry run is used up)
    assert _dry(srv, c).status_code == 409                     # no dry run while playing
    assert httpx.post(srv.url + "/read-pose", headers=c.headers()).status_code == 409
    assert httpx.post(srv.url + "/stop", headers=AUTH).json()["stopped"]
    _wait(lambda: c.results())
    assert c.results()[0]["code"] == 1 and any("released" in l for l in c.logs())
    c.close()


def test_heartbeat_loss_stops_the_run(env):
    srv, _, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert _play(srv, c, d).status_code == 200
    _wait(lambda: any("step 1/1" in l for l in c.logs()))
    c.beat.clear()                                             # Wi-Fi gone: no more heartbeats
    t0 = time.time()
    _wait(lambda: c.results(), timeout=5)
    assert time.time() - t0 < 2.5                               # stopped after ~1 s, not after the 5 s run
    assert c.results()[0]["code"] == 1
    assert any("no heartbeat" in l for l in c.logs()) and any("released" in l for l in c.logs())
    c.close()


def test_stream_closed_stops_the_run(env):
    srv, _, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert _play(srv, c, d).status_code == 200
    _wait(lambda: srv.agent.runner.mode == "play")
    c.close()
    _wait(lambda: not srv.agent.runner.busy, timeout=4)
    assert any("no heartbeat" in l for l in srv.agent.lines)


def test_play_refused_without_a_fresh_heartbeat(env):
    srv, _, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    c.beat.clear()
    time.sleep(1.3)
    r = _play(srv, c, d)
    assert r.status_code == 409 and "heartbeat" in r.json()["detail"]
    c.close()


def test_stop_without_a_stream(env):
    srv, _, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert _play(srv, c, d).status_code == 200
    _wait(lambda: any("step 1/1" in l for l in c.logs()))
    r = httpx.post(srv.url + "/stop", headers=AUTH)            # no X-Session: STOP works from anywhere
    assert r.status_code == 200 and r.json()["stopped"]
    _wait(lambda: c.results())
    assert c.results()[0]["code"] == 1
    assert sum("STOP from the editor" in l for l in c.logs()) == 1
    assert httpx.post(srv.url + "/stop", headers=AUTH).json()["stopped"] is False
    c.close()


def test_one_sigint_per_run(env, monkeypatch):
    """STOP pressed again, heartbeat loss and E-STOP together: the player gets ONE SIGINT (a second one
    could interrupt its release)."""
    srv, flags, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert _play(srv, c, d).status_code == 200
    _wait(lambda: any("step 1/1" in l for l in c.logs()))
    real, sent = srv.agent.runner.stop, []
    monkeypatch.setattr(srv.agent.runner, "stop", lambda: sent.append(1) or True)
    assert srv.agent.stop() and srv.agent.stop()
    flags["estop"] = True
    time.sleep(0.3)                                            # the watchdog sees the E-STOP too
    assert sent == [1]
    assert real()
    _wait(lambda: c.results())
    c.close()


def test_estop_during_a_run_stops_it(env):
    srv, flags, _ = env
    c = Client(srv.url)
    d = _dry(srv, c).json()
    assert _play(srv, c, d).status_code == 200
    _wait(lambda: any("step 1/1" in l for l in c.logs()))
    flags["estop"] = True
    _wait(lambda: c.results(), timeout=4)
    assert any("E-STOP" in l for l in c.logs())
    c.close()


def test_silent_client_is_dropped(env):
    srv, _, _ = env
    a = Client(srv.url)
    a.beat.clear()
    _wait(lambda: srv.agent.session is None, timeout=6)
    b = Client(srv.url)
    assert b.hello["type"] == "hello"
    b.close()
    a.close()


def test_live_view_and_read_pose(env):
    srv, _, _ = env
    c = Client(srv.url)
    r = httpx.post(srv.url + "/live", headers=c.headers(), json={"on": True})
    assert r.status_code == 200
    _wait(lambda: sum(m["type"] == "state" for m in c.msgs) >= 3)
    st = httpx.get(srv.url + "/status", headers=AUTH).json()["status"]
    assert st["mode"] == "monitor" and st["lowstate_age"] is not None
    r = httpx.post(srv.url + "/read-pose", headers=c.headers(), timeout=30)   # the live view gives way
    assert r.status_code == 200 and r.json()["pose"]["right"][3] == 1.0
    _wait(lambda: any(m["mode"] == "monitor" for m in c.results()))
    c.close()


def test_estop_file_is_read_fail_safe(tmp_path):
    p = tmp_path / "estop.json"
    assert ba.estop_active(str(p)) is False                    # missing: not latched
    p.write_text('{"active": true}')
    assert ba.estop_active(str(p)) is True
    p.write_text('{"active": false}')
    assert ba.estop_active(str(p)) is False
    p.write_text("{broken")
    assert ba.estop_active(str(p)) is True                     # corrupt: latched


def test_no_estop_file_configured_is_latched_and_refuses_to_start(tmp_path, monkeypatch):
    """G1_STACK and ESTOP_STATE_FILE unset: never 'not latched' (a missing setting must not mean no E-STOP)."""
    monkeypatch.setattr(ba.config, "ESTOP_STATE_FILE", "")
    assert ba.estop_active() is True
    p = tmp_path / "motion_agent.token"
    p.write_text(TOKEN + "\n")
    os.chmod(p, 0o600)
    with pytest.raises(SystemExit, match="E-STOP"):
        ba.main(["--token-file", str(p)])


def test_token_file_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(ba.config, "ESTOP_STATE_FILE", str(tmp_path / "estop.json"))   # past the E-STOP check
    p = tmp_path / "motion_agent.token"
    with pytest.raises(SystemExit, match="no token file"):
        ba.load_token(str(p))
    p.write_text("short\n")
    os.chmod(p, 0o600)
    with pytest.raises(SystemExit, match="shorter"):
        ba.load_token(str(p))
    p.write_text(TOKEN + "\n")
    os.chmod(p, 0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        ba.load_token(str(p))
    os.chmod(p, 0o600)
    assert ba.load_token(str(p)) == TOKEN
    with pytest.raises(SystemExit):
        ba.main(["--token-file", str(tmp_path / "missing")])   # refuses to start without one


def test_token_lives_in_the_repos_secrets_folder():
    """Default token path: secrets/motion_agent.token in this repo (git-ignored), same on the PC and the robot."""
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k != "MOTION_STUDIO_AGENT_TOKEN_FILE"}
    out = subprocess.run([sys.executable, "-c", "from core import config; print(config.AGENT_TOKEN_FILE)"],
                         cwd=ba.config.ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert out == os.path.join(ba.config.ROOT, "secrets", "motion_agent.token")
    with open(os.path.join(ba.config.ROOT, "secrets", ".gitignore")) as f:
        rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    assert rules[0] == "*" and set(rules[1:]) == {"!.gitignore", "!README.md"}
