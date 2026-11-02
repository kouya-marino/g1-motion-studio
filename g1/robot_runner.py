"""The editor's robot backends: where Dry run, Play, STOP, Read pose and the live view run.

- LocalRunner (default, MOTION_STUDIO_ROBOT=local): player.py as a process next to the editor, i.e. the
  editor runs on G1. Unchanged from before the split into backends.
- RemoteRunner (MOTION_STUDIO_ROBOT=remote): the editor runs on a PC; g1_agent.py on G1 runs player.py
  there (with all its checks) and streams its output back over Wi-Fi. A heartbeat on the stream keeps a run
  alive: without it for config.AGENT_HEARTBEAT_TIMEOUT_S the agent stops the run (smooth release).

Both have the same interface (Runner). Light on purpose (no pinocchio, no viser): g1_agent.py uses
LocalRunner too.
"""
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

from core import config
from core.errors import StepError

# One new file per dry run in config.SEQUENCE_DIR (dot: not loadable by name), never rewritten: Play runs
# exactly the file the dry run checked, and the player verifies its sha256 (--expect-sha256).
RUN_PREFIX = ".robot_run_"
PLAYER = os.path.join(config.ROOT, "g1", "player.py")


class Runner:
    """What the editor needs from a robot backend.

    busy / mode ("monitor", "dry", "play", "pose" or None) / dry_ok_for (the signature of the last
    successful dry run; play() needs exactly it). dry_run, play, read_pose and monitor return at once and
    call their on_done later from another thread; a refusal known at once raises StepError. stop() is the
    editor's STOP (smooth release), True if a run was stopped."""

    kind = "?"
    mode: Optional[str] = None
    dry_ok_for: Optional[str] = None

    @property
    def busy(self) -> bool:
        raise NotImplementedError

    def dry_run(self, sig: str, args: List[str], on_done) -> None:
        raise NotImplementedError

    def play(self, sig: str, args: List[str], on_done) -> None:
        raise NotImplementedError

    def read_pose(self, iface: str, on_done) -> None:
        raise NotImplementedError

    def monitor(self, iface: str, on_done=None) -> None:
        raise NotImplementedError

    def stop_monitor(self) -> None:
        raise NotImplementedError

    def stop(self) -> bool:
        raise NotImplementedError

    def status_text(self) -> str:
        """One markdown line for the Robot tab: which backend, and (remote) the connection and G1's state."""
        return ""

    def close(self) -> None:
        """The editor exits."""


def _call(fn, *a):
    # Never let a callback kill a reader thread: an undrained pipe would block the player's prints
    # inside its control loop (and its release) mid-motion; a dead stream reader would end the heartbeat.
    try:
        fn(*a)
    except Exception as e:
        print(f"robot runner: callback failed: {e!r}", file=sys.stderr)


class LocalRunner(Runner):
    """Runs player.py in its own process (the editor itself never talks to the motors).

    stop() sends SIGINT: the player then releases the arms over RELEASE_RAMP_S, exactly as Ctrl+C.
    A run starts with --yes (the GUI asked for a typed PLAY) and only after a dry run of the very same
    file and options succeeded (`dry_ok_for`)."""

    kind = "local"

    def __init__(self, on_line, player: str = PLAYER, on_state=None):
        self.on_line, self.player, self.on_state = on_line, player, on_state
        self.proc: Optional[subprocess.Popen] = None
        self.mode: Optional[str] = None          # "monitor", "dry", "play", "pose"
        self.dry_ok_for: Optional[str] = None
        # GUI callbacks run on viser's thread pool and the pump threads restart the live view: without
        # this lock two spawns could interleave and orphan a robot run that stop() then cannot reach.
        self._lock = threading.RLock()

    @property
    def busy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _spawn(self, args: List[str], on_done=None, mode: str = "") -> None:
        with self._lock:
            if self.busy and self.mode == "monitor":
                self.mode = mode                  # set first: the monitor's end callback sees the new run
                self._kill(self.proc)             # the live view gives way to real work
            if self.busy:
                raise StepError("the player is already running")
            self.mode = mode
            self.proc = subprocess.Popen([sys.executable, "-u", self.player] + args, cwd=config.ROOT,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         start_new_session=True)    # Ctrl+C in the editor's terminal
                                                                    # does not reach it; stop() does
            proc = self.proc

        def call(fn, *a):
            # Never let a callback kill this thread: an undrained pipe would block the player's
            # prints inside its control loop (and its release) mid-motion.
            try:
                fn(*a)
            except Exception as e:
                print(f"robot runner: callback failed: {e!r}", file=sys.stderr)

        # STATE lines: the pump only keeps the newest (1 slot); a separate thread draws it. Drawing never
        # holds up reading the pipe, and when drawing is slow the older poses are skipped, not queued.
        latest = {"line": None, "end": False}
        cv = threading.Condition()

        def draw():
            while True:
                with cv:
                    while latest["line"] is None and not latest["end"]:
                        cv.wait()
                    line, latest["line"] = latest["line"], None
                if line is None:
                    return
                call(lambda: self.on_state(json.loads(line)))

        def pump():
            out = []
            try:
                for line in proc.stdout:
                    line = line.rstrip()
                    if line.startswith("STATE "):
                        if self.on_state:
                            with cv:
                                latest["line"] = line[6:]
                                cv.notify()
                        continue
                    if line and "UserWarning" not in line and not line.startswith("  self.geom"):
                        out.append(line)
                        call(self.on_line, line)
            finally:
                with cv:
                    latest["end"] = True
                    cv.notify()
            code = proc.wait()
            if on_done:
                call(on_done, code, out)
        if self.on_state:
            threading.Thread(target=draw, daemon=True).start()
        threading.Thread(target=pump, daemon=True).start()

    def dry_run(self, sig: str, args: List[str], on_done) -> None:
        self.dry_ok_for = None

        def done(code, out):
            if code == 0 and any("dry run: nothing sent" in l for l in out):
                self.dry_ok_for = sig
            on_done(code, out)
        self._spawn(args + ["--dry-run"], done, "dry")

    def play(self, sig: str, args: List[str], on_done) -> None:
        if self.dry_ok_for != sig:
            raise StepError("run the dry run first (the sequence or options changed since)")
        self.dry_ok_for = None              # every real run needs a fresh dry run
        self._spawn(args + ["--yes", "--stream-state"], lambda code, out: on_done(code, out), "play")

    def read_pose(self, iface: str, on_done) -> None:
        def done(code, out):
            pose = None
            for l in out:
                if l.startswith("POSE "):
                    pose = json.loads(l[5:])
            on_done(pose, out)
        self._spawn(["--read-pose", "--iface", iface], done, "pose")

    def monitor(self, iface: str, on_done=None) -> None:
        """Read-only live view: the measured pose ~30 Hz (STATE lines) until stop_monitor()."""
        self._spawn(["--monitor", "--iface", iface], on_done, "monitor")

    def stop_monitor(self) -> None:
        with self._lock:
            if self.busy and self.mode == "monitor":
                self._kill(self.proc)

    @staticmethod
    def _signal(proc, sig) -> bool:
        """Signal the process group; False if it is already gone (reaped by its pump thread)."""
        try:
            os.killpg(proc.pid, sig)
            return True
        except ProcessLookupError:
            return False

    @classmethod
    def _kill(cls, proc, timeout: float = 3.0) -> None:
        """End a READ-ONLY process (monitor): SIGINT, then SIGKILL. Never used for a robot run."""
        if not cls._signal(proc, signal.SIGINT):
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            cls._signal(proc, signal.SIGKILL)
            proc.wait()

    def stop(self) -> bool:
        with self._lock:
            if self.busy and self.mode != "monitor":
                return self._signal(self.proc, signal.SIGINT)
            return False

    def status_text(self) -> str:
        return "**Robot:** local (player.py on this computer)"


# ── remote: g1_agent.py on G1 ──────────────────────────────────────────────────────────────

def read_token(path: str) -> str:
    """The shared agent token (first line of the file). StepError if missing or empty."""
    if not path:
        raise StepError("no agent token file: set MOTION_STUDIO_AGENT_TOKEN_FILE (on G1: source "
                        "g1_stack/env.sh); see README 'Remote mode'")
    try:
        with open(os.path.expanduser(path)) as f:
            token = f.read().strip()
    except OSError as e:
        raise StepError(f"no agent token: cannot read {path} ({e.strerror or e}); see README 'Remote mode'")
    if not token:
        raise StepError(f"no agent token: {path} is empty; see README 'Remote mode'")
    return token


def player_options(args: List[str]) -> Dict:
    """The run options of the editor's player arguments (what the agent accepts; it builds the player's
    command line itself). The file and its sha256 come first: [path, "--expect-sha256", sha, ...]."""
    opts = {"speed": 1.0, "hands": True, "return": True, "hold_at_end": 0.0}
    i = 3
    while i < len(args):
        a = args[i]
        if a == "--speed":
            opts["speed"] = float(args[i + 1])
            i += 1
        elif a == "--hold-at-end":
            opts["hold_at_end"] = float(args[i + 1])
            i += 1
        elif a == "--iface":
            i += 1                                       # G1's interface is the agent's setting
        elif a == "--no-hands":
            opts["hands"] = False
        elif a == "--no-return":
            opts["return"] = False
        else:
            raise StepError(f"remote robot: option {a} is not supported")
        i += 1
    return opts


MODE_WORDS = {"play": "playing", "dry": "dry run", "pose": "reading the pose", "monitor": "live view"}


class RemoteRunner(Runner):
    """Client of g1_agent.py: HTTP for the actions, one WebSocket stream for the player's output (log
    lines, newest STATE only, run results, the agent's status) and the editor's heartbeat.

    The stream is (re)connected in the background. The agent accepts one stream at a time and binds the
    actions to it (X-Session header). Dry run uploads the run file the editor wrote (its sha256 checked on
    both sides); Play names that upload, its sha256 and the agent's signature of the dry run. If the stream
    drops during a run, the agent misses the heartbeat and stops the run (smooth release) on its own."""

    kind = "remote"

    def __init__(self, on_line, url: str = config.AGENT_URL, token_file: str = config.AGENT_TOKEN_FILE,
                 on_state=None, on_status=None, token: Optional[str] = None,
                 heartbeat: float = config.AGENT_HEARTBEAT_S, connect: bool = True):
        self.on_line, self.on_state, self.on_status = on_line, on_state, on_status
        self.url = url.rstrip("/")
        self.heartbeat = heartbeat
        self.dry_ok_for: Optional[str] = None
        self._run: Optional[tuple] = None          # (run id, sha256, agent signature) of the OK dry run
        self._lock = threading.RLock()
        self._inflight: Optional[str] = None       # "dry" / "pose" while its HTTP request is open
        self._agent: Dict = {}                     # the agent's last status
        self._v = -1                               # its version (newer only)
        self._jobs: Dict[int, Callable] = {}       # job id -> callback(result) for play / live view
        self._early: Dict[int, dict] = {}          # results that came before their job was registered
        self.session: Optional[str] = None
        self.connected = False
        self.error: Optional[str] = None           # why there is no connection
        self._ws = None
        self._closed = threading.Event()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # G1 is on the LAN
        try:
            self.token = token or read_token(token_file)
        except StepError as e:
            self.token, self.error = None, str(e)
        self._latest = {"state": None}
        self._state_cv = threading.Condition()
        if connect and self.token:
            threading.Thread(target=self._draw, name="agent-draw", daemon=True).start()
            threading.Thread(target=self._stream, name="agent-stream", daemon=True).start()

    # ── state ──
    @property
    def busy(self) -> bool:
        return self._inflight is not None or (self.connected and bool(self._agent.get("busy")))

    @property
    def mode(self) -> Optional[str]:
        if self._inflight is not None:
            return self._inflight
        return self._agent.get("mode") if self.connected and self._agent.get("busy") else None

    def _apply_status(self, st: Optional[dict], force: bool = False) -> None:
        if not st:
            return
        with self._lock:
            if not force and st.get("v", 0) < self._v:
                return                              # older than what we know (crossed an HTTP answer)
            self._v, self._agent = st.get("v", 0), st
        self._status_changed()

    def _status_changed(self) -> None:
        if self.on_status:
            _call(self.on_status, self.status_text())

    def status_text(self) -> str:
        head = f"**Robot:** remote, agent {self.url}"
        if not self.token:
            return f"{head}: **no token** ({self.error})"
        if not self.connected:
            return f"{head}: **not connected**" + (f" ({self.error})" if self.error else " (connecting ...)")
        a = self._agent
        mode = MODE_WORDS.get(a.get("mode"), a.get("mode")) if a.get("busy") else "idle"
        arm = {True: "**running**", False: "stopped"}.get(a.get("arm_server"), "unknown")
        hands = a.get("hands") or {}
        age = a.get("lowstate_age")
        parts = [f"connected (agent {a.get('version', '?')})", f"G1: **{mode}**",
                 "E-STOP **LATCHED**" if a.get("estop") else "E-STOP clear",
                 f"g1-armserver {arm}",
                 "hands " + " ".join(f"{s[0].upper()} {'ok' if hands.get(s) else 'missing'}" for s in config.SIDES),
                 "rt/lowstate " + (f"{age:.0f} s ago" if age is not None else "not seen yet")]
        return f"{head}: " + "; ".join(parts)

    # ── HTTP ──
    def _http(self, method: str, path: str, body: Optional[dict] = None, timeout: float = 10.0) -> dict:
        if not self.token:
            raise StepError(self.error or "no agent token")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Authorization", "Bearer " + self.token)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.session:
            req.add_header("X-Session", self.session)
        try:
            with self._opener.open(req, timeout=timeout) as r:
                d = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                d = json.loads(e.read() or b"{}")
            except ValueError:
                d = {}
            self._apply_status(d.get("status"))
            msg = d.get("detail") or d.get("error") or e.reason
            raise StepError(f"G1 agent: {msg}" if e.code != 401 else
                            "G1 agent refused the token (401): the PC and G1 need the same token file")
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise StepError(f"G1 agent not reachable at {self.url} ({getattr(e, 'reason', e)})")
        self._apply_status(d.get("status"))
        return d

    def _check_ready(self) -> None:
        if not self.token:
            raise StepError(self.error or "no agent token")
        if not self.connected or not self.session:
            raise StepError(f"not connected to the G1 agent ({self.error or 'connecting ...'})")

    # ── stream ──
    def _stream(self) -> None:
        from websockets.sync.client import connect      # only the remote backend needs it
        ws_url = ("wss" if self.url.startswith("https") else "ws") + self.url[self.url.index(":"):] + "/stream"
        while not self._closed.is_set():
            try:
                ws = connect(ws_url, additional_headers={"Authorization": "Bearer " + self.token},
                             open_timeout=3, close_timeout=1, max_size=None, compression=None)
            except Exception as e:
                why = "token refused" if "403" in str(e) or "401" in str(e) else str(e) or type(e).__name__
                self._lost(f"agent not reachable: {why}")
                self._closed.wait(1.0)
                continue
            try:
                hello = json.loads(ws.recv(timeout=3))
                if hello.get("type") != "hello":
                    raise ConnectionError(hello.get("reason") or "refused")
                with self._lock:
                    self._ws, self.session, self.connected, self.error = ws, hello["session"], True, None
                self._apply_status(hello.get("status"), force=True)   # a restarted agent counts from 0
                threading.Thread(target=self._beat, args=(ws,), name="agent-heartbeat", daemon=True).start()
                for msg in ws:
                    self._on_msg(json.loads(msg))
                self._lost("the agent closed the stream")
            except Exception as e:
                self._lost(f"stream: {e}")
            finally:
                try:
                    ws.close()
                except Exception:
                    pass
            self._closed.wait(1.0)

    def _beat(self, ws) -> None:
        msg = json.dumps({"type": "hb"})
        while not self._closed.is_set() and self._ws is ws:
            try:
                ws.send(msg)
            except Exception:
                return
            time.sleep(self.heartbeat)

    def _lost(self, why: str) -> None:
        """No stream: what the agent runs for us is (or will be, by its heartbeat watchdog) stopped."""
        with self._lock:
            was = self.connected
            self._ws, self.session, self.connected, self.error = None, None, False, why
            jobs, self._jobs = self._jobs, {}
            self.dry_ok_for, self._run = None, None
        for fn in jobs.values():
            _call(fn, {"code": -1, "out": [f"connection to G1 lost ({why}): the agent stops the run "
                                           f"(arms released smoothly)"], "lost": True})
        if was or jobs:
            _call(self.on_line, f"connection to the G1 agent lost: {why}")
        self._status_changed()

    def _on_msg(self, m: dict) -> None:
        t = m.get("type")
        if t == "state":
            if self.on_state:
                with self._state_cv:
                    self._latest["state"] = m.get("state")
                    self._state_cv.notify()
        elif t == "log":
            _call(self.on_line, m.get("line", ""))
        elif t == "status":
            self._apply_status(m.get("status"))
        elif t == "result":
            with self._lock:
                fn = self._jobs.pop(m.get("job"), None)
                if fn is None:
                    self._early[m.get("job")] = m
            if fn is not None:
                _call(fn, m)

    def _draw(self) -> None:
        """Draws the newest STATE only (the stream reader never waits for the 3D view)."""
        while not self._closed.is_set():
            with self._state_cv:
                while self._latest["state"] is None and not self._closed.is_set():
                    self._state_cv.wait(0.5)
                st, self._latest["state"] = self._latest["state"], None
            if st is not None and self.on_state:
                _call(self.on_state, st)

    def _register(self, job: int, fn) -> None:
        with self._lock:
            early = self._early.pop(job, None)
            if early is None:
                self._jobs[job] = fn
        if early is not None:
            _call(fn, early)

    def _drop_stream(self) -> None:
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    # ── actions ──
    def _start_inflight(self, mode: str) -> None:
        with self._lock:
            self._check_ready()
            if self.busy and self.mode != "monitor":
                raise StepError("the player is already running")
            self._inflight = mode

    def dry_run(self, sig: str, args: List[str], on_done) -> None:
        if len(args) < 3 or args[1] != "--expect-sha256":
            raise StepError("remote robot: the dry run needs the run file and its sha256")
        opts = player_options(args)
        try:
            with open(args[0], "rb") as f:
                data = f.read()
        except OSError as e:
            raise StepError(f"cannot read the run file ({e.strerror or e})")
        sha = args[2]
        if hashlib.sha256(data).hexdigest() != sha:
            raise StepError("the run file changed after it was written: dry run again")
        self._start_inflight("dry")
        self.dry_ok_for, self._run = None, None

        def work():
            code, out = 2, []
            try:
                d = self._http("POST", "/dry-run", {"content": data.decode("utf-8"), "sha256": sha,
                                                    "options": opts}, timeout=300)
                code, out = int(d.get("code", 2)), list(d.get("output") or [])
                if (d.get("ok") and code == 0 and any("dry run: nothing sent" in l for l in out)
                        and d.get("sha256") == sha):
                    with self._lock:
                        self._run = (d["run_id"], sha, d["signature"])
                        self.dry_ok_for = sig
            except (StepError, KeyError, UnicodeDecodeError) as e:
                out = [str(e)]
                _call(self.on_line, str(e))
            finally:
                self._inflight = None
            _call(on_done, code, out)
        threading.Thread(target=work, name="agent-dry-run", daemon=True).start()

    def play(self, sig: str, args: List[str], on_done) -> None:
        with self._lock:
            if self.dry_ok_for != sig or self._run is None:
                raise StepError("run the dry run first (the sequence or options changed since)")
            self._check_ready()
            if self.busy and self.mode != "monitor":
                raise StepError("the player is already running")
            run_id, sha, asig = self._run
            self.dry_ok_for, self._run = None, None       # every real run needs a fresh dry run
        d = self._http("POST", "/play", {"run_id": run_id, "sha256": sha, "signature": asig})
        self._register(d["job"], lambda m: on_done(m.get("code"), m.get("out") or []))

    def read_pose(self, iface: str, on_done) -> None:
        self._start_inflight("pose")

        def work():
            pose, out = None, []
            try:
                d = self._http("POST", "/read-pose", {}, timeout=60)
                pose, out = d.get("pose"), list(d.get("output") or [])
            except StepError as e:
                out = [str(e)]
            finally:
                self._inflight = None
            _call(on_done, pose, out)
        threading.Thread(target=work, name="agent-read-pose", daemon=True).start()

    def monitor(self, iface: str, on_done=None) -> None:
        self._check_ready()
        if self.busy and self.mode != "monitor":
            raise StepError("the player is already running")
        d = self._http("POST", "/live", {"on": True})
        if on_done is not None:
            self._register(d["job"], lambda m: on_done(m.get("code"), m.get("out") or []))

    def stop_monitor(self) -> None:
        try:
            self._http("POST", "/live", {"on": False}, timeout=3)
        except StepError as e:
            _call(self.on_line, str(e))

    def stop(self) -> bool:
        """STOP: the agent sends the player SIGINT (smooth release). Not reachable: the stream is closed,
        so the agent's heartbeat watchdog stops the run within AGENT_HEARTBEAT_TIMEOUT_S."""
        was = self.busy and self.mode != "monitor"
        try:
            return bool(self._http("POST", "/stop", {}, timeout=2).get("stopped"))
        except StepError as e:
            _call(self.on_line, f"STOP: {e}; dropping the stream, the agent stops the run when the "
                                f"heartbeat is missing for {config.AGENT_HEARTBEAT_TIMEOUT_S:.0f} s")
            self._drop_stream()
            return was

    def close(self) -> None:
        self._closed.set()
        self._drop_stream()
        with self._state_cv:
            self._state_cv.notify_all()


def make_runner(on_line, on_state=None, on_status=None, backend: Optional[str] = None) -> Runner:
    """The backend chosen by MOTION_STUDIO_ROBOT (config.ROBOT_BACKEND): remote (default on develop-g1-pc) or local."""
    backend = (backend or config.ROBOT_BACKEND or "local").lower()
    if backend == "local":
        return LocalRunner(on_line, on_state=on_state)
    if backend == "remote":
        return RemoteRunner(on_line, on_state=on_state, on_status=on_status)
    raise ValueError(f"MOTION_STUDIO_ROBOT={backend!r}: use local or remote")
