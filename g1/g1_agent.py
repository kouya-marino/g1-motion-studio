"""G1 agent: lets Motion Studio on a PC use the G1 over Wi-Fi (README "Remote mode").

    python g1/g1_agent.py [--port 8090] [--token-file FILE] [--iface eth0]     # on the G1, in tmux

It runs player.py on the G1 exactly as the editor does when it runs on the G1 (robot_runner.LocalRunner): the
player stays the only program that commands the arms, with all its checks (validation, joint limits, speed,
collision, start offset, arm-server check, flock, sha256 of the confirmed file). The agent only adds gates:

- every request needs `Authorization: Bearer <token>` (config.AGENT_TOKEN_FILE; wrong or missing -> 401);
- one client at a time: the WebSocket /stream; a second one is refused while the first is connected. The
  actions (dry run, play, read pose, live view) need the stream's session (X-Session header); STOP and
  status do not;
- Play only after a successful dry run of the very same upload and options (its signature and sha256), and
  refused while the player is busy, while the web E-STOP is latched or while g1-armserver is active;
- the client sends a heartbeat on the stream (config.AGENT_HEARTBEAT_S); none for
  config.AGENT_HEARTBEAT_TIMEOUT_S during a run -> STOP, the editor's STOP button: SIGINT, the player
  releases the arms smoothly. The same when the web E-STOP latches during a run.

HTTP: GET /status, GET /log, POST /dry-run, /play, /stop, /read-pose, /live. WS /stream: the agent sends
hello (session + status), log lines, STATE (newest only), run results and its status; the client sends
{"type": "hb"}. Everything is also logged to stdout.
"""
if __package__ in (None, ""):   # run as a file (python g1/g1_agent.py): make the repo root importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import asyncio
import collections
import hashlib
import hmac
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Callable, Dict, List, Optional

from core import config
from core.errors import StepError
from g1.robot_runner import PLAYER, LocalRunner
from g1.run_log import ENV_DIR

VERSION = "1.0"
AGENT_RUN_PREFIX = ".robot_run_agent_"     # matches .gitignore's sequences/.robot_run_*.json
DRY_RUN_TIMEOUT_S = 300.0
READ_POSE_TIMEOUT_S = 30.0
ARM_SERVER_CHECK_S = 2.0                   # s between systemctl checks for the status
STATUS_EVERY_S = 2.0                       # s, status pushed to the client at least this often


def log(*args) -> None:
    print(time.strftime("%H:%M:%S"), "[agent]", *args, flush=True)


def event_log(name: str, **fields) -> None:
    """With MOTION_STUDIO_RUN_LOG_DIR set (the player's run logs, g1/run_log.py): one JSON line per stop event in
    DIR/agent_events.jsonl, wall time `wall`, for the stop timing. Never raises; nothing without the variable."""
    folder = os.environ.get(ENV_DIR, "").strip()
    if not folder:
        return
    try:
        folder = os.path.expanduser(folder)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "agent_events.jsonl"), "a") as f:
            f.write(json.dumps(dict(wall=time.time(), event=name, **fields)) + "\n")
    except Exception as e:
        log(f"event log not written ({e})")


def load_token(path: str) -> str:
    """The shared token. SystemExit with how to make one if it is missing, empty, short or readable by others."""
    how = (f"create it on the G1 (and copy the same file to the PC's secrets/ folder):\n"
           f"  mkdir -p {os.path.dirname(path) or '.'}\n"
           f"  python3 -c 'import secrets; print(secrets.token_hex(32))' > {path}\n  chmod 600 {path}")
    try:
        st = os.stat(path)
        with open(path) as f:
            token = f.read().strip()
    except OSError as e:
        raise SystemExit(f"g1_agent: no token file {path} ({e.strerror or e}); {how}")
    if len(token) < 32:
        raise SystemExit(f"g1_agent: the token in {path} is shorter than 32 characters; {how}")
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"g1_agent: {path} is readable by others: chmod 600 {path}")
    return token


def estop_active(path: str = None) -> bool:
    """The latched web E-STOP, read like the arm server does: missing = not latched; unreadable or corrupt
    = LATCHED (fail safe)."""
    path = path or config.ESTOP_STATE_FILE
    if not path:
        return True                                   # no E-STOP file configured: never treat as clear
    try:
        with open(path) as f:
            return bool(json.load(f).get("active"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError, AttributeError):
        return True


def arm_server_active() -> Optional[bool]:
    """g1-armserver active? None if it cannot be checked (no systemctl)."""
    if shutil.which("systemctl") is None:
        return None
    try:
        return subprocess.run(["systemctl", "is-active", "--quiet", config.ARM_SERVER_UNIT],
                              timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None


class Refused(Exception):
    """An action is refused; status = the HTTP code, the message goes to the client as is."""

    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


class Sink:
    """The connected client's outgoing messages, filled from any thread, sent by the stream's coroutine:
    log lines and results in order (bounded), STATE newest only (an older one waiting is replaced)."""

    def __init__(self, loop):
        self.loop = loop
        self.event = asyncio.Event()
        self._lock = threading.Lock()
        self._msgs = collections.deque(maxlen=2000)
        self._state = None
        self.dropped_states = 0
        self.closed = False

    def _wake(self) -> None:
        try:
            self.loop.call_soon_threadsafe(self.event.set)
        except RuntimeError:                        # the loop is gone (agent exiting)
            pass

    def put(self, msg: dict) -> None:
        with self._lock:
            self._msgs.append(msg)
        self._wake()

    def put_state(self, st: dict) -> None:
        with self._lock:
            if self._state is not None:
                self.dropped_states += 1
            self._state = st
        self._wake()

    def close(self) -> None:
        self.closed = True
        self._wake()

    def take(self) -> List[dict]:
        with self._lock:
            out = list(self._msgs)
            self._msgs.clear()
            if self._state is not None:
                out.append({"type": "state", "state": self._state})
                self._state = None
        return out


class Agent:
    """The agent without the web layer (tests drive it directly too)."""

    def __init__(self, player: str = PLAYER, iface: str = "eth0", run_dir: str = None,
                 estop: Callable[[], bool] = None, arm_server: Callable[[], Optional[bool]] = None,
                 hand_ports: Optional[Dict[str, str]] = None,
                 hb_timeout: float = config.AGENT_HEARTBEAT_TIMEOUT_S,
                 session_timeout: float = config.AGENT_SESSION_TIMEOUT_S):
        self.iface = iface
        self.run_dir = run_dir or config.SEQUENCE_DIR
        self.estop = estop or estop_active
        self.arm_server = arm_server or arm_server_active
        self.hand_ports = hand_ports or {"left": config.LEFT_HAND_PORT, "right": config.RIGHT_HAND_PORT}
        self.hb_timeout, self.session_timeout = hb_timeout, session_timeout
        self.lock = threading.RLock()
        self.runner = LocalRunner(self._line, player=player, on_state=self._state)
        self.v = 0                                  # status version: +1 on every change of the runner's work
        self.session: Optional[str] = None
        self.sink: Optional[Sink] = None
        self.last_hb = 0.0
        self.last_hb_wall = 0.0                     # the same moment, wall clock (event log)
        self.job = 0                                # id of the last play / live view started
        self.job_mode: Optional[str] = None
        self._stopped_job: Optional[int] = None     # a play already sent its one SIGINT
        self.runs: Dict[str, dict] = {}             # run id -> the dry run's record (path, sha, args, signature)
        self.lines = collections.deque(maxlen=300)
        self.lowstate_at: Optional[float] = None
        self._arm_server = None
        self._arm_checked = float("-inf")
        self._status_sent = (None, float("-inf"))
        self._stop = threading.Event()
        self._clean_old_runs()
        self._watchdog = threading.Thread(target=self._watch, name="agent-watchdog", daemon=True)
        self._watchdog.start()

    # ── player output ──
    def _line(self, line: str) -> None:
        print(time.strftime("%H:%M:%S"), "[player]", line, flush=True)
        self.lines.append(line)
        sink = self.sink
        if sink is not None:
            sink.put({"type": "log", "line": line})

    def _state(self, st: dict) -> None:
        self.lowstate_at = time.monotonic()
        sink = self.sink
        if sink is not None:
            sink.put_state(st)

    def _changed(self) -> None:
        with self.lock:
            self.v += 1
        self.push_status()

    # ── status ──
    def status(self) -> dict:
        r = self.runner
        age = None if self.lowstate_at is None else round(time.monotonic() - self.lowstate_at, 1)
        return {"version": VERSION, "v": self.v, "host": socket.gethostname(), "iface": self.iface,
                "busy": r.busy, "mode": r.mode if r.busy else None,
                "client": self.session is not None, "estop": self.estop(),
                "arm_server": self._arm_server_cached(),
                "hands": {s: os.path.exists(p) for s, p in self.hand_ports.items()},
                "lowstate_age": age}

    def _arm_server_cached(self, fresh: bool = False) -> Optional[bool]:
        now = time.monotonic()
        if fresh or now - self._arm_checked > ARM_SERVER_CHECK_S:
            self._arm_server, self._arm_checked = self.arm_server(), now
        return self._arm_server

    def push_status(self, force: bool = False) -> None:
        sink = self.sink
        if sink is None:
            return
        st = self.status()
        key = json.dumps({k: v for k, v in st.items() if k != "lowstate_age"}, sort_keys=True)
        now = time.monotonic()
        if force or key != self._status_sent[0] or now - self._status_sent[1] > STATUS_EVERY_S:
            self._status_sent = (key, now)
            sink.put({"type": "status", "status": st})

    # ── the one client ──
    def attach(self, sink: Sink) -> Optional[str]:
        with self.lock:
            if self.session is not None:
                return None
            self.session, self.sink, self.last_hb = uuid.uuid4().hex, sink, time.monotonic()
            log(f"client connected (session {self.session[:8]})")
            return self.session

    def detach(self, session: str, why: str = "disconnected") -> None:
        with self.lock:
            if session is None or self.session != session:
                return
            sink, self.session, self.sink = self.sink, None, None
            log(f"client {why} (session {session[:8]})")
        if sink is not None:
            sink.close()
        if self.runner.busy and self.runner.mode == "monitor":
            self.runner.stop_monitor()              # nobody watches the live view any more

    def heartbeat(self, session: str) -> None:
        if session == self.session:
            self.last_hb, self.last_hb_wall = time.monotonic(), time.time()

    def check_session(self, session: Optional[str]) -> None:
        if self.session is None:
            raise Refused(409, "open the stream first (WS /stream)")
        if not session or not hmac.compare_digest(session.encode(), self.session.encode()):
            raise Refused(409, "another client is connected to the agent")

    # ── watchdog: heartbeat, E-STOP, dropped clients ──
    def _watch(self) -> None:
        while not self._stop.wait(0.05):
            try:
                self.watch_once()
            except Exception as e:                  # never let the watchdog die
                log(f"watchdog error: {e!r}")

    def watch_once(self) -> None:
        r = self.runner
        hb_age = time.monotonic() - self.last_hb
        if r.busy and r.mode == "play":
            if self.session is None or hb_age > self.hb_timeout:
                self._stop_play(f"no heartbeat from the editor for {hb_age:.1f} s (Wi-Fi?): STOP, "
                                "arms released smoothly",
                                ("heartbeat_lost", {"last_heartbeat_wall": self.last_hb_wall,
                                                    "hb_age_s": round(hb_age, 4), "session": self.session is not None}))
            elif self.estop():
                self._stop_play("web E-STOP latched: STOP, arms released smoothly", ("estop", {}))
        if self.session is not None and hb_age > self.session_timeout:
            self.detach(self.session, f"silent for {hb_age:.1f} s: dropped")
        self.push_status()

    def _stop_play(self, why: str, event=None) -> bool:
        """The editor's STOP for a play: SIGINT, ONCE per run (a second one could cut the release short)."""
        with self.lock:
            if not (self.runner.busy and self.runner.mode == "play"):
                return False
            if self._stopped_job == self.job:
                return True                         # already releasing
            self._stopped_job = self.job
            if event is not None:
                event_log(event[0], job=self.job, **event[1])
            log(why)
            self._line(why)
            stopped = self.runner.stop()
            event_log("sigint_sent", job=self.job, ok=bool(stopped))
            return stopped

    # ── actions ──
    def stop(self) -> bool:
        r = self.runner
        if r.busy and r.mode == "play":
            return self._stop_play("STOP from the editor: arms released smoothly", ("stop_request", {}))
        with self.lock:
            stopped = r.stop()                      # a dry run or a pose read (sends nothing)
        if stopped:
            log("STOP from the editor")
        return stopped

    def _clean_old_runs(self, keep: Optional[str] = None) -> None:
        try:
            names = os.listdir(self.run_dir)
        except OSError:
            return
        for f in names:
            p = os.path.join(self.run_dir, f)
            if f.startswith(AGENT_RUN_PREFIX) and p != keep:
                try:
                    os.remove(p)
                except OSError:
                    pass
        self.runs = {k: v for k, v in self.runs.items() if v["path"] == keep}

    @staticmethod
    def player_args(path: str, sha: str, iface: str, opts: dict) -> List[str]:
        """The player's command line, built here from checked options (never taken from the client)."""
        args = [path, "--expect-sha256", sha, "--iface", iface, "--speed", f"{opts['speed']:.2f}"]
        if not opts["hands"]:
            args.append("--no-hands")
        if opts["hold_at_end"] > 0:
            args += ["--hold-at-end", f"{opts['hold_at_end']:.0f}"]
        elif not opts["return"]:
            args.append("--no-return")
        return args

    @staticmethod
    def check_options(o) -> dict:
        if not isinstance(o, dict):
            raise Refused(400, "options must be an object")
        try:
            opts = {"speed": float(o.get("speed", config.SPEED_MIN)), "hands": bool(o.get("hands", False)),
                    "return": bool(o.get("return", True)), "hold_at_end": float(o.get("hold_at_end", 0.0))}
        except (TypeError, ValueError):
            raise Refused(400, "bad options")
        if not config.SPEED_MIN <= opts["speed"] <= config.SPEED_MAX:
            raise Refused(400, f"speed must be between {config.SPEED_MIN} and {config.SPEED_MAX}")
        if not 0.0 <= opts["hold_at_end"] <= config.HOLD_AT_END_MAX_S:
            raise Refused(400, f"hold_at_end must be between 0 and {config.HOLD_AT_END_MAX_S:.0f} s")
        unknown = set(o) - {"speed", "hands", "return", "hold_at_end"}
        if unknown:
            raise Refused(400, f"unknown options: {', '.join(sorted(unknown))}")
        return opts

    def dry_run(self, content: str, sha: str, options) -> dict:
        if not isinstance(content, str) or not isinstance(sha, str):
            raise Refused(400, "content and sha256 are required")
        data = content.encode("utf-8")
        if len(data) > config.AGENT_MAX_UPLOAD:
            raise Refused(413, "sequence too large")
        if hashlib.sha256(data).hexdigest() != sha.strip().lower():
            raise Refused(400, "the upload does not match its sha256")
        opts = self.check_options(options)
        done = threading.Event()
        result = {}
        with self.lock:
            if self.runner.busy and self.runner.mode != "monitor":
                raise Refused(409, "the player is already running")
            self._clean_old_runs()                  # the last run file is not in use: nothing runs
            fd, path = tempfile.mkstemp(prefix=AGENT_RUN_PREFIX, suffix=".json", dir=self.run_dir)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            run_id = os.path.basename(path)
            args = self.player_args(path, sha, self.iface, opts)
            sig = hashlib.sha256(json.dumps({"run_id": run_id, "sha256": sha, "options": opts},
                                            sort_keys=True).encode()).hexdigest()
            log(f"dry run {run_id} (sha256 {sha[:12]}..., {opts})")
            try:
                self.runner.dry_run(sig, args, lambda code, out: (result.update(code=code, out=out),
                                                                   done.set(), self._changed()))
            except StepError as e:
                os.remove(path)
                raise Refused(409, str(e))
        self._changed()
        if not done.wait(DRY_RUN_TIMEOUT_S):
            self.runner.stop()
            raise Refused(504, "the dry run did not finish")
        out = result["out"]
        ok = self.runner.dry_ok_for == sig
        if ok:
            self.runs[run_id] = {"path": path, "sha256": sha, "args": args, "signature": sig}
        else:
            try:
                os.remove(path)
            except OSError:
                pass
        problems = [] if ok else [l for l in out if "refus" in l or l.startswith("  ")] or out[-1:]
        log(f"dry run {run_id}: {'OK' if ok else 'refused'} (code {result['code']})")
        return {"ok": ok, "code": result["code"], "output": out, "problems": problems,
                "run_id": run_id if ok else None, "sha256": sha, "signature": sig if ok else None}

    def play(self, run_id: str, sha: str, signature: str) -> dict:
        with self.lock:
            if time.monotonic() - self.last_hb > self.hb_timeout:
                raise Refused(409, "no heartbeat from the editor: not starting")
            if self.runner.busy and self.runner.mode != "monitor":
                raise Refused(409, "the player is already running")
            if self.estop():
                raise Refused(423, "E-STOP active — clear it first")
            arm = self._arm_server_cached(fresh=True)
            if arm is None:
                raise Refused(409, f"cannot check {config.ARM_SERVER_UNIT} (systemctl): not starting")
            if arm:
                raise Refused(409, f"{config.ARM_SERVER_UNIT} is running (it also writes rt/arm_sdk): "
                                   "stop it from Menu -> Modules first")
            rec = self.runs.get(run_id) if isinstance(run_id, str) else None
            if (rec is None or not isinstance(signature, str) or not isinstance(sha, str)
                    or not hmac.compare_digest(signature.encode(), rec["signature"].encode())
                    or sha != rec["sha256"]):
                raise Refused(409, "run the dry run first (no successful dry run of this upload and options)")
            try:
                with open(rec["path"], "rb") as f:
                    on_disk = hashlib.sha256(f.read()).hexdigest()
            except OSError as e:
                raise Refused(409, f"the run file is gone ({e.strerror}): dry run again")
            if on_disk != sha:
                raise Refused(409, "the run file changed since the dry run: dry run again")
            del self.runs[run_id]                   # every real run needs a fresh dry run
            job = self.job + 1
            try:
                self.runner.play(rec["signature"], rec["args"],
                                 lambda code, out: self._finished(job, "play", code, out))
            except StepError as e:
                raise Refused(409, str(e))
            self.job, self.job_mode = job, "play"
            log(f"PLAY {run_id} (job {job})")
            event_log("play", job=job, run_id=run_id)
        self._changed()
        return {"job": job}

    def _finished(self, job: int, mode: str, code, out) -> None:
        log(f"{mode} (job {job}) ended with code {code}")
        if mode == "play":
            event_log("play_ended", job=job, code=code)
        sink = self.sink
        if sink is not None:
            sink.put({"type": "result", "job": job, "mode": mode, "code": code, "out": out[-50:]})
        self._changed()

    def read_pose(self) -> dict:
        done = threading.Event()
        result = {}
        with self.lock:
            if self.runner.busy and self.runner.mode != "monitor":
                raise Refused(409, "the player is already running")
            try:
                self.runner.read_pose(self.iface, lambda pose, out: (result.update(pose=pose, out=out),
                                                                     done.set(), self._changed()))
            except StepError as e:
                raise Refused(409, str(e))
        self._changed()
        if not done.wait(READ_POSE_TIMEOUT_S):
            self.runner.stop()
            raise Refused(504, "reading the pose did not finish")
        if result["pose"] is not None:
            self.lowstate_at = time.monotonic()
        return {"pose": result["pose"], "output": result["out"]}

    def live(self, on: bool) -> dict:
        with self.lock:
            if not on:
                self.runner.stop_monitor()
                return {}
            if self.runner.busy and self.runner.mode == "monitor":
                return {"job": self.job}
            if self.runner.busy:
                raise Refused(409, "the player is already running")
            job = self.job + 1
            try:
                self.runner.monitor(self.iface, lambda code, out: self._finished(job, "monitor", code, out))
            except (StepError, OSError) as e:
                raise Refused(409, str(e))
            self.job, self.job_mode = job, "monitor"
            log(f"live view on (job {job})")
        self._changed()
        return {"job": job}

    def close(self) -> None:
        self._stop.set()
        if self.runner.busy and self.runner.mode == "play":
            self._stop_play("agent exiting: STOP, arms released smoothly")
        self.runner.stop_monitor()


# ── web layer ────────────────────────────────────────────────────────────────────────────────────

def create_app(agent: Agent, token: str):
    from fastapi import Body, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.responses import JSONResponse

    app = FastAPI(title="G1 agent (Motion Studio)", version=VERSION, docs_url=None, redoc_url=None,
                  openapi_url=None)

    def authorized(value: Optional[str]) -> bool:
        if not value or not value.startswith("Bearer "):
            return False
        return hmac.compare_digest(value[7:].strip().encode(), token.encode())

    @app.middleware("http")
    async def auth(request, call_next):
        if not authorized(request.headers.get("authorization")):
            log(f"{request.method} {request.url.path} from {request.client.host if request.client else '?'}: "
                "refused (token)")
            return JSONResponse(status_code=401, content={"detail": "missing or wrong token"},
                                headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    def answer(fn, *a):
        try:
            d = fn(*a)
        except Refused as e:
            log(f"refused ({e.status}): {e}")
            raise HTTPException(status_code=e.status, detail={"detail": str(e), "status": agent.status()})
        d["status"] = agent.status()
        return d

    @app.exception_handler(HTTPException)
    async def http_error(_request, exc):
        content = exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail}
        return JSONResponse(status_code=exc.status_code, content=content)

    @app.get("/status")
    def get_status():
        return {"status": agent.status()}

    @app.get("/log")
    def get_log():
        return {"lines": list(agent.lines)}

    @app.post("/stop")
    def post_stop():
        return answer(lambda: {"stopped": agent.stop()})

    @app.post("/dry-run")
    def post_dry_run(body: dict = Body(...), x_session: Optional[str] = Header(None)):
        def go():
            agent.check_session(x_session)
            return agent.dry_run(body.get("content"), body.get("sha256"), body.get("options", {}))
        return answer(go)

    @app.post("/play")
    def post_play(body: dict = Body(...), x_session: Optional[str] = Header(None)):
        def go():
            agent.check_session(x_session)
            return agent.play(body.get("run_id"), body.get("sha256"), body.get("signature"))
        return answer(go)

    @app.post("/read-pose")
    def post_read_pose(x_session: Optional[str] = Header(None)):
        def go():
            agent.check_session(x_session)
            return agent.read_pose()
        return answer(go)

    @app.post("/live")
    def post_live(body: dict = Body(...), x_session: Optional[str] = Header(None)):
        def go():
            agent.check_session(x_session)
            return agent.live(bool(body.get("on")))
        return answer(go)

    @app.websocket("/stream")
    async def stream(ws: WebSocket):
        if not authorized(ws.headers.get("authorization")):
            log("stream: refused (token)")
            await ws.close(code=1008)
            return
        await ws.accept()
        sink = Sink(asyncio.get_running_loop())
        session = agent.attach(sink)
        if session is None:
            log("stream: refused, another client is connected")
            await ws.send_text(json.dumps({"type": "refused", "reason": "another client is connected"}))
            await ws.close(code=4409)
            return

        async def send():
            while True:
                await sink.event.wait()
                sink.event.clear()
                for m in sink.take():
                    await ws.send_text(json.dumps(m))
                if sink.closed:
                    await ws.close(code=4408)
                    return

        sender = None
        try:
            await ws.send_text(json.dumps({"type": "hello", "session": session, "version": VERSION,
                                           "status": agent.status()}))
            sender = asyncio.ensure_future(send())
            while not sink.closed:
                msg = await ws.receive_text()
                try:
                    if json.loads(msg).get("type") == "hb":
                        agent.heartbeat(session)
                except (ValueError, AttributeError):
                    pass
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if sender is not None:
                sender.cancel()
            agent.detach(session)

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=config.AGENT_HOST)
    ap.add_argument("--port", type=int, default=config.AGENT_PORT)
    ap.add_argument("--token-file", default=config.AGENT_TOKEN_FILE)
    ap.add_argument("--iface", default="eth0", help="DDS interface for the player (192.168.123.164)")
    args = ap.parse_args(argv)
    if not config.ESTOP_STATE_FILE:
        raise SystemExit("g1_agent: no E-STOP file (G1_STACK not set): source "
                         "~/Workspace/prashant/g1_stack/env.sh or set ESTOP_STATE_FILE")
    token = load_token(args.token_file)
    import uvicorn
    agent = Agent(iface=args.iface)
    app = create_app(agent, token)
    log(f"G1 agent {VERSION} on http://{args.host}:{args.port} (player {PLAYER}, iface {args.iface}, "
        f"E-STOP file {config.ESTOP_STATE_FILE})")
    try:
        uvicorn.run(app, host=args.host, port=args.port, ws="websockets", log_level="warning")
    finally:
        agent.close()
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
