"""Replay a saved sequence on the G1 through rt/arm_sdk (arms only; the legs stay under the robot's
own balance controller).

    python g1/player.py sequences/example_pick.json --iface eth0 --dry-run
    python g1/player.py sequences/example_pick.json --iface eth0 --speed 0.25

Run it inside tmux, with the Unitree remote in hand and 1 m clear around the arms. Stop the arm server
(g1-armserver) first: there must be only one writer on rt/arm_sdk.

Order: validate (speed + self-collision) -> arm lock (config.ARM_SDK_LOCK; not in --dry-run) -> read the
measured pose -> summary (--dry-run stops) -> Enter -> weight 0->1 over WEIGHT_RAMP_S holding the measured
pose -> min-jerk to the first sample -> play -> hold 1 s -> back to the measured pose (unless --no-return), or with --hold-at-end S keep holding
the end pose up to S s (Ctrl+C / the editor's STOP ends the hold) -> ALWAYS weight ->0 over
RELEASE_RAMP_S holding the last command (finally, Ctrl+C, SIGTERM, abort).

Timing: a control tick later than LOOP_LATE_SHIFT_S never catches up with a burst; the trajectory pauses
(its schedule shifts) and goes on from the last command; later than LOOP_LATE_ABORT_S aborts (release).
During a run stdout is written by a background thread (OutputWriter), so a slow reader cannot stall the loop.

--log-dir DIR (or MOTION_STUDIO_RUN_LOG_DIR): every control tick (command, measured pose, weight) and the stop
events go to DIR/run_*.npz, written after the release (g1/run_log.py). Off by default; it never changes a run.
"""
if __package__ in (None, ""):   # run as a file (python g1/player.py): make the repo root importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import collections
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np

from core import collision
from core import config
from core import g1_core as gc
from core import scene
from core import sequence as sq
from g1.run_log import RunLog


class Abort(RuntimeError):
    """Stop playback now; the arms are released smoothly by the caller's finally block."""


# ── robot I/O ────────────────────────────────────────────────────────────────────────────────────

class RobotIO:
    """DDS: rt/lowstate in, LowCmd out (rt/arm_sdk with the weight slot; rt/lowcmd in --sim)."""

    def __init__(self, iface: str, sim: bool = False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        self.sim = sim
        ChannelFactoryInitialize(1 if sim else 0, "lo" if sim else iface)
        self._state = None
        self._stamp = None
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        self._pub = None
        self._waist_hold = None

    def _on_state(self, msg):
        self._state = msg
        self._stamp = time.perf_counter()

    def waist(self) -> np.ndarray:
        """Measured waist yaw, roll, pitch."""
        return np.array([self._state.motor_state[i].q for i in config.WAIST_MOTOR_INDEX])

    def latest(self):
        """(receive time, {side: (7,)}) or None before the first message."""
        if self._state is None:
            return None
        q = {s: np.array([self._state.motor_state[i].q for i in config.MOTOR_INDEX[s]]) for s in config.SIDES}
        return self._stamp, q

    def write(self, q: Dict[str, np.ndarray], weight: float) -> None:
        if self._pub is None:          # created only when we really command (never in --dry-run)
            from unitree_sdk2py.core.channel import ChannelPublisher
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
            from unitree_sdk2py.utils.crc import CRC
            self._pub = ChannelPublisher("rt/lowcmd" if self.sim else "rt/arm_sdk", LowCmd_)
            self._pub.Init()
            self._cmd = unitree_hg_msg_dds__LowCmd_()
            self._crc = CRC()
        if self._waist_hold is None:
            # Hold the waist where it is for the whole run: arm_sdk takes it over too, and default
            # slots (kp = 0) would leave it limp. Measured once, before the first frame.
            if self._state is None:
                raise RuntimeError("no rt/lowstate: cannot hold the waist, refusing to command")
            self._waist_hold = self.waist()
        for k, i in enumerate(config.WAIST_MOTOR_INDEX):
            m = self._cmd.motor_cmd[i]
            m.mode, m.q, m.dq, m.tau = 1, float(self._waist_hold[k]), 0.0, 0.0
            m.kp, m.kd = config.WAIST_KP[k], config.WAIST_KD[k]
        for s in config.SIDES:
            for k, i in enumerate(config.MOTOR_INDEX[s]):
                m = self._cmd.motor_cmd[i]
                wrist = k >= 4
                m.mode, m.q, m.dq, m.tau = 1, float(q[s][k]), 0.0, 0.0
                m.kp = config.KP_WRIST if wrist else config.KP_ARM
                m.kd = config.KD_WRIST if wrist else config.KD_ARM
        if not self.sim:
            self._cmd.motor_cmd[config.WEIGHT_SLOT].q = float(weight)
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._pub.Write(self._cmd)


STATE_PERIOD = 1 / 30   # s between STATE lines for the editor's live view (30 Hz)
MOTOR_PERIOD = 0.5      # s between motor temperature / voltage / error reports inside the STATE lines (2 Hz)


def motor_info(ms) -> dict:
    """Display only: per body motor its two temperatures (°C), its voltage, and the non-zero error words
    {motor index: motorstate}."""
    n = range(config.MOTOR_COUNT)
    return {"temp": [[int(v) for v in ms[i].temperature] for i in n],
            "vol": [round(float(ms[i].vol), 1) for i in n],
            "err": {i: int(ms[i].motorstate) for i in n if int(ms[i].motorstate)}}


def state_dict(io, arms, cmd=None, hand=None, now=None) -> dict:
    """Measured arms (+ waist, legs, IMU roll/pitch/yaw) and, while playing, the commanded arms and (when
    this run drives the hands) the last commanded hand values {side: 0..1}: the hands are not read back, so
    the editor's live view draws the fingers from it. Every MOTOR_PERIOD also the motor temperatures,
    voltages and error words (motor_info; display only, temperatures change slowly)."""
    d = {s: [round(float(v), 4) for v in arms[s]] for s in config.SIDES}
    if cmd is not None:
        d["cmd"] = {s: [round(float(v), 4) for v in cmd[s]] for s in config.SIDES}
    if hand is not None:
        d["hand"] = {s: round(float(hand[s]), 3) for s in config.SIDES}
    if hasattr(io, "waist") and getattr(io, "_state", None) is not None:
        d["waist"] = [round(float(v), 4) for v in io.waist()]
        ms = io._state.motor_state                     # legs, for the editor's live 3D view only
        d["legs"] = {"left": [round(float(ms[i].q), 4) for i in range(0, 6)],
                     "right": [round(float(ms[i].q), 4) for i in range(6, 12)]}
        imu = getattr(io._state, "imu_state", None)
        if imu is not None:
            d["rpy"] = [round(float(v), 4) for v in imu.rpy]   # pelvis tilt, for the robot's CoM
        now = time.perf_counter() if now is None else now
        if now - getattr(io, "_motors_at", float("-inf")) >= MOTOR_PERIOD:
            try:
                d.update(motor_info(ms))
                io._motors_at = now
            except Exception:                          # display only: never stop the stream (or a run)
                pass
    return d


def say(*args, **kwargs) -> None:
    """print() that never raises: a closed stdout (editor gone) must not skip the release."""
    try:
        print(*args, **kwargs)
    except OSError:
        pass


def print_state(d: dict) -> None:
    try:
        print("STATE " + json.dumps(d), flush=True)
    except OSError as e:                       # the editor reading our stdout is gone: nobody watches
        raise Abort(f"state output closed ({e})")


class OutputWriter:
    """Stdout for a run, written by a background thread so the control loop never blocks on the pipe (a
    slow editor stops reading -> the pipe fills -> print() would stall the loop mid-motion).

    state(d): 1-slot, drop-oldest: only the newest STATE line waits; older ones are dropped (counted).
    say(...): log lines, queued in order (the oldest are dropped beyond LOG_QUEUE). Neither ever blocks
    nor raises, except that state() raises Abort once the output is gone (editor closed: nobody watches),
    as print_state does."""

    LOG_QUEUE = 500

    def __init__(self, write: Optional[Callable[[str], None]] = None):
        self._write = write if write is not None else self._print
        self._cv = threading.Condition()
        self._state: Optional[dict] = None
        self._lines = collections.deque(maxlen=self.LOG_QUEUE)
        self._closing = False
        self.dropped_states = 0
        self.error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._loop, name="player-output", daemon=True)
        self._thread.start()

    @staticmethod
    def _print(line: str) -> None:
        print(line, flush=True)

    def state(self, d: dict) -> None:
        if self.error is not None:
            raise Abort(f"state output closed ({self.error})")
        with self._cv:
            if self._state is not None:
                self.dropped_states += 1
            self._state = d
            self._cv.notify()

    def say(self, *args, sep: str = " ", **_kw) -> None:
        with self._cv:
            self._lines.append(sep.join(str(a) for a in args))
            self._cv.notify()

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._lines and self._state is None and not self._closing:
                    self._cv.wait()
                if self._lines:
                    line = self._lines.popleft()
                elif self._state is not None:
                    line, self._state = self._state, None
                else:
                    return                                 # closing and drained
            if self.error is not None:
                continue                                   # output gone: drop the rest
            try:
                self._write(line if isinstance(line, str) else "STATE " + json.dumps(line))
            except Exception as e:                         # OSError: the reader is gone
                self.error = e

    def close(self, timeout: float = 2.0) -> bool:
        """Flush what is queued (up to `timeout` s; a stuck reader cannot hold the process). True if done."""
        with self._cv:
            self._closing = True
            self._cv.notify()
        self._thread.join(timeout)
        return not self._thread.is_alive()


def monitor(io) -> int:
    """Read-only: print the measured pose ~30 Hz until Ctrl+C / SIGTERM. Never sends anything."""
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    quiet_since = time.perf_counter()          # grace period before the first message
    try:
        while True:
            st = io.latest()
            if st is None or time.perf_counter() - st[0] > 1.0:
                if quiet_since is None or time.perf_counter() - quiet_since > 5.0:
                    print("no rt/lowstate (robot off or wrong --iface?)", flush=True)
                    quiet_since = time.perf_counter()
            else:
                quiet_since = None
                print_state(state_dict(io, st[1]))
            time.sleep(STATE_PERIOD)
    except (KeyboardInterrupt, Abort):
        return 0


def acquire_arm_lock(path: str = None) -> int:
    """Exclusive, non-blocking flock on config.ARM_SDK_LOCK: only one player commands the arms. Returns the
    fd; keep it open for the whole process (the lock goes with the process, also on a crash). Raises Abort
    if another player holds it."""
    path = path or config.ARM_SDK_LOCK
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except OSError as e:
        raise Abort(f"cannot open the arm lock {path} ({e})")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            holder = os.pread(fd, 32, 0).decode(errors="replace").strip() or "?"
        except OSError:
            holder = "?"
        os.close(fd)
        raise Abort(f"another player (pid {holder}) is commanding the arms ({path} is locked): "
                    "wait for it or STOP it first")
    try:
        os.fchmod(fd, 0o666)                   # the next user may lock it too (only the owner can chmod)
    except OSError:
        pass
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
    return fd


def arm_server_active() -> bool:
    return subprocess.run(["systemctl", "is-active", "--quiet", config.ARM_SERVER_UNIT]).returncode == 0


# ── player ───────────────────────────────────────────────────────────────────────────────────────

class Player:
    def __init__(self, io, hands=None, now: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep, speed: float = 1.0, log=print,
                 state_out: Optional[Callable[[dict], None]] = None, run_log: Optional[RunLog] = None):
        self.io, self.hands, self.now, self.sleep, self.log = io, hands, now, sleep, log
        self.run_log = run_log                # per-tick log for measurements (None: off)
        self.phase = "other"                  # what the ticks belong to (run_log.PHASES)
        self.state_out = state_out            # editor's live 3D view: measured pose ~30 Hz
        self._last_state_out = -1.0
        self.speed = speed
        self.weight = 0.0
        self.last_cmd: Optional[Dict[str, np.ndarray]] = None
        self.last_hand: Optional[Dict[str, float]] = None   # last hand values sent (only with hands)
        self.worst_overrun = 0.0
        self.overruns_5ms = 0
        self.stalls = 0                       # ticks later than LOOP_LATE_SHIFT_S (the trajectory paused)
        self.worst_stall = 0.0
        self._err_since: Optional[float] = None
        self.dt = 1.0 / config.CONTROL_HZ
        self.holding = False                  # in the hold at the end (the sequence itself is done)

    def _stall_shift(self, deadline: float, abort: bool = True) -> float:
        """Never catch up with a burst: a tick later than LOOP_LATE_SHIFT_S returns the lateness, by which the
        caller shifts its schedule (the trajectory pauses for the stall and goes on from the last command).
        Later than LOOP_LATE_ABORT_S: Abort (the caller's release follows) unless abort=False (release)."""
        late = self.now() - deadline
        if late <= config.LOOP_LATE_SHIFT_S:
            return 0.0
        self.stalls += 1
        self.worst_stall = max(self.worst_stall, late)
        if abort and late > config.LOOP_LATE_ABORT_S:
            raise Abort(f"control loop stalled {late * 1000:.0f} ms (limit {config.LOOP_LATE_ABORT_S * 1000:.0f} ms)")
        self.log(f"control loop {late * 1000:.0f} ms late: trajectory paused, continuing from the last command")
        return late

    # one control tick at an absolute deadline
    def _tick(self, deadline: float, q: Dict[str, np.ndarray], weight: float, hand=None, check=True):
        late = self.now() - deadline
        if late > 0:
            self.worst_overrun = max(self.worst_overrun, late)
            if late > 0.005:
                self.overruns_5ms += 1
        else:
            self.sleep(-late)
        st = self.io.latest()
        if st is None or self.now() - st[0] > config.LOWSTATE_TIMEOUT:
            raise Abort(f"rt/lowstate stopped for more than {config.LOWSTATE_TIMEOUT} s")
        if self.state_out is not None and self.now() - self._last_state_out >= STATE_PERIOD:
            self._last_state_out = self.now()
            self.state_out(state_dict(self.io, st[1], q, self.last_hand, now=self._last_state_out))
        if check and weight >= 1.0 and self.last_cmd is not None:
            err = max(np.max(np.abs(st[1][s] - self.last_cmd[s])) for s in config.SIDES)
            if err > config.MAX_TRACKING_ERR:
                self._err_since = self._err_since if self._err_since is not None else self.now()
                if self.now() - self._err_since > config.TRACKING_ERR_TIME:
                    raise Abort(f"an arm lags its command by {err:.2f} rad (contact?)")
            else:
                self._err_since = None
        self.io.write(q, weight)
        self.weight, self.last_cmd = weight, {s: np.array(q[s]) for s in config.SIDES}
        if hand is not None and self.hands is not None:
            self.hands.set(hand["left"], hand["right"])
            self.last_hand = {s: float(hand[s]) for s in config.SIDES}
        if self.run_log is not None:
            self.run_log.tick(self.phase, q, weight, st[1], self.last_hand)

    def _segment(self, duration: float, q_at: Callable[[float], Dict], w_at: Callable[[float], float],
                 hand_at=None, check=True):
        n = max(1, int(round(duration / self.dt)))
        t0 = self.now()
        for k in range(1, n + 1):
            t0 += self._stall_shift(t0 + k * self.dt)
            f = k / n
            self._tick(t0 + k * self.dt, q_at(f), w_at(f), hand_at(f) if hand_at else None, check)

    def ramp_in(self, q_meas):
        hold = {s: np.array(q_meas[s]) for s in config.SIDES}
        self._segment(config.WEIGHT_RAMP_S, lambda f: hold, lambda f: f, check=False)

    def move(self, q_from, q_to, duration):
        a = {s: np.array(q_from[s]) for s in config.SIDES}
        b = {s: np.array(q_to[s]) for s in config.SIDES}
        self._segment(duration, lambda f: {s: a[s] + gc.min_jerk_value(f) * (b[s] - a[s]) for s in config.SIDES},
                      lambda f: 1.0)

    def play_step(self, step: dict):
        arrs = sq.step_arrays(step)
        n = len(arrs["left"])
        dur = step["duration"] / self.speed

        def q_at(f):
            x = f * (n - 1)
            i = min(int(x), n - 2)
            r = x - i
            return {s: arrs[s][i] + r * (arrs[s][i + 1] - arrs[s][i]) for s in config.SIDES}

        first = step.get("thumb_first", [])

        def hand_at(f):           # negative: thumb first, then bend (hands.angles_for)
            return {s: (-1.0 if s in first else 1.0) * (step["hand_start"][s] + f * (step["hand_end"][s]
                                                                              - step["hand_start"][s]))
                    for s in config.SIDES}

        self._segment(dur, q_at, lambda f: 1.0, hand_at)

    def hold(self, duration):
        q = self.last_cmd
        self._segment(duration, lambda f: q, lambda f: 1.0)

    def release(self):
        """Weight from its current value to 0 over RELEASE_RAMP_S, holding the last command. Never raises."""
        if self.last_cmd is None:
            return
        w0, q = self.weight, self.last_cmd
        self.phase = "release"
        if self.run_log is not None:
            self.run_log.event("release_start", f"weight {w0:.3f}")
        n = max(1, int(round(config.RELEASE_RAMP_S / self.dt)))
        t0 = self.now()
        for k in range(1, n + 1):
            try:
                t0 += self._stall_shift(t0 + k * self.dt, abort=False)   # the weight too: never a jump
            except Exception:
                pass
            deadline = t0 + k * self.dt
            late = self.now() - deadline
            if late < 0:
                self.sleep(-late)
            try:
                self.io.write(q, w0 * (1.0 - k / n))
            except Exception as e:                    # keep ramping; report once
                self.log(f"release: write failed ({e})")
            self.weight = w0 * (1.0 - k / n)
            if self.run_log is not None:
                try:
                    st = self.io.latest()
                except Exception:
                    st = None
                self.run_log.tick("release", q, self.weight, st[1] if st else None, self.last_hand)
        if self.run_log is not None:
            self.run_log.event("release_end")

    def run(self, seq: dict, q_meas, back: bool = True, hold_end: float = 0.0):
        first = {s: np.array(seq["steps"][0]["traj"][s][0]) for s in config.SIDES}
        self._mark("ramp_in")
        self.ramp_in(q_meas)
        self._mark("move_to_start")
        self.move(q_meas, first, config.MOVE_TO_START_S)
        for i, step in enumerate(seq["steps"], start=1):
            self.log(f"step {i}/{len(seq['steps'])}: {step['name']}")
            self._mark("step", f"{i} {step['name']}")
            self.play_step(step)
        self._mark("hold")
        self.hold(1.0)
        if hold_end > 0:                       # Ctrl+C / STOP ends it early; the watchdogs stay on
            self.holding = True
            self.log(f"holding the end pose (up to {hold_end:.0f} s): STOP releases the arms")
            self.hold(hold_end)
            self.log("hold time over: releasing")
        elif back:
            self._mark("move_back")
            self.move(self.last_cmd, q_meas, config.MOVE_TO_START_S)
        self._mark("other", "sequence done")

    def _mark(self, phase: str, text: str = "") -> None:
        self.phase = phase
        if self.run_log is not None:
            self.run_log.event(phase, text)


# ── checks before anything moves ────────────────────────────────────────────────────────────────

def transition_problems(seq: dict, q_meas, checker, back: bool = True):
    """Self-collision of the moves only the player makes: measured pose -> first sample, and (unless
    --no-return) last sample -> measured pose; both min-jerk over MOVE_TO_START_S. The fingers (hand model)
    are taken at the sequence's first hand values for the way in and its last ones for the way back."""
    n = gc.n_samples(config.MOVE_TO_START_S)
    first = {s: np.array(seq["steps"][0]["traj"][s][0]) for s in config.SIDES}
    last = {s: np.array(seq["steps"][-1]["traj"][s][-1]) for s in config.SIDES}
    h_first = {s: seq["steps"][0].get("hand_start", {}).get(s, 1.0) for s in config.SIDES}
    h_last = {s: seq["steps"][-1].get("hand_end", {}).get(s, 1.0) for s in config.SIDES}
    moves = [("move to the first pose", q_meas, first, h_first)]
    if back:
        moves.append(("return to the start pose", last, q_meas, h_last))
    problems = []
    now_hit = checker.check(q_meas, hands=h_first)
    if now_hit:
        problems.append(f"the arms are already within {config.COLLISION_MARGIN * 100:.0f} cm of the body or the "
                        f"table: {now_hit}")
    for name, a, b, h in moves:
        hit, frac = checker.check_traj({s: gc.joint_traj(a[s], b[s], n) for s in config.SIDES}, hands=h)
        if hit:
            problems.append(f"{name}: collision at {frac:.0%}: {hit}")
    return problems


def load_sequence(path: str, expect_sha256: Optional[str] = None) -> dict:
    """Read the file ONCE; with expect_sha256 (the editor's confirmed run file) refuse unless its bytes have
    exactly that sha256, then validate those same bytes. Raises sq.SequenceError."""
    if expect_sha256 is None:
        return sq.validate_sequence(path)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise sq.SequenceError(f"cannot read {path} ({e.strerror or e})")
    got = hashlib.sha256(data).hexdigest()
    if got != expect_sha256.strip().lower():
        raise sq.SequenceError(f"refusing to play: {os.path.basename(path)} is not the confirmed sequence "
                               f"(sha256 {got[:12]}..., expected {expect_sha256.strip()[:12]}...)")
    try:
        seq = json.loads(data)
    except ValueError as e:
        raise sq.SequenceError(f"{os.path.basename(path)} is not valid JSON ({e})")
    return sq.validate_sequence(seq)


def preflight(seq: dict, checker) -> None:
    problems = sq.safety_problems(seq, checker)
    if problems:
        raise Abort("refusing to play:\n  " + "\n  ".join(problems))


def start_offset_deg(seq: dict, q_meas) -> float:
    first = {s: np.array(seq["steps"][0]["traj"][s][0]) for s in config.SIDES}
    return float(np.degrees(max(np.max(np.abs(first[s] - q_meas[s])) for s in config.SIDES)))


def wait_lowstate(io, timeout=config.LOWSTATE_FIRST_TIMEOUT, now=time.perf_counter, sleep=time.sleep):
    t0 = now()
    while now() - t0 < timeout:
        st = io.latest()
        if st is not None:
            return st[1]
        sleep(0.05)
    return None


def uses_hands(seq: dict) -> bool:
    return any(st["hand_start"][s] < 1.0 or st["hand_end"][s] < 1.0
               for st in seq["steps"] for s in config.SIDES)


def save_run_log(run_log: RunLog, args, code: int, player: "Player") -> Optional[str]:
    """After the release: the run's ticks, events and what was played (the sequence file itself, since the
    agent's run files are deleted later). Never raises."""
    try:
        with open(args.file, "rb") as f:
            raw = f.read()
        text, sha = raw.decode("utf-8", "replace"), hashlib.sha256(raw).hexdigest()
    except Exception:
        text, sha = "", None
    return run_log.save(sequence_file=os.path.basename(args.file or ""), sequence_sha256=sha, sequence=text,
                        speed=args.speed, no_return=args.no_return, hold_at_end=args.hold_at_end, exit_code=code,
                        worst_overrun_s=player.worst_overrun, stalls=player.stalls)


def main(argv=None) -> int:
    held = []                                  # lock fds: kept for the whole run, closed after the release
    try:
        return _main(argv, held)
    finally:
        for fd in held:
            os.close(fd)


def _main(argv, held: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="sequence to play (not needed with --read-pose)")
    ap.add_argument("--iface", default="eth0", help="interface holding 192.168.123.164 (see `ip addr`)")
    ap.add_argument("--sim", action="store_true", help="unitree_mujoco: domain 1, lo, rt/lowcmd, no hands")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--no-return", action="store_true")
    ap.add_argument("--hold-at-end", type=float, default=0.0, metavar="S",
                    help=f"hold the end pose up to S s (max {config.HOLD_AT_END_MAX_S:.0f}) instead of returning; "
                         "Ctrl+C releases")
    ap.add_argument("--dry-run", action="store_true", help="checks and summary only; nothing is sent")
    ap.add_argument("--expect-sha256", metavar="HEX",
                    help="refuse unless the file's sha256 is HEX (the editor passes the confirmed run file's)")
    ap.add_argument("--speed", type=float, default=1.0, help=f"{config.SPEED_MIN} .. {config.SPEED_MAX}")
    ap.add_argument("--force-start", action="store_true",
                    help=f"allow a start offset above {config.MAX_START_OFFSET_DEG} deg")
    ap.add_argument("--yes", action="store_true",
                    help="start without the Enter prompt (the editor confirms with a typed PLAY instead)")
    ap.add_argument("--read-pose", action="store_true",
                    help="print the measured arm angles as JSON and exit (read-only)")
    ap.add_argument("--monitor", action="store_true",
                    help="print the measured pose ~30 Hz until Ctrl+C (read-only; editor live view)")
    ap.add_argument("--stream-state", action="store_true",
                    help="while playing, print STATE lines (~30 Hz) for the editor's live 3D view")
    ap.add_argument("--log-dir", metavar="DIR",
                    help="write every control tick and the stop events to DIR/run_*.npz after the release "
                         "(default: $MOTION_STUDIO_RUN_LOG_DIR; empty = off)")
    args = ap.parse_args(argv)

    if args.monitor:
        return monitor(RobotIO(args.iface, sim=args.sim))
    if args.read_pose:
        io = RobotIO(args.iface, sim=args.sim)
        q = wait_lowstate(io)
        if q is None:
            print(f"no rt/lowstate within {config.LOWSTATE_FIRST_TIMEOUT:.0f} s on {args.iface}")
            return 2
        print("POSE " + json.dumps({s: [round(float(v), 5) for v in q[s]] for s in config.SIDES}))
        return 0
    if not args.file:
        ap.error("a sequence file is required")

    if not args.dry_run and not args.sim and config.REAL_ROBOT_LOCKOUT:
        print("real-robot playback is disabled (config.REAL_ROBOT_LOCKOUT): "
              + config.REAL_ROBOT_LOCKOUT)
        return 2
    if not 0.0 <= args.hold_at_end <= config.HOLD_AT_END_MAX_S:
        print(f"--hold-at-end must be between 0 and {config.HOLD_AT_END_MAX_S:.0f} s")
        return 2
    if args.hold_at_end > 0:
        args.no_return = True                  # holding the end pose replaces the return
    if not config.SPEED_MIN <= args.speed <= config.SPEED_MAX:
        print(f"--speed must be between {config.SPEED_MIN} and {config.SPEED_MAX}")
        return 2
    try:
        seq = load_sequence(args.file, args.expect_sha256)     # before anything moves
        checker = collision.CollisionChecker()
        checker.set_scene(scene.from_sequence(seq))    # its table: also for the moves to/from the start
        preflight(seq, checker)
    except (sq.SequenceError, Abort) as e:
        print(e)
        return 2
    if not args.dry_run:
        # Before anything can write (also before the hands and the DDS publisher); held until exit.
        try:
            held.append(acquire_arm_lock())
        except Abort as e:
            print(e)
            return 2
    if not args.sim and arm_server_active():
        print(f"{config.ARM_SERVER_UNIT} is running (it also writes rt/arm_sdk and owns the hand ports). "
              "Stop it from Menu -> Modules first.")
        return 2

    io = RobotIO(args.iface, sim=args.sim)
    q_meas = wait_lowstate(io)
    total = sum(st["duration"] for st in seq["steps"]) / args.speed
    end = (f"then holds the end pose up to {args.hold_at_end:.0f} s (STOP releases)" if args.hold_at_end > 0
           else "then stays at the end" if args.no_return else "then returns to the start pose")
    print(f"{args.file}: {len(seq['steps'])} steps, {total:.1f} s at speed {args.speed}, {end}")
    if q_meas is None:
        print(f"no rt/lowstate within {config.LOWSTATE_FIRST_TIMEOUT:.0f} s on {args.iface}"
              + (" (dry run: start offset not checked)" if args.dry_run else ""))
        return 0 if args.dry_run else 2
    offset = start_offset_deg(seq, q_meas)
    first = seq["steps"][0]["traj"]
    for s in config.SIDES:
        print(f"  {s:5s} measured  " + " ".join(f"{np.degrees(v):7.1f}" for v in q_meas[s]) + "  deg")
        print(f"  {s:5s} 1st sample" + " ".join(f"{np.degrees(v):7.1f}" for v in first[s][0]))
    print("        (" + ", ".join(config.ARM_JOINT_SUFFIXES) + ")")
    print(f"largest joint offset from the measured pose to the first sample: {offset:.1f} deg")
    if offset > config.MAX_START_OFFSET_DEG and not args.force_start:
        print(f"above {config.MAX_START_OFFSET_DEG} deg: move the arms closer or pass --force-start")
        return 2
    problems = transition_problems(seq, q_meas, checker, back=not args.no_return)
    if problems:
        print("refusing to play:\n  " + "\n  ".join(problems))
        return 2
    print("collision check of the moves to the first pose and back: clear")
    if args.dry_run:
        print("dry run: nothing sent")
        return 0

    hands = None
    if not args.sim and not args.no_hands and uses_hands(seq):
        from core import hands as hands_mod
        try:
            hands = hands_mod.Hands()
            hands.check()
        except Exception as e:
            print(f"hands not answering ({e}); fit/check them or pass --no-hands")
            return 2

    if not args.yes:
        input("Ready. Unitree remote in hand, 1 m clear around the arms. Press Enter to start (Ctrl+C aborts).")

    run_log = None if args.dry_run else RunLog.from_args(args.log_dir)

    def on_term(signum, frame):
        if run_log is not None:
            run_log.event("sigterm")
        raise Abort("SIGTERM")
    signal.signal(signal.SIGTERM, on_term)
    if run_log is not None:                    # the moment the editor's STOP arrives (SIGINT), for the stop timing
        def on_int(signum, frame):
            run_log.event("sigint")
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, on_int)

    # From here on stdout is written by a background thread: a slow reader can never stall the loop.
    out = OutputWriter()
    player = Player(io, hands, speed=args.speed, log=out.say, state_out=out.state if args.stream_state else None,
                    run_log=run_log)
    code = 0
    try:
        player.run(seq, q_meas, back=not args.no_return, hold_end=args.hold_at_end)
        out.say("done")
    except KeyboardInterrupt:
        if player.holding:                     # the sequence finished; STOP just ends the hold
            out.say("hold ended by STOP")
        else:
            out.say("aborted: Ctrl+C")
            code = 1
    except Abort as e:
        out.say(f"aborted: {e}")
        code = 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # a second Ctrl+C must not cut the release
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        out.say(f"releasing arms over {config.RELEASE_RAMP_S:.0f} s ...")   # never raises nor blocks
        player.release()
        if hands is not None:
            hands.close()
            if hands.errors:
                out.say("hand errors:", *hands.errors[:5], sep="\n  ")
        out.say(f"released. worst loop overrun {player.worst_overrun * 1000:.1f} ms, "
                f"{player.overruns_5ms} overruns above 5 ms, {player.stalls} stalls above "
                f"{config.LOOP_LATE_SHIFT_S * 1000:.0f} ms (worst {player.worst_stall * 1000:.0f} ms)")
        if player.overruns_5ms > 0.01 * config.CONTROL_HZ * total:
            out.say("frequent overruns: set CONTROL_HZ = 100 in config.py")
        if run_log is not None:
            out.say(f"run log: {save_run_log(run_log, args, code, player) or 'NOT written (' + str(run_log.error) + ')'}")
        out.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
