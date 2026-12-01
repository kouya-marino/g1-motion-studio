"""player.py with a fake robot and a virtual clock: weight ramps, release on abort, speed limits,
start offset, lowstate timeout, tracking error, arm-server interlock, dry run sends nothing."""
import copy
import os

import numpy as np
import pytest

from core import collision
from core import config
from g1 import player
from core import sequence as sq

EXAMPLE = os.path.join(config.ROOT, "sequences", "example_pick.json")


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.0)


class FakeIO:
    """Measured pose = last command, unless a test says otherwise."""

    def __init__(self, clock, q0, stale_after=None, stuck_after=None):
        self.clock, self.q = clock, {s: np.array(q0[s]) for s in config.SIDES}
        self.writes = []                     # (time, q, weight)
        self.stale_after, self.stuck_after = stale_after, stuck_after

    def latest(self):
        stamp = self.clock.t
        if self.stale_after is not None and self.clock.t > self.stale_after:
            stamp = self.stale_after         # no new rt/lowstate since then
        return stamp, {s: self.q[s].copy() for s in config.SIDES}

    def write(self, q, weight):
        self.writes.append((self.clock.t, {s: np.array(q[s]) for s in config.SIDES}, weight))
        if self.stuck_after is None or self.clock.t < self.stuck_after:
            self.q = {s: np.array(q[s]) for s in config.SIDES}


@pytest.fixture(scope="module")
def seq():
    return sq.validate_sequence(EXAMPLE)


def _measured(seq, offset=0.05):
    return {s: np.array(seq["steps"][0]["traj"][s][0]) + offset for s in config.SIDES}


def _run(seq, io, clock, **kw):
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None, **kw)
    err = None
    try:
        p.run(seq, _measured(seq))
    except player.Abort as e:
        err = e
    finally:
        p.release()
    return p, err


def test_full_run_ramps_and_releases(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    p, err = _run(seq, io, clock)
    assert err is None
    w = np.array([x[2] for x in io.writes])
    n_in = int(round(config.WEIGHT_RAMP_S * config.CONTROL_HZ))
    assert np.all(np.diff(w[:n_in]) > 0) and abs(w[n_in - 1] - 1.0) < 1e-9    # 0 -> 1, rising
    n_out = int(round(config.RELEASE_RAMP_S * config.CONTROL_HZ))
    assert np.max(np.abs(np.diff(w))) <= 1.0 / min(n_in, n_out) + 1e-9        # never a jump
    assert w[-1] == 0.0                                                       # released
    assert np.all(np.diff(w[-n_out:]) < 0)


def test_commands_never_jump(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    _run(seq, io, clock)
    qs = np.array([np.concatenate([x[1]["left"], x[1]["right"]]) for x in io.writes])
    step_max = np.max(np.abs(np.diff(qs, axis=0)))
    assert step_max <= config.MAX_JOINT_SPEED / config.CONTROL_HZ * 1.05


def test_abort_on_tracking_error_still_releases(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq), stuck_after=config.WEIGHT_RAMP_S + 4.0)   # arm blocked mid-play
    p, err = _run(seq, io, clock)
    assert err is not None and "lags" in str(err)
    w = [x[2] for x in io.writes]
    assert w[-1] == 0.0 and max(abs(a - b) for a, b in zip(w, w[1:])) < 0.01


def test_abort_on_lost_lowstate(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq), stale_after=config.WEIGHT_RAMP_S + 2.0)
    _, err = _run(seq, io, clock)
    assert err is not None and "lowstate" in str(err)
    assert io.writes[-1][2] == 0.0


def test_speed_scaling_lengthens_playback(seq):
    c1, c2 = Clock(), Clock()
    _run(seq, FakeIO(c1, _measured(seq)), c1, speed=1.0)
    _run(seq, FakeIO(c2, _measured(seq)), c2, speed=0.5)
    play = sum(st["duration"] for st in seq["steps"])
    assert abs((c2.t - c1.t) - play) < 0.1


def test_too_fast_sequence_is_refused(seq):
    fast = copy.deepcopy(seq)
    fast["steps"][0]["duration"] = 0.05
    with pytest.raises(player.Abort, match="too fast"):
        player.preflight(fast, collision.CollisionChecker())


def test_start_offset(seq):
    assert abs(player.start_offset_deg(seq, _measured(seq, offset=np.radians(10))) - 10.0) < 1e-6


class Boom(Exception):
    pass


def test_cli_refuses_while_arm_server_runs(monkeypatch):
    monkeypatch.setattr(player, "arm_server_active", lambda: True)
    monkeypatch.setattr(player, "RobotIO", lambda *a, **k: (_ for _ in ()).throw(Boom()))
    assert player.main([EXAMPLE, "--dry-run"]) == 2


def test_cli_bad_speed():
    assert player.main([EXAMPLE, "--speed", "2.0"]) == 2


def test_dry_run_sends_nothing(monkeypatch, seq):
    monkeypatch.setattr(player, "arm_server_active", lambda: False)
    clock = Clock()
    io = FakeIO(clock, _measured(seq, offset=0.0))
    monkeypatch.setattr(player, "RobotIO", lambda *a, **k: io)
    assert player.main([EXAMPLE, "--dry-run"]) == 0
    assert io.writes == []


def test_transitions_are_collision_checked(seq):
    cc = collision.CollisionChecker()
    clear = player.transition_problems(seq, {s: np.array(config.HOME[s]) for s in config.SIDES}, cc)
    assert clear == []
    from core import g1_core as gc
    import pinocchio as pin
    a = gc.G1Arms()["right"]
    q_in, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest, position_only=True)
    bad = player.transition_problems(seq, {"left": np.array(config.HOME["left"]), "right": q_in}, cc)
    assert bad and any("collision" in p or "within" in p for p in bad)


def test_robot_io_holds_the_waist():
    """Regression (2026-10-22, the G1 almost fell): every arm_sdk frame must hold the waist with
    stiffness at its measured angles, not leave the waist slots at kp = 0."""
    from types import SimpleNamespace
    pytest.importorskip("unitree_sdk2py", reason="needs the Unitree SDK (on the robot)")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_

    io = player.RobotIO.__new__(player.RobotIO)
    io.sim = False
    measured = {12: 0.05, 13: -0.02, 14: 0.03}
    io._state = SimpleNamespace(motor_state=[SimpleNamespace(q=measured.get(i, 0.1)) for i in range(35)])
    io._stamp = 0.0
    io._waist_hold = None
    io._cmd = unitree_hg_msg_dds__LowCmd_()
    sent = []
    io._pub = SimpleNamespace(Write=lambda c: sent.append(c))
    io._crc = SimpleNamespace(Crc=lambda c: 0)
    io.write({s: np.zeros(7) for s in config.SIDES}, 1.0)
    io._state.motor_state[12].q = 0.5                      # waist drifts later: hold stays at start
    io.write({s: np.zeros(7) for s in config.SIDES}, 1.0)
    cmd = sent[-1]
    for k, i in enumerate(config.WAIST_MOTOR_INDEX):
        m = cmd.motor_cmd[i]
        assert m.mode == 1 and m.kp == config.WAIST_KP[k] and m.kd == config.WAIST_KD[k] > 0
        assert abs(m.q - measured[i]) < 1e-9
    for i in range(12):                                    # legs untouched
        assert cmd.motor_cmd[i].kp == 0 and cmd.motor_cmd[i].mode == 0
    assert cmd.motor_cmd[config.WEIGHT_SLOT].q == 1.0


def test_run_streams_state_for_the_live_view(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    io.waist = lambda: np.array([0.01, 0.0, -0.02])
    from types import SimpleNamespace
    io._state = SimpleNamespace(motor_state=[SimpleNamespace(q=0.1 * (i % 3)) for i in range(35)],
                                imu_state=SimpleNamespace(rpy=[0.01, -0.02, 1.5]))
    got = []
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None, state_out=got.append)
    p.run(seq, _measured(seq))
    p.release()
    expected = clock.t / player.STATE_PERIOD
    assert 0.8 * expected < len(got) <= expected + 2          # ~30 Hz
    assert got[0]["waist"] == [0.01, 0.0, -0.02] and len(got[0]["right"]) == 7
    assert len(got[0]["legs"]["left"]) == 6 and len(got[0]["legs"]["right"]) == 6
    assert got[0]["rpy"] == [0.01, -0.02, 1.5]                # pelvis tilt for the robot's CoM
    assert all(len(d["cmd"][s]) == 7 for d in got for s in config.SIDES)   # planned pose, for the sim CoM


def test_closed_editor_pipe_aborts_and_still_releases(seq, monkeypatch):
    """Regression: if the editor reading our stdout dies, the run must stop AND release smoothly."""
    import builtins

    def broken(*a, **k):
        raise BrokenPipeError("editor gone")
    monkeypatch.setattr(builtins, "print", broken)
    player.say("this must not raise")                        # say() swallows it
    with pytest.raises(player.Abort, match="state output closed"):
        player.print_state({"left": [0] * 7})
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    # the editor dies 7 s into the run (weight is 1, the arms are moving)
    out = lambda d: player.print_state(d) if clock.t > 7.0 else None
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=player.say, state_out=out)
    with pytest.raises(player.Abort):
        p.run(seq, _measured(seq))
    assert p.weight == 1.0
    p.release()
    w = [x[2] for x in io.writes]
    assert w[-1] == 0.0 and max(abs(a - b) for a, b in zip(w, w[1:])) < 0.01   # smooth, no jump


def test_hold_at_end_keeps_the_last_pose(seq):
    """--hold-at-end: no return; the end pose is held at full weight, then released smoothly."""
    c_back, c_hold = Clock(), Clock()
    _run(seq, FakeIO(c_back, _measured(seq)), c_back)
    io = FakeIO(c_hold, _measured(seq))
    p = player.Player(io, now=c_hold.now, sleep=c_hold.sleep, log=lambda *_: None)
    p.run(seq, _measured(seq), back=False, hold_end=5.0)
    assert p.holding and p.weight == 1.0
    last = {s: np.array(seq["steps"][-1]["traj"][s][-1]) for s in config.SIDES}
    held = [x for x in io.writes if x[0] > c_hold.t - 5.0]
    assert held and all(np.allclose(x[1][s], last[s]) and x[2] == 1.0 for x in held for s in config.SIDES)
    p.release()
    assert io.writes[-1][2] == 0.0
    # 5 s of hold instead of the 3 s return
    assert abs((c_hold.t - c_back.t) - (5.0 - config.MOVE_TO_START_S)) < 0.1


def test_hold_at_end_limit():
    assert player.main([EXAMPLE, "--dry-run", "--hold-at-end", str(config.HOLD_AT_END_MAX_S + 1)]) == 2


# ── H1: a stalled loop never catches up with a burst; the live state output never blocks it ──────

class StallIO(FakeIO):
    """Each write at or after a listed time blocks the (virtual) clock once by the given seconds, as a
    blocking stdout pipe or a slow hand port would."""

    def __init__(self, clock, q0, stalls):
        super().__init__(clock, q0)
        self.stalls = sorted(stalls)

    def write(self, q, weight):
        super().write(q, weight)
        if self.stalls and self.clock.t >= self.stalls[0][0]:
            self.clock.t += self.stalls.pop(0)[1]


def _speeds(io):
    """Commanded joint speed (rad/s) between consecutive writes."""
    t = np.array([x[0] for x in io.writes])
    qs = np.array([np.concatenate([x[1]["left"], x[1]["right"]]) for x in io.writes])
    dq = np.max(np.abs(np.diff(qs, axis=0)), axis=1)
    dt = np.diff(t)
    assert np.all(dt > 0), "two commands at the same instant: a burst"
    return dq / dt


def _move_times(io):
    """Virtual times at which the commanded pose changed (excludes ramp-in/out holds)."""
    return [b[0] for a, b in zip(io.writes, io.writes[1:])
            if any(not np.allclose(a[1][s], b[1][s]) for s in config.SIDES)]


def test_stall_pauses_the_trajectory_instead_of_a_burst(seq):
    clock = Clock()
    t_stall = config.WEIGHT_RAMP_S + config.MOVE_TO_START_S + 1.0          # mid-play
    io = StallIO(clock, _measured(seq), [(t_stall, 0.2), (t_stall + 2.0, 0.25)])
    logs = []
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=logs.append)
    p.run(seq, _measured(seq))
    p.release()
    assert p.stalls == 2 and abs(p.worst_stall - 0.25) < 0.01
    assert sum("trajectory paused" in str(l) for l in logs) == 2
    v = _speeds(io)
    assert np.max(v) <= config.MAX_JOINT_SPEED * 1.05                       # per second, through the stalls
    # the run took the stall time longer, i.e. the trajectory paused rather than skipped ahead
    c0 = Clock()
    _run(seq, FakeIO(c0, _measured(seq)), c0)
    assert abs((clock.t - c0.t) - 0.45) < 0.02
    assert io.writes[-1][2] == 0.0


def test_stall_beyond_the_limit_aborts_and_releases_smoothly(seq):
    clock = Clock()
    t_stall = config.WEIGHT_RAMP_S + config.MOVE_TO_START_S + 1.0
    io = StallIO(clock, _measured(seq), [(t_stall, config.LOOP_LATE_ABORT_S + 0.05)])
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None)
    with pytest.raises(player.Abort, match="stalled"):
        p.run(seq, _measured(seq))
    n_before = len(io.writes)
    p.release()
    assert np.max(_speeds(io)) <= config.MAX_JOINT_SPEED * 1.05
    rel = [x for x in io.writes[n_before:]]
    assert all(np.allclose(x[1][s], io.writes[n_before - 1][1][s]) for x in rel for s in config.SIDES)
    w = [x[2] for x in io.writes]
    assert w[-1] == 0.0 and max(abs(a - b) for a, b in zip(w, w[1:])) < 0.01


def test_release_stall_does_not_drop_the_weight_at_once(seq):
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None)
    p.ramp_in(_measured(seq))
    n0 = len(io.writes)
    orig = io.write

    def slow_once(q, w, state={"done": False}):
        orig(q, w)
        if not state["done"] and w < 0.5:
            state["done"] = True
            clock.t += 1.0                                                   # long stall mid-release
    io.write = slow_once
    p.release()
    w = [x[2] for x in io.writes[n0 - 1:]]
    assert w[-1] == 0.0 and max(abs(a - b) for a, b in zip(w, w[1:])) < 0.01


def test_small_lateness_is_caught_up_without_pausing(seq):
    clock = Clock()
    t0 = config.WEIGHT_RAMP_S + config.MOVE_TO_START_S + 1.0
    io = StallIO(clock, _measured(seq), [(t0, config.LOOP_LATE_SHIFT_S / 2)])
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None)
    p.run(seq, _measured(seq))
    assert p.stalls == 0                                                     # jitter: no pause
    qs = np.array([np.concatenate([x[1]["left"], x[1]["right"]]) for x in io.writes])
    # the catch-up is bounded by the threshold: at most LOOP_LATE_SHIFT_S of trajectory at once
    assert np.max(np.abs(np.diff(qs, axis=0))) <= config.MAX_JOINT_SPEED * (config.LOOP_LATE_SHIFT_S + p.dt)


def test_blocking_state_output_does_not_delay_ticks(seq):
    import threading
    import time
    gate = threading.Event()
    written = []

    def blocking_write(line):                       # the editor stopped reading: the pipe is full
        gate.wait()
        written.append(line)
    out = player.OutputWriter(blocking_write)
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=out.say, state_out=out.state)
    done = threading.Event()
    th = threading.Thread(target=lambda: (p.run(seq, _measured(seq)), p.release(), done.set()), daemon=True)
    t = time.time()
    th.start()
    assert done.wait(30.0), "the control loop blocked on the state output"
    assert time.time() - t < 30.0 and p.stalls == 0
    assert out.dropped_states > 100                  # older STATE lines dropped, never queued up
    gate.set()
    assert out.close(5.0)
    states = [l for l in written if l.startswith("STATE ")]
    assert len(states) <= 2                          # only the newest one waited
    assert any("step 1/" in l for l in written)      # log lines kept, in order


def test_output_writer_reports_a_closed_reader():
    def broken(line):
        raise BrokenPipeError("editor gone")
    out = player.OutputWriter(broken)
    out.state({"left": [0] * 7})
    out.close(2.0)
    with pytest.raises(player.Abort, match="state output closed"):
        out.state({"left": [0] * 7})
    out.say("never raises")


# ── M1: one commanding player at a time (flock on config.ARM_SDK_LOCK) ─────────────────────────

def test_arm_lock_is_exclusive(tmp_path):
    path = str(tmp_path / "arm.lock")
    fd = player.acquire_arm_lock(path)
    try:
        with pytest.raises(player.Abort, match=rf"pid {os.getpid()}.*locked"):
            player.acquire_arm_lock(path)                  # second fd, same process: refused
        import subprocess
        import sys
        code = ("import sys\nfrom g1 import player\n"
                "try:\n    player.acquire_arm_lock(sys.argv[1])\nexcept player.Abort as e:\n"
                "    print(e); sys.exit(3)\n")
        r = subprocess.run([sys.executable, "-c", code, path], cwd=config.ROOT, capture_output=True, text=True)
        assert r.returncode == 3 and "another player" in r.stdout
    finally:
        os.close(fd)
    os.close(player.acquire_arm_lock(path))               # free again once the holder is gone


def test_second_player_refuses_before_anything_is_sent(monkeypatch, tmp_path, seq):
    path = str(tmp_path / "arm.lock")
    monkeypatch.setattr(config, "ARM_SDK_LOCK", path)
    monkeypatch.setattr(player, "arm_server_active", lambda: False)
    built = []
    monkeypatch.setattr(player, "RobotIO", lambda *a, **k: built.append(1) or (_ for _ in ()).throw(Boom()))
    fd = player.acquire_arm_lock(path)                     # "the other player"
    try:
        assert player.main([EXAMPLE, "--yes"]) == 2
        assert built == []                                 # refused before DDS was touched
        clock = Clock()                                    # a dry run sends nothing: no lock needed
        io = FakeIO(clock, _measured(seq, offset=0.0))
        monkeypatch.setattr(player, "RobotIO", lambda *a, **k: io)
        assert player.main([EXAMPLE, "--dry-run"]) == 0 and io.writes == []
    finally:
        os.close(fd)


def test_player_releases_the_lock_when_it_ends(monkeypatch, tmp_path):
    path = str(tmp_path / "arm.lock")
    monkeypatch.setattr(config, "ARM_SDK_LOCK", path)
    monkeypatch.setattr(player, "arm_server_active", lambda: True)   # stops right after taking the lock
    assert player.main([EXAMPLE, "--yes"]) == 2
    os.close(player.acquire_arm_lock(path))


def test_a_thumb_first_step_sends_thumb_first_hand_values(seq):
    """A step marked thumb_first: the player sends negative hand values for that hand (hands.angles_for: thumb
    first, then bend); the other hand and other steps stay plain."""
    class FakeHands:
        def __init__(self):
            self.sent = []

        def set(self, left, right):
            self.sent.append((left, right))
    s = copy.deepcopy(seq)
    st = s["steps"][0]
    st["hand_start"], st["hand_end"] = {"left": 1.0, "right": 1.0}, {"left": 1.0, "right": 0.0}
    st["thumb_first"] = ["right"]
    clock = Clock()
    io = FakeIO(clock, _measured(s))
    h = FakeHands()
    p = player.Player(io, hands=h, now=clock.now, sleep=clock.sleep, log=lambda *_: None)
    p.ramp_in(_measured(s))
    p.play_step(st)
    rights = [r for _, r in h.sent]
    assert all(r <= 0 for r in rights) and rights[-1] == pytest.approx(0.0)
    assert all(left == 1.0 for left, _ in h.sent)
