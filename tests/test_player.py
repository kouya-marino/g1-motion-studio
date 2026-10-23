"""player.py with a fake robot and a virtual clock: weight ramps, release on abort, speed limits,
start offset, lowstate timeout, tracking error, arm-server interlock, dry run sends nothing."""
import copy
import os

import numpy as np
import pytest

import collision
import config
import player
import sequence as sq

EXAMPLE = os.path.join(config.HERE, "sequences", "example_pick.json")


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
    import g1_core as gc
    import pinocchio as pin
    a = gc.G1Arms()["right"]
    q_in, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest, position_only=True)
    bad = player.transition_problems(seq, {"left": np.array(config.HOME["left"]), "right": q_in}, cc)
    assert bad and any("collision" in p or "within" in p for p in bad)


def test_robot_io_holds_the_waist():
    """Regression (2026-10-22, G1 almost fell): every arm_sdk frame must hold the waist with
    stiffness at its measured angles, not leave the waist slots at kp = 0."""
    from types import SimpleNamespace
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
