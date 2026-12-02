"""tools/run_report.py end to end on logs from a fake robot that follows the command with a known delay:
the report finds the delay, the STOP and Wi-Fi timings, and the pick / user-study sheets."""
import json
import os
import sys

import numpy as np
import pytest

from core import config
from core import sequence as sq
from g1 import player
from g1 import run_log as rl
from tests.test_player import Clock, FakeIO, _measured

sys.path.insert(0, os.path.join(config.ROOT, "tools"))
import run_report  # noqa: E402

PICK = os.path.join(config.ROOT, "sequences", "bottle_right_approach.json")
DELAY_TICKS = 10                                        # 40 ms at 250 Hz


SAG = 0.05                                              # rad, a constant offset like gravity sag


class LaggingIO(FakeIO):
    """Measured = the command from DELAY_TICKS writes ago (+ `offset` on every joint)."""

    def __init__(self, clock, q0, offset=0.0):
        super().__init__(clock, q0)
        self.offset = offset
        self.hist = [{s: np.array(q0[s]) for s in config.SIDES}] * (DELAY_TICKS + 1)

    def write(self, q, weight):
        super().write(q, weight)
        self.hist.append({s: np.array(q[s]) for s in config.SIDES})
        self.q = {s: self.hist[-1 - DELAY_TICKS][s] + self.offset for s in config.SIDES}


def make_run(folder, path, speed=1.0, stop_at=None, sag=0.0):
    seq = sq.validate_sequence(path)
    clock = Clock()
    io = LaggingIO(clock, _measured(seq, offset=0.0), offset=sag)
    log = rl.RunLog(str(folder), now=clock.now)
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None, speed=speed, run_log=log)
    if stop_at is not None:
        real = p._tick

        def tick(deadline, *a, **k):
            if clock.t >= stop_at:
                raise KeyboardInterrupt
            return real(deadline, *a, **k)
        p._tick = tick
    try:
        p.run(seq, _measured(seq, offset=0.0))
    except KeyboardInterrupt:
        clock.t += 0.002                                # the signal handler runs a moment later
        log.event("sigint")
    finally:
        p.release()
    with open(path) as f:
        text = f.read()
    saved = log.save(sequence_file=os.path.basename(path), sequence=text, speed=speed, exit_code=0)
    os.rename(saved, os.path.join(str(folder), f"run_{len(os.listdir(str(folder)))}_{speed}.npz"))
    return log


def add_agent_events(folder, log, kind):
    """Agent rows on the same wall clock as the player's log, just before its SIGINT."""
    sig = next(t for t, n, _ in log.events if n == "sigint")
    w = sig - log.meta["t0"] + log.meta["wall0"]
    rows = ([{"wall": w - 0.010, "event": "stop_request", "job": 1}] if kind == "stop" else
            [{"wall": w - 0.010, "event": "heartbeat_lost", "job": 1, "last_heartbeat_wall": w - 1.040,
              "hb_age_s": 1.03}])
    rows.append({"wall": w - 0.008, "event": "sigint_sent", "job": 1, "ok": True})
    with open(os.path.join(str(folder), "agent_events.jsonl"), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def planned_pick(folder):
    """A pick as Plan pick makes it: the approach ends at the target, then a step closes the right hand there."""
    from core import g1_core as gc
    with open(PICK) as f:
        d = json.load(f)
    last = d["steps"][-1]
    q_end = last["traj"]["right"][-1]
    d["scene"]["target"]["position"] = [float(v) for v in gc.ArmKinematics("right").fk(np.array(q_end)).translation]
    close = json.loads(json.dumps(last))
    close["name"], close["duration"] = "grasp (R)", 1.0
    close["traj"] = {s: [last["traj"][s][-1]] * 51 for s in config.SIDES}
    close["hand_start"], close["hand_end"] = {"left": 1.0, "right": 1.0}, {"left": 1.0, "right": 0.0}
    d["steps"].append(close)
    path = os.path.join(str(folder), "planned_pick.json")
    with open(path, "w") as f:
        json.dump(d, f)
    return path


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    pick = planned_pick(tmp_path_factory.mktemp("seq"))
    make_run(d, pick, speed=1.0)
    make_run(d, pick, speed=0.25)
    add_agent_events(d, make_run(d, PICK, stop_at=config.WEIGHT_RAMP_S + 1.0), "stop")
    add_agent_events(d, make_run(d, PICK, stop_at=config.WEIGHT_RAMP_S + 1.2), "wifi")
    runs = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    (d / "picks.csv").write_text("trial,run_file,object,side,palm_offset_cm,grasped,notes\n"
                                 f"1,{runs[0]},bottle,right,1.5,y,\n2,{runs[1]},bottle,right,2.5,n,slipped\n")
    (d / "user_study.csv").write_text("participant,method,task,time_s,success\n"
                                      "P1,editor,wave,95,y\nP1,arrays,wave,610,y\nP2,editor,wave,120,y\n")
    out = d / "report"
    assert run_report.main([str(d), "--picks", str(d / "picks.csv"), "--study", str(d / "user_study.csv"),
                            "--out", str(out)]) == 0
    return json.loads((out / "report.json").read_text()), out


def test_tracking_finds_the_delay(report):
    rep, _ = report
    for speed in ("1.0", "0.25"):
        t = rep["tracking_by_speed"][speed]
        assert t["lag_ms"]["median"] == pytest.approx(1000 * DELAY_TICKS / config.CONTROL_HZ, abs=4.1)
        assert t["moving_rms_after_lag_deg"]["median"] < 0.05 < t["moving_rms_deg"]["median"]
        assert t["steady_offset_deg"]["median"] < 0.05


def test_a_steady_offset_does_not_look_like_lag(tmp_path):
    """Gravity sag: measured = command 40 ms late + 0.05 rad. The lag stays 40 ms and the offset is reported."""
    make_run(tmp_path, planned_pick(tmp_path), speed=0.25, sag=SAG)
    run = run_report.rl.load(str(next(tmp_path.glob("run_*.npz"))))
    t = run_report.tracking(run)
    assert t["lag_ms"] == pytest.approx(1000 * DELAY_TICKS / config.CONTROL_HZ, abs=4.1) and not t["lag_at_limit"]
    assert t["steady_offset_deg"] == pytest.approx(np.degrees(SAG), abs=0.05)


def test_stop_and_wifi_timing(report):
    rep, _ = report
    stop, wifi = rep["stop_timing"]["STOP"], rep["stop_timing"]["Wi-Fi"]
    assert stop["agent_to_player_sigint_ms"]["median"] == pytest.approx(10, abs=1)
    assert stop["release_start_to_weight_0_s"]["median"] == pytest.approx(config.RELEASE_RAMP_S, abs=0.01)
    assert wifi["last_heartbeat_to_detect_ms"]["median"] == pytest.approx(1030, abs=1)
    assert wifi["total_to_weight_0_s"]["median"] == pytest.approx(1.040 + config.RELEASE_RAMP_S, abs=0.01)


def test_picks_and_study(report):
    rep, out = report
    assert rep["picks"]["trials"] == 2 and rep["picks"]["grasped"] == 1
    assert rep["picks"]["hand_offset_cm"]["mean"] == 2.0
    assert rep["picks"]["palm_vs_plan_cm"]["n"] == 2
    assert rep["picks"]["palm_vs_plan_cm"]["max"] < 1.0                   # the palm held where it was planned
    first = next(iter(rep["runs"].values()))["pick"]
    assert first["plan_vs_target_cm"] < 0.01 and first["arm"] == "right"
    assert rep["user_study"]["editor"]["time_s"]["n"] == 2 and rep["user_study"]["arrays"]["done"] == 1
    assert (out / "report.md").exists() and list(out.glob("tracking_*.png"))


def test_a_joint_offset_moves_the_palm_off_the_plan(tmp_path):
    """A robot whose joints all sit 0.05 rad off their command: the palm while the hand closes is off the plan."""
    make_run(tmp_path, planned_pick(tmp_path), speed=0.25, sag=SAG)
    run = run_report.rl.load(str(next(tmp_path.glob("run_*.npz"))))
    p = run_report.palm_at_grasp(run)
    assert p["palm_vs_plan_cm"] > 1.0
    assert abs(p["palm_vs_plan_cm"] - sum(v * v for v in p["palm_vs_plan_xyz_cm"]) ** 0.5) < 0.02


def test_a_slow_run_has_no_lag(tmp_path):
    """retest_2_small moves one joint by 11 deg in 12 s at speed 0.25: too slow for a lag."""
    make_run(tmp_path, os.path.join(config.ROOT, "sequences", "retest_2_small.json"), speed=0.25)
    run = run_report.rl.load(str(next(tmp_path.glob("run_*.npz"))))
    t = run_report.tracking(run)
    assert t["lag_ms"] is None and t["lag_note"] == "too slow to measure"
    assert t["steady_offset_deg"] is not None


def test_the_thumb_turning_at_the_pre_grasp_is_not_the_grasp():
    """Thumb first: the pre-grasp lowers the hand value to INSPIRE_THUMB_FIRST (only the thumb turns, fingers open);
    the grasp moment is the step that closes the fingers."""
    split = config.INSPIRE_THUMB_FIRST

    def step(name, h0, h1, thumb):
        return {"name": name, "arm": "right", "hand_start": {"left": 1.0, "right": h0},
                "hand_end": {"left": 1.0, "right": h1}, **({"thumb_first": ["right"]} if thumb else {})}
    seq = {"steps": [step("0.0–1.5 s: above table (R)", 1.0, 1.0, False),
                     step("1.5–3.0 s: pre-grasp (R)", 1.0, split, True),
                     step("3.0–5.0 s: approach (R)", split, split, True),
                     step("5.0–6.0 s: grasp (R)", split, 0.0, True)]}
    run = {"events": [(10.0 + k, "step", f"{k + 1} ...") for k in range(4)], "t": np.array([10.0, 20.0])}
    assert run_report.grasp_moment(run, seq) == (13.0, "right")
    seq["steps"][1]["thumb_first"] = []                     # an ordinary step closing to 0.5 does count
    assert run_report.grasp_moment(run, seq) == (11.0, "right")
