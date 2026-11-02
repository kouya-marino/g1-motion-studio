"""Sequence format: round trip, broken files rejected with clear errors, safety checks."""
import copy
import json

import numpy as np
import pytest

from core import config
from core import g1_core as gc
from core import sequence as sq

REST = {s: np.array(config.Q_REST[s]) for s in config.SIDES}
HOME = {s: np.zeros(7) for s in config.SIDES}
OPEN = {s: 1.0 for s in config.SIDES}


def _example():
    n = gc.n_samples(1.0)
    raise_ = sq.make_step("raise", "joint", 1.0,
                          {s: gc.joint_traj(HOME[s], REST[s], n) for s in config.SIDES}, OPEN, OPEN)
    hold = sq.make_step("hold", "joint", 0.5,
                        {s: gc.joint_traj(REST[s], REST[s], gc.n_samples(0.5)) for s in config.SIDES},
                        OPEN, {"left": 1.0, "right": 0.0})
    return sq.new_sequence(HOME, [raise_, hold])


def test_round_trip(tmp_path):
    seq = _example()
    path = str(tmp_path / "ex.json")
    sq.save(seq, path)
    back = sq.load(path)
    assert back["steps"][1]["hand_end"]["right"] == 0.0
    assert np.allclose(back["steps"][0]["traj"]["right"][-1], REST["right"], atol=1e-5)
    assert len(back["steps"][0]["traj"]["left"]) == gc.n_samples(1.0)


def _broken(mutate):
    seq = copy.deepcopy(_example())
    mutate(seq)
    return seq


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s.update(version=2), "unsupported version"),
    (lambda s: s.update(steps=[]), "no steps"),
    (lambda s: s["steps"][0].update(type="spline"), "type must be"),
    (lambda s: s["steps"][0].update(duration=0), "duration must be"),
    (lambda s: s["steps"][0]["traj"]["left"].pop(), "different sample counts"),
    (lambda s: s["steps"][0]["traj"]["right"][3].pop(), "expected 7 joint values"),
    (lambda s: s["steps"][1]["hand_end"].update(right=1.5), "between 0 (closed) and 1 (open)"),
    (lambda s: s["steps"][1]["traj"]["right"][0].__setitem__(0, 0.9), "does not start where"),
    (lambda s: s["steps"][0].update(type="line"), "needs arm"),
])
def test_broken_sequences_are_rejected(mutate, message):
    with pytest.raises(sq.SequenceError, match=message.replace("(", r"\(").replace(")", r"\)")):
        sq.validate_sequence(_broken(mutate))


def test_bad_json_file(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(sq.SequenceError, match="not valid JSON"):
        sq.validate_sequence(str(p))


def test_too_fast_step_is_reported():
    seq = _example()
    seq["steps"][0]["duration"] = 0.05        # 1.05 rad of elbow in 50 ms
    problems = sq.safety_problems(seq)
    assert any("too fast" in p for p in problems)


def test_saved_values_are_rounded(tmp_path):
    path = tmp_path / "r.json"
    sq.save(_example(), str(path))
    data = json.loads(path.read_text())
    v = data["steps"][0]["traj"]["left"][7][1]
    assert round(v, 5) == v


@pytest.mark.parametrize("timeline", [
    [],
    {"lanes": []},
    {"lanes": {"right": []}},
    {"lanes": {"right": [], "left": {}}},
    {"lanes": {"right": ["x"], "left": []}},
])
def test_timeline_key_shape(timeline):
    seq = _example()
    seq["timeline"] = timeline
    with pytest.raises(sq.SequenceError, match="timeline"):
        sq.validate_sequence(seq)
    seq["timeline"] = {"lanes": {"right": [{"id": "a"}], "left": []}}
    sq.validate_sequence(seq)                       # right shape: fine
    del seq["timeline"]
    sq.validate_sequence(seq)                       # files without it still validate


# ── M2: URDF joint limits ───────────────────────────────────────────────────────────────────────

def test_joint_beyond_its_limit_is_reported_with_step_arm_and_joint():
    seq = _example()
    lo, hi = sq.arm_limits()["right"]
    for q in seq["steps"][1]["traj"]["right"]:                 # the hold step: elbow past its upper limit
        q[3] = float(hi[3] + 0.1)
    problems = sq.safety_problems(seq)
    assert len(problems) == 1
    assert "step 2 (hold)" in problems[0] and "right elbow" in problems[0] and "joint limits" in problems[0]


def test_limit_tolerance():
    seq = _example()
    _, hi = sq.arm_limits()["left"]
    for st in seq["steps"]:
        st["traj"]["left"][-1][0] = float(hi[0] + config.JOINT_LIMIT_TOL / 2)   # rounding: allowed
    assert sq.limit_problems(seq) == []                         # (the jump there is a speed problem)
    seq["steps"][0]["traj"]["left"][-1][0] = float(hi[0] + 2 * config.JOINT_LIMIT_TOL)
    assert any("left shoulder_pitch" in p for p in sq.limit_problems(seq))


def test_hand_edited_old_file_beyond_the_limits_is_refused(tmp_path):
    """An old or hand-edited file passes the format checks; the player's preflight still refuses it."""
    from core import collision
    from g1 import player
    seq = _example()
    lo, _ = sq.arm_limits()["left"]
    seq["steps"][0]["traj"]["left"][5][1] = float(lo[1] - 0.3)   # shoulder roll into the body, mid-step
    seq.pop("created")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(seq))
    loaded = sq.validate_sequence(str(path))                    # still a valid file
    with pytest.raises(player.Abort, match="left shoulder_roll.*outside its joint limits"):
        player.preflight(loaded, collision.CollisionChecker())


def test_shipped_sequences_are_within_the_limits():
    import glob
    import os
    for path in glob.glob(os.path.join(config.ROOT, "sequences", "*.json")):
        assert sq.limit_problems(sq.validate_sequence(path)) == [], path
