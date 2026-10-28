"""Export for grasp: the arm server's checks, the approach end-pose rule, overwrite, atomic write,
metadata, output directory. Synthetic sequences shaped like G1's bottle approaches; no robot."""
import copy
import json
import os

import numpy as np
import pinocchio as pin
import pytest

import collision
import config
import editor
import g1_core as gc
import grasp_export as gx
import sequence as sq

HOME = {s: np.array(config.HOME[s]) for s in config.SIDES}
# pre-grasp and approach end poses of G1's recorded bottle approaches (2026-10-28)
PRE = {"right": [1.00896, -0.39064, -0.57994, 0.0392, 1.0054, -0.54387, 0.99776],
       "left": [0.86826, 0.3675, 0.67772, 0.20496, -0.94847, -0.73473, -1.25413]}
END = {"right": [0.17464, -0.23523, 0.11564, -0.48406, 0.22327, 0.27864, -0.1711],
       "left": [0.18871, 0.20988, -0.04021, -0.3874, 0.01439, 0.1023, -0.09923]}
OPEN = {s: 1.0 for s in config.SIDES}


@pytest.fixture(scope="module")
def arms():
    return gc.G1Arms()


@pytest.fixture(scope="module")
def cc():
    return collision.CollisionChecker()


@pytest.fixture
def out(tmp_path, monkeypatch):
    d = tmp_path / "grasp_sequences"
    monkeypatch.setenv("GRASP_SEQUENCE_DIR", str(d))
    return d


def _move(name, side, q0, q1, duration, hand_end=None):
    """One-arm joint step: `side` from q0 to q1, the other arm holds at home."""
    n = gc.n_samples(duration)
    traj = {s: gc.joint_traj(HOME[s], HOME[s], n) for s in config.SIDES}
    traj[side] = gc.joint_traj(q0, q1, n)
    return sq.make_step(name, "joint", duration, traj, OPEN, hand_end or OPEN, arm=side)


def approach(side, end=None, hand_end=None):
    end = END[side] if end is None else end
    seq = sq.new_sequence(HOME, [_move("pre-grasp", side, HOME[side], PRE[side], 1.0),
                                 _move("approach", side, PRE[side], end, 1.0, hand_end)])
    seq["timeline"] = {"lanes": {"left": [], "right": []}}
    return seq


def export(seq, side="right", role="approach", obj="bottle", arms=None, cc=None, **kw):
    return gx.export(seq, obj, side, role, arms=arms, checker=cc, **kw)


def problems(seq, arms, cc, side="right", role="approach", obj="bottle"):
    return gx.check(seq, obj, side, role, arms, cc)[0]


# ── good exports ──

@pytest.mark.parametrize("side", ["right", "left"])
def test_good_approach_exports(side, out, arms, cc):
    seq = approach(side)
    path, tcp = gx.export_details(seq, "bottle", side, "approach", source="bottle_approach_v1",
                                  arms=arms, checker=cc)
    assert path == str(out / f"bottle_{side}_approach.json")
    data = json.loads(open(path).read())
    assert (data["object"], data["side"], data["role"], data["source"]) == ("bottle", side, "approach",
                                                                            "bottle_approach_v1")
    assert data["exported"][:4].isdigit() and "T" in data["exported"]
    assert data["steps"] == seq["steps"] and data["home"] == seq["home"] and data["timeline"] == seq["timeline"]
    sq.validate_sequence(data)                                 # still an ordinary sequence
    assert gx.server_problems(data, "bottle", side, "approach", arms) == []
    # the recorded approaches end ~0.28 m in front, 0.16 m to the side, 0.14 m up
    assert tcp[0] == pytest.approx(0.28, abs=0.01)
    assert tcp[1] == pytest.approx(-0.16 if side == "right" else 0.16, abs=0.01)


def test_carry_with_closed_hand_exports(out, arms, cc):
    seq = sq.new_sequence(HOME, [_move("carry", "right", HOME["right"], PRE["right"], 1.5,
                                       {"left": 1.0, "right": 0.0})])
    path = export(seq, role="carry", obj="chips", arms=arms, cc=cc)
    assert os.path.basename(path) == "chips_right_carry.json"
    assert json.loads(open(path).read())["source"] is None


def test_input_is_not_mutated(out, arms, cc):
    seq = approach("right")
    before = copy.deepcopy(seq)
    export(seq, arms=arms, cc=cc)
    assert seq == before
    with pytest.raises(gx.GraspExportError):
        export(seq, side="left", arms=arms, cc=cc)              # refused: wrong arm
    assert seq == before


# ── each failing rule ──

def _bad_version(s):
    s["version"] = 2


def _bad_rate(s):
    s["rate"] = 0


def _bad_shape(s):
    s["steps"][0]["traj"]["right"][3] = s["steps"][0]["traj"]["right"][3][:6]


def _no_steps(s):
    s["steps"] = []


def _limit(s):
    for q in s["steps"][1]["traj"]["right"][-3:]:
        q[3] = 2.2                                             # elbow upper limit 2.094


def _too_fast(s):
    s["rate"] = 500                                            # 10x faster than recorded


def _gap(s):
    for q in s["steps"][1]["traj"]["right"]:
        q[0] += 0.1


def _other_arm(s):
    t = s["steps"][1]["traj"]["left"]
    for k, q in enumerate(t):
        q[0] += 0.05 * k / (len(t) - 1)                        # drifts away slowly, joins step 1


def _hand_closed(s):
    s["steps"][-1]["hand_end"]["right"] = 0.5


@pytest.mark.parametrize("mutate, message", [
    (_bad_version, "unknown version 2"),
    (_bad_rate, "bad rate 0"),
    (_bad_shape, "step 1: right trajectory is not N x 7"),
    (_no_steps, "no steps"),
    (_limit, "joint(s) outside their limits"),
    (_too_fast, "too fast"),
    (_gap, "do not join"),
    (_other_arm, "the left arm moves"),
    (_hand_closed, "the right hand must be open at the end of the approach"),
])
def test_each_rule_refuses(mutate, message, out, arms, cc):
    seq = approach("right")
    mutate(seq)
    with pytest.raises(gx.GraspExportError) as e:
        export(seq, arms=arms, cc=cc)
    assert any(message in p for p in e.value.problems), e.value.problems
    assert not os.path.exists(out / "bottle_right_approach.json")


def test_all_problems_are_listed(out, arms, cc):
    seq = approach("right")
    _other_arm(seq)
    _hand_closed(seq)
    with pytest.raises(gx.GraspExportError) as e:
        export(seq, arms=arms, cc=cc)
    assert len(e.value.problems) == 2


def test_metadata_must_match(arms, cc):
    seq = approach("right")
    seq.update(object="chips", side="left", role="carry")
    ps = problems(seq, arms, cc)
    assert {"exported as object='chips', needed 'bottle'", "exported as side='left', needed 'right'",
            "exported as role='carry', needed 'approach'"} <= set(ps)


def test_wrong_side_for_the_arm(arms, cc):
    """A right approach exported as left: the moving arm is the wrong one."""
    ps = problems(approach("right"), arms, cc, side="left")
    assert any("the right arm moves" in p for p in ps)
    assert any("the left hand ends" in p and "must end in front of G1" in p for p in ps)   # left at home


def test_approach_must_end_in_front(arms, cc):
    seq = sq.new_sequence(HOME, [_move("back home", "right", PRE["right"], HOME["right"], 1.0)])
    ps, tcp = gx.check(seq, "bottle", "right", "approach", arms, cc)
    assert tcp[0] < gx.APPROACH_MIN_X
    assert any("an approach must end in front of G1" in p for p in ps)
    # a carry may end anywhere
    assert gx.check(seq, "bottle", "right", "carry", arms, cc)[0] == []


def test_right_approach_must_not_cross_to_the_left(arms, cc):
    a = arms["right"]
    rot = a.fk(np.array(END["right"])).rotation
    q, ok = a.solve(pin.SE3(rot, np.array([0.30, 0.12, 0.14])), np.array(END["right"]))
    assert ok
    ps, tcp = gx.check(approach("right", end=q), "bottle", "right", "approach", arms, cc)
    assert tcp[1] > gx.SIDE_MARGIN
    assert any("the right hand ends on G1's left" in p for p in ps)


def test_end_pose_rule():
    assert gx.end_pose_problems([0.3, 0.05, 0.1], "right") == []
    assert gx.end_pose_problems([0.3, -0.05, 0.1], "left") == []
    assert gx.end_pose_problems([0.3, 0.06, 0.1], "right")
    assert gx.end_pose_problems([0.3, -0.06, 0.1], "left")
    assert gx.end_pose_problems([0.09, -0.2, 0.1], "right")


def test_collision_is_refused(arms, cc):
    a = arms["right"]
    q, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest, position_only=True)
    seq = sq.new_sequence(HOME, [_move("into chest", "right", HOME["right"], q, 3.0)])
    assert any("collision" in p for p in problems(seq, arms, cc, role="carry"))


def test_unknown_names():
    with pytest.raises(ValueError, match="unknown grasp sequence"):
        gx.file_name("cup", "right", "approach")
    with pytest.raises(ValueError):
        gx.file_name("bottle", "both", "approach")
    assert gx.file_name("chips", "left", "carry") == "chips_left_carry"


# ── files ──

def test_overwrite_is_refused_unless_asked(out, arms, cc):
    path = export(approach("right"), arms=arms, cc=cc, source="first")
    with pytest.raises(gx.GraspExportError, match="already exists"):
        export(approach("right"), arms=arms, cc=cc, source="second")
    assert json.loads(open(path).read())["source"] == "first"
    export(approach("right"), arms=arms, cc=cc, source="second", overwrite=True)
    assert json.loads(open(path).read())["source"] == "second"


def test_write_is_atomic_in_the_same_directory(out, arms, cc, monkeypatch):
    moves = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (moves.append((a, b)), real(a, b)))
    path = export(approach("right"), arms=arms, cc=cc)
    (src, dst), = moves
    assert dst == path and os.path.dirname(src) == os.path.dirname(path) and src != path
    assert sorted(os.listdir(out)) == ["bottle_right_approach.json"]     # no temporary file left


def test_failed_write_leaves_nothing(out, arms, cc, monkeypatch):
    def boom(a, b):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        export(approach("right"), arms=arms, cc=cc)
    assert os.listdir(out) == []


def test_dest_dir_argument(tmp_path, arms, cc):
    path = export(approach("left"), side="left", arms=arms, cc=cc, dest_dir=str(tmp_path / "x"))
    assert path == str(tmp_path / "x" / "bottle_left_approach.json")


def test_directory_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GRASP_SEQUENCE_DIR", str(tmp_path / "override"))
    monkeypatch.setenv("G1_STACK", str(tmp_path / "stack"))
    assert gx.grasp_dir() == str(tmp_path / "override")
    monkeypatch.delenv("GRASP_SEQUENCE_DIR")
    assert gx.grasp_dir() == str(tmp_path / "stack" / "assets" / "grasp_sequences")
    monkeypatch.delenv("G1_STACK")
    assert gx.grasp_dir() == os.path.normpath(os.path.join(config.HERE, "..", "..", "assets", "grasp_sequences"))


# ── editor (Studio, no GUI) ──

def test_studio_exports_the_current_sequence(out, arms, cc, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path / "seqs"))
    st = editor.Studio(arms, cc)
    with pytest.raises(editor.StepError, match="nothing to save"):
        st.export_grasp("bottle", "right", "approach")
    st.add_move("right", "joint", "pre-grasp", 1.0, OPEN, q_end={"right": np.array(PRE["right"])})
    st.add_move("right", "joint", "approach", 1.0, OPEN, q_end={"right": np.array(END["right"])})
    st.save("bottle_try")
    path, tcp = st.export_grasp("bottle", "right", "approach")
    data = json.loads(open(path).read())
    saved = json.loads(open(tmp_path / "seqs" / "bottle_try.json").read())
    assert data["source"] == "bottle_try" and data["steps"] == saved["steps"] and data["timeline"] == saved["timeline"]
    assert tcp[0] > gx.APPROACH_MIN_X and tcp[1] < 0
    with pytest.raises(gx.GraspExportError) as e:                # the right arm moves: not a left sequence
        st.export_grasp("bottle", "left", "approach")
    assert any("the right arm moves" in p for p in e.value.problems)
