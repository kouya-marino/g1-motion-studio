"""Export for grasp: the arm server's checks, the role rules (approach / carry / serve / home), the
stage path checks, overwrite, atomic write, metadata, output directory. Synthetic sequences shaped like
The G1's bottle approaches and carries; no robot."""
import copy
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from core import collision
from core import config
from studio import editor
from core import g1_core as gc
from studio import grasp_export as gx
from core import scene as scn
from core import sequence as sq

HOME = {s: np.array(config.HOME[s]) for s in config.SIDES}
# pre-grasp and approach end poses of the G1's recorded bottle approaches (2026-10-28)
PRE = {"right": [1.00896, -0.39064, -0.57994, 0.0392, 1.0054, -0.54387, 0.99776],
       "left": [0.86826, 0.3675, 0.67772, 0.20496, -0.94847, -0.73473, -1.25413]}
END = {"right": [0.17464, -0.23523, 0.11564, -0.48406, 0.22327, 0.27864, -0.1711],
       "left": [0.18871, 0.20988, -0.04021, -0.3874, 0.01439, 0.1023, -0.09923]}
# carry end poses of the G1's recorded bottle carries (2026-10-28): hand ~0.23 m in front, raised
CARRY = {"right": [0.3777, -0.26359, 0.10511, -0.73683, 1.18743, 0.12902, 0.03212],
         "left": [0.36811, 0.25066, -0.07429, -0.67046, -1.28046, 0.12978, -0.15541]}
IDLE = {s: np.array(config.ARM_SERVER_IDLE[s]) for s in config.SIDES}
OPEN = {s: 1.0 for s in config.SIDES}
def closed(side):
    """Hands at the end of a pose: the side's hand closed (holding), the other open."""
    return {s: 0.0 if s == side else 1.0 for s in config.SIDES}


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
    seq = sq.new_sequence(HOME, [_move("carry", "right", HOME["right"], CARRY["right"], 2.0,
                                       closed("right"))])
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
    assert any("the left hand ends" in p and "must end in front of the G1" in p for p in ps)   # left at home


def test_approach_must_end_in_front(arms, cc):
    seq = sq.new_sequence(HOME, [_move("back home", "right", PRE["right"], HOME["right"], 1.0)])
    ps, tcp = gx.check(seq, "bottle", "right", "approach", arms, cc)
    assert tcp[0] < gx.APPROACH_MIN_X
    assert any("an approach must end in front of the G1" in p for p in ps)
    # so must a carry and a serve (only their end pose counts)
    for role in gx.POSE_ROLES:
        assert any(f"a {role} must end in front of the G1" in p
                   for p in gx.check(seq, "bottle", "right", role, arms, cc)[0])


def test_right_approach_must_not_cross_to_the_left(arms, cc):
    a = arms["right"]
    rot = a.fk(np.array(END["right"])).rotation
    q, ok = a.solve(pin.SE3(rot, np.array([0.30, 0.12, 0.14])), np.array(END["right"]))
    assert ok
    ps, tcp = gx.check(approach("right", end=q), "bottle", "right", "approach", arms, cc)
    assert tcp[1] > gx.SIDE_MARGIN
    assert any("the right hand ends on the G1's left" in p for p in ps)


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
    assert gx.file_name("bottle", "right", "serve") == "bottle_right_serve"
    with pytest.raises(ValueError):
        gx.file_name("bottle", "right", "release")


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
    with pytest.raises(gx.GraspExportError, match="G1_STACK"):
        gx.grasp_dir()                                # never guessed from where the repo sits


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


# ── roles: carry / serve poses, home ──

def pose(side, q_end, name="pose", hand_end=None):
    """A pose export: the arm moves from home to q_end (only the last frame counts)."""
    return sq.new_sequence(HOME, [_move(name, side, HOME[side], q_end, 2.0, hand_end or closed(side))])


def home(side, start=None, end=None):
    """A home: from `start` (default the G1's standing pose) back to the arm server's idle pose."""
    start = HOME[side] if start is None else start
    return sq.new_sequence(HOME, [_move("home", side, start, IDLE[side] if end is None else end, 2.0)])


LOW_TABLE = dict(height=0.70)    # m, top just below the pelvis origin: the synthetic approach clears it


def with_table(seq, **kw):
    seq["scene"] = scn.Scene({"table": scn.Table(**{**LOW_TABLE, **kw})}).to_json()
    return seq


def test_idle_matches_the_arm_server():
    """config.ARM_SERVER_IDLE is arm_positions.py IdlePosition: shoulder roll pi/8 * 1.1, mirrored."""
    assert config.ARM_SERVER_IDLE["right"][1] == pytest.approx(-1.57079632 / 4 * 1.1, abs=1e-5)
    assert np.allclose(np.array(config.ARM_SERVER_IDLE["left"]) * [1, -1, -1, 1, -1, 1, -1],
                       config.ARM_SERVER_IDLE["right"])


@pytest.mark.parametrize("role", ["carry", "serve"])
@pytest.mark.parametrize("side", ["right", "left"])
def test_pose_roles_export(role, side, out, arms, cc):
    r = gx.export_result(pose(side, CARRY[side]), "chips", side, role, arms=arms, checker=cc)
    assert r.path == str(out / f"chips_{side}_{role}.json")
    data = json.loads(open(r.path).read())
    assert (data["object"], data["side"], data["role"]) == ("chips", side, role)
    assert r.tcp[0] > gx.APPROACH_MIN_X


@pytest.mark.parametrize("role", ["carry", "serve"])
def test_pose_must_end_on_its_side(role, arms, cc):
    ps = problems(pose("left", CARRY["left"]), arms, cc, side="left", role=role)
    assert ps == []
    ps = problems(pose("right", CARRY["right"]), arms, cc, side="left", role=role)
    assert any(f"a left {role} must end" in p or "the right arm moves" in p for p in ps)


def test_pose_hand_may_be_closed_but_approach_not(arms, cc):
    seq = pose("right", END["right"])                          # closed hand, ends in front
    assert problems(seq, arms, cc, role="serve") == []
    assert any("hand must be open" in p for p in problems(seq, arms, cc, role="approach"))


@pytest.mark.parametrize("side", ["right", "left"])
def test_home_has_no_object(side, out, arms, cc):
    r = gx.export_result(home(side), "chips", side, "home", arms=arms, checker=cc, source="home_v1")
    assert r.path == str(out / f"{side}_home.json")
    data = json.loads(open(r.path).read())
    assert (data["object"], data["side"], data["role"], data["source"]) == (None, side, "home", "home_v1")
    sq.validate_sequence(data)
    assert gx.server_problems(data, None, side, "home", arms) == []
    # the object is ignored: the same file, also without one
    gx.export(home(side), None, side, "home", arms=arms, checker=cc, overwrite=True)
    assert sorted(os.listdir(out)) == [f"{side}_home.json"]


def test_home_must_end_at_idle(arms, cc):
    ps = problems(home("right", end=HOME["right"]), arms, cc, role="home")
    assert any("the right arm ends 0.21 rad from the arm server's idle pose: a home must end at idle" in p
               for p in ps), ps
    near = IDLE["right"] + [0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0]        # within 0.05 rad
    assert problems(home("right", end=near), arms, cc, role="home") == []
    # a home may end anywhere in front or behind: no end-pose rule
    assert gx.check(home("right"), None, "right", "home", arms, cc)[1][0] < gx.APPROACH_MIN_X


def test_approach_must_start_near_idle(arms, cc):
    seq = sq.new_sequence(HOME, [_move("from above", "right", PRE["right"], END["right"], 2.0)])
    ps = problems(seq, arms, cc)
    assert any("an approach must start near idle" in p for p in ps), ps
    assert problems(approach("right"), arms, cc) == []          # starts at home: 0.21 rad from idle
    assert problems(seq, arms, cc, role="serve") == []          # a pose may start anywhere


# ── stage paths ──

def test_joint_path_samples():
    qa, qb = np.zeros(14), np.r_[np.zeros(13), 0.5]
    t = gx.joint_path(qa, qb)
    q = np.hstack([t["left"], t["right"]])
    assert np.allclose(q[0], qa) and np.allclose(q[-1], qb)
    assert np.max(np.abs(np.diff(q, axis=0))) <= gx.PATH_STEP + 1e-12 and len(q) == 26
    assert len(gx.joint_path(qa, qa)["left"]) == 2


def test_missing_partners_are_not_checked(out, arms, cc):
    r = gx.export_result(home("right"), None, "right", "home", arms=arms, checker=cc)
    assert r.checked == []
    assert r.not_checked == [f"{o} {a} -> home ({o}_right_{a}.json not exported yet)"
                             for o in gx.OBJECTS for a in ("serve", "carry", "approach")]
    r = gx.export_result(pose("right", CARRY["right"]), "bottle", "right", "carry", arms=arms, checker=cc)
    assert r.checked == ["bottle carry -> home"]
    assert r.not_checked == ["bottle carry -> serve (bottle_right_serve.json not exported yet)"]


def test_stage_paths_clear(out, arms, cc):
    gx.export(pose("right", CARRY["right"]), "bottle", "right", "carry", arms=arms, checker=cc)
    gx.export(approach("right"), "bottle", "right", "approach", arms=arms, checker=cc)
    gx.export(pose("left", CARRY["left"]), "bottle", "left", "serve", arms=arms, checker=cc)   # other side
    r = gx.export_result(pose("right", END["right"]), "bottle", "right", "serve", arms=arms, checker=cc)
    assert r.checked == ["bottle carry -> serve"]
    assert r.not_checked == ["bottle serve -> home (right_home.json not exported yet)"]
    r = gx.export_result(home("right"), None, "right", "home", arms=arms, checker=cc)
    assert r.checked == ["bottle serve -> home", "bottle carry -> home", "bottle approach -> home"]
    assert len(r.not_checked) == 3 and all(x.startswith("chips ") for x in r.not_checked)


def test_stage_path_through_the_table_is_refused(out, arms, cc):
    """The approach ends above the table; the straight joint move down to the home's start (the G1's
    standing pose, hand below the top near the edge) sweeps the hand through the table top."""
    table = scn.Scene({"table": scn.Table(**LOW_TABLE)})
    with cc.using_scene(table):                                # both ends are clear of it
        assert cc.check({s: np.array(END[s]) if s == "right" else HOME[s] for s in config.SIDES}) is None
        assert cc.check(HOME) is None
    gx.export(with_table(approach("right")), "bottle", "right", "approach", arms=arms, checker=cc)
    for seq in (with_table(home("right")), home("right")):     # the approach's table counts as well
        with pytest.raises(gx.GraspExportError) as e:
            gx.export(seq, None, "right", "home", arms=arms, checker=cc)
        hits = [p for p in e.value.problems if p.startswith("bottle approach -> home: ")]
        assert len(hits) == 1 and "right hand" in hits[0] and "the table top (min 1 cm)" in hits[0], \
            e.value.problems
        assert hits[0].endswith("%") and " at " in hits[0]
        assert len(e.value.not_checked) == 5
        assert not os.path.exists(out / "right_home.json")
    # without any table the same move is clear
    gx.export(approach("right"), "bottle", "right", "approach", arms=arms, checker=cc, overwrite=True)
    r = gx.export_result(home("right"), None, "right", "home", arms=arms, checker=cc)
    assert r.checked == ["bottle approach -> home"]


def test_every_colliding_path_is_listed(out, arms, cc):
    for obj in gx.OBJECTS:
        gx.export(with_table(approach("right")), obj, "right", "approach", arms=arms, checker=cc)
    with pytest.raises(gx.GraspExportError) as e:
        gx.export(home("right", end=HOME["right"]), None, "right", "home", arms=arms, checker=cc)
    ps = e.value.problems
    assert [p.split(":")[0] for p in ps if "->" in p] == ["bottle approach -> home", "chips approach -> home"]
    assert any("a home must end at idle" in p for p in ps)       # with the other problems


def test_unreadable_partner_is_not_checked(out, arms, cc):
    out.mkdir()
    (out / "bottle_right_serve.json").write_text("{not json")
    r = gx.export_result(pose("right", CARRY["right"]), "bottle", "right", "carry", arms=arms, checker=cc)
    assert r.not_checked[0].startswith("bottle carry -> serve (bottle_right_serve.json unreadable: ")


def test_studio_exports_a_home(out, arms, cc, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path / "seqs"))
    st = editor.Studio(arms, cc)
    st.add_move("right", "joint", "home", 2.0, OPEN, q_end={"right": IDLE["right"]})
    r = st.export_grasp_result("bottle", "right", "home")
    assert r.path == str(out / "right_home.json") and json.loads(open(r.path).read())["object"] is None
    assert len(r.not_checked) == 6 and r.checked == []
