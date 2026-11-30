"""wholebody.py: keyframes, compile at 50 Hz, every check refusing an edit, undo/redo, save/load, and old
arm files untouched. No robot needed."""
import json
import os

import numpy as np
import pytest

from core import collision
from core import config
from studio import legs as lg
from core import scene as scn
from core import sequence as sq
from studio import wholebody as wb


@pytest.fixture(scope="module")
def checker():
    return wb.Checker()


@pytest.fixture
def studio(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WHOLEBODY_DIR", str(tmp_path / "wholebody"))
    return wb.WholeBodyStudio(checker)


def pose(checker, preset="Stand", **kw) -> wb.Pose:
    p = wb.Pose.standing()
    p.legs, ok = lg.preset_legs(checker.stance, preset)
    assert ok
    for k, v in kw.items():
        setattr(p, k, v)
    return p


FORWARD = {"left": np.array([-1.5, 0.2, 0, 0, 0, 0, 0]), "right": np.array([-1.5, -0.2, 0, 0, 0, 0, 0])}


def test_joint_order_is_the_motor_order():
    assert len(wb.JOINTS) == 29
    assert wb.JOINTS[0] == "left_hip_pitch_joint" and wb.JOINTS[11] == "right_ankle_roll_joint"
    assert wb.JOINTS[12:15] == ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    assert [wb.JOINTS.index(n) for n in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint")] == \
        [config.MOTOR_INDEX["left"][0], config.MOTOR_INDEX["right"][0]]
    assert list(range(12, 15)) == config.WAIST_MOTOR_INDEX


def test_presets_are_balanced(checker):
    for name in config.WB_PRESETS:
        c = checker.frame(pose(checker, name), scn.Scene.default())
        assert c.problem is None, name
        assert c.margin >= config.WB_MIN_COM_MARGIN
    assert checker.frame(pose(checker, "Deep squat"), None).height == pytest.approx(
        checker.stance.stand_height - config.WB_PRESETS["Deep squat"], abs=1e-3)


def test_compile_50hz_min_jerk(studio, checker):
    deep = pose(checker, "Deep squat")
    studio.add("down", 2.5, deep)
    studio.add("up", 2.5, wb.Pose.standing())
    c = studio.compiled
    assert c.n == 1 + 125 + 125 and c.total_time == pytest.approx(5.0)
    assert np.allclose(c.q[0], wb.Pose.standing().vector())
    assert np.allclose(c.q[125], deep.vector()) and np.allclose(c.q[-1], c.q[0])
    assert np.allclose(c.q[1] - c.q[0], 0, atol=1e-3)                  # min-jerk: starts slowly
    assert c.bounds == [(0, 125), (125, 250)]
    assert all(ch.problem is None for ch in c.checks)
    assert studio.time_of(studio.keyframes[0].id) == pytest.approx(2.5)
    s = c.summary()
    assert s["min_com_margin_m"] >= config.WB_MIN_COM_MARGIN and s["max_leg_speed"] <= config.WB_MAX_LEG_SPEED
    assert s["min_pelvis_height_m"] == pytest.approx(checker.stance.stand_height - 0.17, abs=2e-3)


def test_duration_rules(studio):
    with pytest.raises(wb.WholeBodyError, match="at least 0.5"):
        studio.add("x", 0.3, wb.Pose.standing())
    kf = studio.add("hold", 0.54, wb.Pose.standing())
    assert kf.duration == pytest.approx(0.5)


def test_speed_refusal(studio, checker):
    with pytest.raises(wb.WholeBodyError, match=r"legs too fast .* make it at least 2\.0 s"):
        studio.add("down", 1.0, pose(checker, "Deep squat"))
    assert studio.keyframes == []                                       # all or nothing
    studio.add("down", 2.0, pose(checker, "Deep squat"))                # the suggested duration passes
    p = pose(checker, "Deep squat")
    p.arms = {"left": np.array(config.HOME["left"]), "right": np.array([-1.2, -0.3, 0, 0.3, 0, 0, 0])}
    with pytest.raises(wb.WholeBodyError, match="arms too fast"):
        studio.add("wave", 0.5, p)
    p2 = pose(checker, "Deep squat")
    p2.waist = np.array([0.8, 0.0, 0.0])
    with pytest.raises(wb.WholeBodyError, match="waist too fast"):
        studio.add("turn", 0.5, p2)


def test_com_refusal(studio, checker):
    lean = pose(checker, "Deep squat", waist=np.array([0.0, 0.0, 0.3]), arms=FORWARD)
    c = checker.frame(lean, None)
    assert c.margin < 0 and "OUTSIDE the feet" in c.problem
    with pytest.raises(wb.WholeBodyError, match="centre of mass"):
        studio.add("lean", 5.0, lean)
    # inside the feet but closer than 2 cm is refused too
    near = pose(checker, "Stand", waist=np.array([0.0, 0.0, 0.3]), arms=FORWARD)
    c = checker.frame(near, None)
    assert 0 < c.margin < config.WB_MIN_COM_MARGIN and "needs 2 cm inside" in c.problem


def test_feet_refusal(studio, checker):
    p = wb.Pose.standing()
    p.legs["left"][3] += 0.3                                           # one knee, foot not re-solved
    with pytest.raises(wb.WholeBodyError, match="left (sole tilted|foot moved)"):
        studio.add("knee", 3.0, p)
    # the same knee with "keep feet flat" passes
    p.legs, ok = checker.stance.keep_flat(lg.standing_legs(), "left", 3, lg.standing_legs()["left"][3] + 0.3)
    assert ok
    studio.add("knee", 3.0, p)


def test_joint_limit_refusal(checker):
    p = wb.Pose.standing()
    p.waist = np.array([0.0, 0.6, 0.0])                                # waist roll limit 0.52
    assert "waist roll at +0.60 rad is outside its limits" in checker.frame(p, None).problem


def test_leg_self_collision(checker):
    """Legs vs legs: the hip links of the two legs meet when both hips roll inward."""
    legs = lg.standing_legs()
    legs["left"][1], legs["right"][1] = -0.3, 0.3
    hit = checker.cc.check({s: np.array(config.HOME[s]) for s in config.SIDES}, legs=legs)
    assert hit and "hip" in hit and "left" in hit and "right" in hit
    arm_only = collision.CollisionChecker.__new__(collision.CollisionChecker)   # the arm editor's checker
    arm_only.whole_body = False
    with pytest.raises(ValueError, match="whole_body"):
        arm_only.check({}, legs=legs)


def test_floor_check(checker):
    """Every part but the feet stays above the floor: the shins end a few cm above it."""
    p = pose(checker, "Deep squat")
    fit = checker.stance.fit(p.legs)
    checker.cc.check(p.arms, hands=p.hands, legs=p.legs, waist=p.waist)
    assert checker.cc.floor_hit(fit.pelvis) is None
    hit = checker.cc.floor_hit(fit.pelvis, margin=0.10)
    assert hit and "above the floor (min 10 cm)" in hit


def test_table_is_fixed_on_the_floor(studio, checker):
    """A low table: standing, the hips touch it; in the deep squat the body is under its top. The table is
    checked from the floor of the soles, so lowering the pelvis moves the body, not the table."""
    low = scn.Scene({"table": scn.Table(height=0.62, edge_x=0.10)})
    assert "table top" in checker.frame(wb.Pose.standing(), low).problem
    assert checker.frame(pose(checker, "Deep squat"), low).problem is None
    assert checker.frame(wb.Pose.standing(), scn.Scene({"table": scn.Table(height=0.62, edge_x=0.10,
                                                                           enabled=False)})).problem is None
    studio.add("down", 2.5, pose(checker, "Deep squat"))
    problem = studio.set_scene(low)                                    # the start pose now fails
    assert problem and "start pose" in problem
    with pytest.raises(wb.WholeBodyError, match="not saved"):
        studio.save("x")
    assert studio.set_scene(scn.Scene.default()) is None


def test_edit_reorder_delete_undo_redo(studio, checker):
    a = studio.add("a", 2.5, pose(checker, "Half squat"))
    b = studio.add("b", 2.5, pose(checker, "Deep squat"))
    c = studio.add("c", 2.5, wb.Pose.standing())
    studio.update(b.id, name="deep", duration=3.0)
    assert [k.name for k in studio.keyframes] == ["a", "deep", "c"] and studio.keyframes[1].duration == 3.0
    studio.move(c.id, -1)
    assert [k.name for k in studio.keyframes] == ["a", "c", "deep"]
    with pytest.raises(wb.WholeBodyError, match="already first"):
        studio.move(a.id, -1)
    studio.delete(a.id)
    assert [k.name for k in studio.keyframes] == ["c", "deep"]
    assert studio.undo() and [k.name for k in studio.keyframes] == ["a", "c", "deep"]
    assert studio.undo() and [k.name for k in studio.keyframes] == ["a", "deep", "c"]
    assert studio.redo() and [k.name for k in studio.keyframes] == ["a", "c", "deep"]
    assert studio.compiled.n == 1 + 125 + 125 + 150
    with pytest.raises(wb.WholeBodyError):                             # a refused edit changes nothing
        studio.update(c.id, duration=0.5)
    assert [k.name for k in studio.keyframes] == ["a", "c", "deep"] and studio.problem is None


def test_save_load_round_trip_and_format(studio, checker, tmp_path):
    studio.add("down", 2.5, pose(checker, "Half squat"))
    rest = {s: np.array(config.Q_REST[s]) for s in config.SIDES}      # (at home the closing thumb meets the hip)
    studio.add("up", 2.5, pose(checker, "Stand", arms=rest, hands={"left": 1.0, "right": 0.0}))
    path = studio.save("squat")
    assert path == os.path.join(config.WHOLEBODY_DIR, "squat.json")
    d = json.load(open(path))
    assert d["kind"] == "wholebody" and d["version"] == 1 and d["rate"] == 50
    assert [k["name"] for k in d["keyframes"]] == ["down", "up"]
    k0 = d["keyframes"][0]
    assert len(k0["legs"]["left"]) == 6 and len(k0["waist"]) == 3 and len(k0["arms"]["right"]) == 7
    assert d["keyframes"][1]["hands"] == {"left": 1.0, "right": 0.0}
    assert d["traj"]["joints"] == list(wb.JOINTS) and len(d["traj"]["q"]) == 251
    assert all(len(r) == 29 for r in d["traj"]["q"])
    assert d["checks"]["min_com_margin_m"] >= 0.02 and "max_leg_speed" in d["checks"]
    assert "table" in d["scene"] or d["scene"] == {}
    other = wb.WholeBodyStudio(checker)
    assert other.load("squat") is None
    assert [k.name for k in other.keyframes] == ["down", "up"]
    assert np.allclose(other.compiled.q, studio.compiled.q, atol=1e-4)
    assert other.keyframes[1].pose.hands == {"left": 1.0, "right": 0.0}
    assert other.saved_names() == ["squat"] and other.exists("squat")
    other.delete_saved("squat")
    assert other.saved_names() == []


def test_bad_files_refused(studio, tmp_path):
    os.makedirs(config.WHOLEBODY_DIR)
    for name, d in (("arm", {"version": 1, "rate": 50, "home": {}, "steps": []}),
                    ("v2", {"kind": "wholebody", "version": 2}),
                    ("empty", {"kind": "wholebody", "version": 1, "rate": 50, "keyframes": []})):
        json.dump(d, open(os.path.join(config.WHOLEBODY_DIR, name + ".json"), "w"))
        with pytest.raises(wb.WholeBodyError):
            studio.load(name)
    with pytest.raises(wb.WholeBodyError, match="letters, digits"):
        studio.save("../x")


def test_whole_body_file_cannot_be_played(studio, checker, monkeypatch, tmp_path):
    """sequence.validate_sequence (player.py, the arm editor, grasp export) refuses a whole-body file; saving
    one writes nothing into sequences/ and the arm files there still validate."""
    seq_dir = os.path.join(config.ROOT, "sequences")
    before = {f: os.path.getmtime(os.path.join(seq_dir, f)) for f in os.listdir(seq_dir)}
    studio.add("down", 2.5, pose(checker, "Half squat"))
    path = studio.save("squat")
    with pytest.raises(sq.SequenceError, match="whole-body file is simulation only"):
        sq.validate_sequence(path)
    after = {f: os.path.getmtime(os.path.join(seq_dir, f)) for f in os.listdir(seq_dir)}
    assert before == after
    for f in before:
        if f.endswith(".json") and not f.startswith("."):
            sq.validate_sequence(os.path.join(seq_dir, f))


def test_check_time_per_frame(checker):
    """Every frame is checked: keep it fast enough for a GUI edit (the G1's Jetson: ~5 ms)."""
    import time
    p = pose(checker, "Half squat")
    checker.frame(p, scn.Scene.default())
    t = time.perf_counter()
    for _ in range(20):
        checker.frame(p, scn.Scene.default())
    assert (time.perf_counter() - t) / 20 < 0.05
