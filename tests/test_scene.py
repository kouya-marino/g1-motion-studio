"""Scene objects (the table): geometry in the pelvis frame, ranges, the collision check against the
table top, saving/loading it with a sequence, and the grasp export's check. No robot needed."""
import copy
import json
import os
import shutil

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
OPEN = {s: 1.0 for s in config.SIDES}
EXAMPLE = os.path.join(config.ROOT, "sequences", "example_pick.json")


@pytest.fixture(scope="module")
def arms():
    return gc.G1Arms()


@pytest.fixture(scope="module")
def cc():
    return collision.CollisionChecker()


@pytest.fixture
def clean_cc(cc):
    cc.set_scene(scn.Scene())
    yield cc
    cc.set_scene(scn.Scene())


@pytest.fixture
def studio(arms, cc, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    st = editor.Studio(arms, cc)
    yield st
    cc.set_scene(scn.Scene())


def table_scene(**kw):
    return scn.Scene({"table": scn.Table(**kw)})


def hand_over_table(arms, table, dz, x=0.40, y=-0.15):
    """Right arm angles with the palm centre dz above the table top, hand pointing forward."""
    a = arms["right"]
    q, ok = a.solve(pin.SE3(a.fk(np.zeros(7)).rotation, np.array([x, y, table.top_z + dz])), a.q_rest)
    assert ok
    return {"left": HOME["left"], "right": q}


# ── geometry ──

def test_defaults():
    t = scn.Table()
    assert (t.enabled, t.height, t.edge_x, t.shift_y, t.pelvis_height) == (True, 0.765, 0.25, 0.0, 0.708)


def test_top_box_in_pelvis_frame():
    t = scn.Table(height=0.765, edge_x=0.25, shift_y=0.0, pelvis_height=0.708)
    b = t.top_box()
    assert t.top_z == pytest.approx(0.057)
    assert b.size == pytest.approx((0.35, 0.60, 0.03))
    assert b.center == pytest.approx((0.25 + 0.175, 0.0, 0.057 - 0.015))
    assert b.label == "the table top"


def test_top_box_follows_height_edge_shift_and_pelvis_height():
    t = scn.Table(height=1.0, edge_x=0.4, shift_y=-0.1, pelvis_height=0.8)
    cx, cy, cz = t.top_box().center
    assert (cx, cy, cz) == pytest.approx((0.575, -0.1, 0.2 - 0.015))
    # near edge at edge_x, top surface at height - pelvis_height, y span centred on the shift
    lo = np.array(t.top_box().center) - np.array(t.top_box().size) / 2
    hi = np.array(t.top_box().center) + np.array(t.top_box().size) / 2
    assert lo == pytest.approx([0.4, -0.4, 0.17]) and hi == pytest.approx([0.75, 0.2, 0.2])


def test_legs_reach_the_floor_and_are_not_obstacles():
    t = scn.Table()
    legs = t.leg_boxes()
    assert len(legs) == 4
    for b in legs:
        assert b.center[2] - b.size[2] / 2 == pytest.approx(-t.pelvis_height)
        assert b.center[2] + b.size[2] / 2 == pytest.approx(t.top_z - config.TABLE_TOP_THICKNESS)
    assert t.obstacles() == [t.top_box()]
    assert len(t.visuals()) == 5


def test_one_pelvis_height_for_the_grid_and_the_table(monkeypatch):
    """The table uses config.PELVIS_HEIGHT, the value the editor draws the floor grid at: legs on the grid."""
    assert not hasattr(config, "SCENE_PELVIS_HEIGHT")
    assert config.PELVIS_HEIGHT == pytest.approx(0.708)
    for b in scn.Table().leg_boxes():
        assert b.center[2] - b.size[2] / 2 == pytest.approx(-config.PELVIS_HEIGHT)
    monkeypatch.setattr(config, "PELVIS_HEIGHT", 0.75)            # the Settings field changed it
    t = scn.Table()
    assert t.pelvis_height == 0.75 and t.top_z == pytest.approx(0.765 - 0.75)
    assert min(b.center[2] - b.size[2] / 2 for b in t.leg_boxes()) == pytest.approx(-0.75)


def test_hidden_table_has_no_obstacles_or_visuals():
    t = scn.Table(enabled=False)
    assert t.obstacles() == [] and t.visuals() == []
    assert scn.Scene({"table": t}).obstacles() == []


# ── ranges ──

def test_ranges():
    r = scn.Table.RANGES
    assert r["height"] == (0.50, 1.20) and r["edge_x"] == (0.10, 0.60) and r["shift_y"] == (-0.30, 0.30)


@pytest.mark.parametrize("kw, want", [
    ({"height": 0.3}, {"height": 0.50}), ({"height": 1.5}, {"height": 1.20}),
    ({"edge_x": 0.0}, {"edge_x": 0.10}), ({"edge_x": 0.9}, {"edge_x": 0.60}),
    ({"shift_y": -0.5}, {"shift_y": -0.30}), ({"shift_y": 0.5}, {"shift_y": 0.30}),
    ({"pelvis_height": 0.2}, {"pelvis_height": 0.50}), ({"height": 0.9}, {"height": 0.9}),
])
def test_clamped(kw, want):
    t = scn.Table(**kw).clamped()
    for k, v in want.items():
        assert getattr(t, k) == pytest.approx(v)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(height=1.5), "outside"),
    (lambda d: d.update(edge_x="far"), "must be a number"),
    (lambda d: d.update(enabled=1), "true or false"),
    (lambda d: d.pop("pelvis_height"), "must be a number"),
])
def test_bad_table_in_file_is_rejected(mutate, message):
    d = scn.Table().to_json()
    mutate(d)
    with pytest.raises(ValueError, match=message):
        scn.Scene.validate_json({"table": d})


def test_unknown_scene_object_is_rejected():
    with pytest.raises(ValueError, match="unknown object"):
        scn.Scene.validate_json({"sofa": {}})


def test_registry_and_json_round_trip():
    assert scn.KINDS["table"] is scn.Table
    s = table_scene(height=0.9, edge_x=0.3, shift_y=0.05, pelvis_height=0.72, enabled=False)
    assert scn.Scene.from_json(json.loads(json.dumps(s.to_json()))) == s
    assert scn.from_sequence({}) == scn.Scene()


# ── collision against the table top ──

def test_hand_above_table_is_clear(clean_cc, arms):
    t = scn.Table()
    clean_cc.set_scene(table_scene())
    assert clean_cc.check(hand_over_table(arms, t, 0.10)) is None


def _hand_part(hit: str) -> str:
    """ "right hand (little finger) 1.1 cm from ..." -> "right hand (little finger)"; the hand model names the
    hand link, the hand-less model's capsule is just "right hand"."""
    return hit.split(" touches ")[0] if " touches " in hit else hit.rsplit(" cm from ", 1)[0].rsplit(" ", 1)[0]


def test_hand_inside_margin_is_refused(clean_cc, arms):
    # The hand pointing forward (palm vertical) reaches ~4.4 cm below the palm centre with the hand model
    # (the little finger's edge, open) as with the old 4.5 cm capsule: the same heights hit.
    t = scn.Table()
    clean_cc.set_scene(table_scene())
    hit = clean_cc.check(hand_over_table(arms, t, 0.050))      # the hand's lowest point ~0.5 cm above the top
    assert hit is not None and hit.startswith("right hand") and "from the table top (min 1 cm)" in hit
    part = _hand_part(hit)
    assert 0.0 < float(hit[len(part):].split()[0]) < 1.0
    hit = clean_cc.check(hand_over_table(arms, t, 0.03))
    assert hit == f"{part} touches the table top (min 1 cm)"
    assert part == ("right hand (little finger)" if config.HANDS_MODEL else "right hand")


def test_table_off_means_no_check(clean_cc, arms):
    q = hand_over_table(arms, scn.Table(), 0.03)
    clean_cc.set_scene(table_scene(enabled=False))
    assert clean_cc.check(q) is None
    clean_cc.set_scene(scn.Scene())
    assert clean_cc.check(q) is None


def test_using_scene_restores(clean_cc, arms):
    q = hand_over_table(arms, scn.Table(), 0.03)
    with clean_cc.using_scene(table_scene()):
        assert clean_cc.check(q) is not None
    assert clean_cc.check(q) is None and clean_cc.scene == scn.Scene()


def test_check_traj_body_false_checks_only_the_table(clean_cc, arms):
    a = arms["right"]
    into_chest, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest,
                            position_only=True)
    tr = {"left": np.tile(HOME["left"], (2, 1)), "right": np.array([into_chest, into_chest])}
    assert clean_cc.check_traj(tr)[0] is not None
    assert clean_cc.check_traj(tr, body=False) == (None, 1.0)


# ── sequences: safety problems, save / load ──

def _over_table_seq(arms, dz, table=None):
    """One step: the right palm from 25 cm down to dz above the table top (starts above the table, so
    the straight joint move never passes the hips)."""
    t = table or scn.Table()
    up, q = hand_over_table(arms, t, 0.25), hand_over_table(arms, t, dz)
    n = gc.n_samples(2.0)
    st = sq.make_step("reach", "joint", 2.0, {s: gc.joint_traj(up[s], q[s], n) for s in config.SIDES},
                      OPEN, OPEN, arm="right")
    return sq.new_sequence(up, [st])


def start_above(studio, arms, table):
    """Studio home: right palm 25 cm above the table top."""
    studio.set_home(hand_over_table(arms, table, 0.25), "above the table")


def test_safety_problems_use_the_sequences_table(clean_cc, arms):
    seq = _over_table_seq(arms, 0.03)
    assert sq.safety_problems(seq, clean_cc) == []               # no "scene": no table
    seq["scene"] = table_scene().to_json()
    p = sq.safety_problems(seq, clean_cc)
    assert len(p) == 1 and "the table top (min 1 cm)" in p[0] and p[0].startswith("step 1 (reach): collision")
    seq["scene"] = table_scene(enabled=False).to_json()
    assert sq.safety_problems(seq, clean_cc) == []
    assert clean_cc.scene == scn.Scene()                       # the checker's own scene is back


def test_sequence_with_scene_validates_and_round_trips(tmp_path, arms):
    seq = _over_table_seq(arms, 0.10)
    seq["scene"] = table_scene(height=0.8).to_json()
    path = str(tmp_path / "s.json")
    sq.save(seq, path)
    assert scn.from_sequence(sq.load(path)) == table_scene(height=0.8)
    bad = copy.deepcopy(seq)
    bad["scene"]["table"]["height"] = 2.0
    with pytest.raises(sq.SequenceError, match="scene.table.height"):
        sq.validate_sequence(bad)


def test_studio_saves_and_restores_its_table(studio, arms):
    t = scn.Table(height=0.80, edge_x=0.30, shift_y=-0.05, pelvis_height=0.72)
    assert studio.set_table(t) is None
    start_above(studio, arms, t)
    studio.add_move("right", "joint", "raise", 1.0, OPEN, q_end={"left": HOME["left"],
                                                                  "right": hand_over_table(arms, t, 0.12)["right"]})
    studio.save("with_table")
    data = json.load(open(os.path.join(config.SEQUENCE_DIR, "with_table.json")))
    assert data["scene"] == {"table": {"enabled": True, "height": 0.8, "edge_x": 0.3, "shift_y": -0.05,
                                       "pelvis_height": 0.72}}
    other = editor.Studio(studio.arms, studio.cc)
    assert other.scene == scn.Scene()
    other.load("with_table")
    assert other.scene == scn.Scene({"table": t}) and studio.cc.scene == other.scene


def test_studio_saves_a_hidden_table(studio):
    studio.set_table(scn.Table(enabled=False, height=0.9))
    studio.add_move("right", "joint", "raise", 1.0, OPEN, q_end=HOME)
    assert studio.to_sequence()["scene"]["table"]["enabled"] is False


def test_old_file_without_scene_loads_with_no_table(studio):
    shutil.copy(EXAMPLE, os.path.join(config.SEQUENCE_DIR, "example_pick.json"))
    assert "scene" not in json.load(open(EXAMPLE))
    studio.set_scene(table_scene())
    assert studio.load("example_pick") is None
    assert studio.scene == scn.Scene() and studio.tl.blocks()
    assert "scene" in studio.to_sequence() and studio.to_sequence()["scene"] == {}


def test_failed_load_keeps_the_scene(studio):
    studio.set_scene(table_scene(height=0.9))
    with open(os.path.join(config.SEQUENCE_DIR, "broken.json"), "w") as f:
        f.write("{")
    with pytest.raises(sq.SequenceError):
        studio.load("broken")
    assert studio.scene == table_scene(height=0.9)


def test_moves_into_the_table_are_refused(studio, arms):
    studio.set_scene(table_scene())
    start_above(studio, arms, scn.Table())
    n_blocks = len(studio.tl.blocks())
    q = hand_over_table(arms, scn.Table(), 0.03)
    with pytest.raises(editor.StepError, match="the table top"):
        studio.add_move("right", "joint", "into table", 2.0, OPEN, q_end=q)
    assert len(studio.tl.blocks()) == n_blocks


def test_pick_on_the_table(studio, arms):
    """Pick helper with the table on: a grasp point 12 cm above the top works, one in the top does not."""
    t = scn.Table()
    studio.set_scene(table_scene())
    start_above(studio, arms, t)       # from home the pre-grasp swing would pass the table's near edge
    side, how, ids = studio.plan_pick([0.35, -0.15, t.top_z + 0.12], arm="right")
    assert side == "right" and len(ids) == 4
    with pytest.raises(editor.StepError):
        studio.plan_pick([0.35, -0.15, t.top_z - 0.01], arm="right", replace=True)


def test_raising_the_table_into_a_sequence_blocks_saving(studio, arms):
    t = scn.Table(height=0.76)
    studio.set_table(t)
    start_above(studio, arms, t)
    studio.add_move("right", "joint", "reach", 2.0, OPEN, q_end=hand_over_table(arms, t, 0.10))
    problem = studio.set_table(scn.Table(height=0.84))          # top now 2 cm under the palm centre
    assert problem and "the table top" in problem and "'reach' R" in problem
    assert studio.scene_problem == problem
    with pytest.raises(editor.StepError, match="hits the table"):
        studio.save("blocked")
    assert not os.path.exists(os.path.join(config.SEQUENCE_DIR, "blocked.json"))
    assert studio.set_table(scn.Table(enabled=False)) is None    # table off: no check
    studio.save("ok_now")
    assert studio.set_table(t) is None and studio.scene_problem is None


def test_undo_redo_recheck_against_the_current_table(studio, arms):
    t = scn.Table(height=0.76)
    start_above(studio, arms, t)
    studio.add_move("right", "joint", "reach", 2.0, OPEN, q_end=hand_over_table(arms, t, 0.03))  # no table yet
    assert studio.set_table(t)
    studio.undo()                                      # back to no blocks: clear
    assert studio.scene_problem is None
    studio.redo()
    assert studio.scene_problem and "the table top" in studio.scene_problem


def test_set_table_clamps(studio):
    studio.set_table(scn.Table(height=5.0, edge_x=-1.0, shift_y=1.0))
    t = studio.scene.table
    assert (t.height, t.edge_x, t.shift_y) == (1.20, 0.10, 0.30)


# ── export for grasp ──

def test_export_includes_the_table_check(clean_cc, arms, tmp_path, monkeypatch):
    t = scn.Table(height=0.76)
    seq = _over_table_seq(arms, 0.03, t)
    # about the table, not the approach start rule: let this sequence start "at idle"
    monkeypatch.setattr(config, "ARM_SERVER_IDLE", {s: list(seq["home"][s]) for s in config.SIDES})
    assert gx.check(seq, "bottle", "right", "approach", arms, clean_cc)[0] == []
    seq["scene"] = scn.Scene({"table": t}).to_json()
    problems = gx.check(seq, "bottle", "right", "approach", arms, clean_cc)[0]
    assert any("the table top (min 1 cm)" in p for p in problems)
    with pytest.raises(gx.GraspExportError):
        gx.export(seq, "bottle", "right", "approach", dest_dir=str(tmp_path), arms=arms, checker=clean_cc)
    assert not os.listdir(tmp_path)
    seq["scene"]["table"]["enabled"] = False
    path = gx.export(seq, "bottle", "right", "approach", dest_dir=str(tmp_path), arms=arms, checker=clean_cc)
    assert json.load(open(path))["scene"] == seq["scene"]                # the export keeps the scene
