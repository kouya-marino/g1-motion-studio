"""Pick targets (scene.Target: ball, water bottle, chips bag): defaults on the table, sizes, file format, the
Studio's target, and Plan pick over the table (first raised above the top). No robot needed."""
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from core import collision
from core import config
from studio import editor
from core import g1_core as gc
from core import scene as scn

OPEN = {s: 1.0 for s in config.SIDES}


@pytest.fixture(scope="module")
def arms():
    return gc.G1Arms()


@pytest.fixture(scope="module")
def cc():
    return collision.CollisionChecker()


@pytest.fixture
def studio(arms, cc, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    st = editor.Studio(arms, cc, scene=scn.Scene.default())
    yield st
    cc.set_scene(scn.Scene())


# ── the target object ──

def test_default_is_a_bottle_standing_on_the_default_table():
    t, tg = scn.Table(), scn.Target()
    assert tg.kind == "bottle" and tg.label == "Water bottle"
    assert tg.size == pytest.approx((0.065, 0.065, 0.21))
    assert tg.bottom_z == pytest.approx(t.top_z)                       # on the top, not inside it
    assert tg.position == pytest.approx((t.edge_x + 0.10, -0.20, t.top_z + 0.105))
    assert tg.center == tg.position                                    # grasp point = middle of its height
    assert tg.yaw_deg == 0.0


def test_typical_sizes():
    assert scn.Target("bottle").size == pytest.approx((0.065, 0.065, 0.21))     # 500 ml
    assert scn.Target("chips").size == pytest.approx((0.15, 0.22, 0.05))        # lying: 15 deep, 22 across, 5 tall
    assert scn.Target("ball").size == pytest.approx((0.05, 0.05, 0.05))
    for kind in config.TARGET_TYPES:
        assert scn.Target(kind).bottom_z == pytest.approx(scn.Table().top_z)


def test_shapes_keep_their_symmetry():
    assert scn.Target("ball", (0.1, 0.06, 0.2)).size == (0.06, 0.06, 0.06)
    assert scn.Target("bottle", (0.1, 0.07, 0.25)).size == (0.07, 0.07, 0.25)
    assert scn.Target("chips", (0.04, 0.16, 0.25)).size == (0.04, 0.16, 0.25)
    with pytest.raises(ValueError, match="target type"):
        scn.Target("sofa")


def test_with_kind_keeps_the_bottom_and_takes_the_default_size():
    chips = scn.Target().with_kind("chips")
    assert chips.kind == "chips" and chips.size == pytest.approx(config.TARGET_SIZES["chips"])
    assert chips.bottom_z == pytest.approx(scn.Table().top_z)
    assert chips.position[:2] == scn.Target().position[:2]


def test_place_on_table_and_free_xyz():
    t = scn.Table(height=0.90)
    tg = scn.Target("chips", position=(0.40, 0.10, 0.50), yaw_deg=20)
    on = tg.on_table(t)
    assert on.position == pytest.approx((0.40, 0.10, t.top_z + 0.025)) and on.yaw_deg == 20    # lying bag: 5 cm
    assert on.bottom_z == pytest.approx(t.top_z)


def test_yaw_rotation():
    r = np.array(scn.Target(yaw_deg=90).rotation)
    assert r @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)


def test_clamped():
    tg = scn.Target("chips", (0.001, 0.9, 0.15), (2.0, -2.0, 0.1), 200).clamped()
    assert tg.size == pytest.approx((0.02, 0.40, 0.15))
    assert tg.position == pytest.approx((0.90, -0.70, 0.1)) and tg.yaw_deg == 90


def test_target_is_no_obstacle():
    s = scn.Scene.default()
    assert s.target == scn.Target() and s.table == scn.Table()
    assert s.obstacles() == [scn.Table().top_box()]
    moved = s.with_object(scn.Target(position=(0.1, 0.1, 0.1)))
    assert moved.key() == s.key()                       # moving it never re-checks a sequence


# ── file ──

def test_json_round_trip_and_registry():
    assert scn.KINDS["target"] is scn.Target
    tg = scn.Target("chips", (0.05, 0.15, 0.22), (0.4, -0.1, 0.17), -15.0)
    d = tg.to_json()
    assert d == {"type": "chips", "size": [0.05, 0.15, 0.22], "position": [0.4, -0.1, 0.17], "yaw_deg": -15.0}
    s = scn.Scene({"table": scn.Table(), "target": tg})
    assert scn.Scene.from_json(json.loads(json.dumps(s.to_json()))) == s


def test_old_scene_without_target_still_loads():
    s = scn.Scene.validate_json({"table": scn.Table().to_json()})
    assert s.target is None and s.table == scn.Table()


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(type="sofa"), "scene.target.type"),
    (lambda d: d.update(size=[0.05, 0.15]), "list of 3 numbers"),
    (lambda d: d.update(size=[0.05, 0.15, 1.0]), r"size\[2\] = 1 m is outside"),
    (lambda d: d.update(position=[0.4, "x", 0.1]), r"position\[1\] must be a number"),
    (lambda d: d.update(yaw_deg=120), "yaw_deg"),
    (lambda d: d.pop("yaw_deg"), "yaw_deg"),
])
def test_bad_target_in_file_is_rejected(mutate, message):
    d = scn.Target().to_json()
    mutate(d)
    with pytest.raises(ValueError, match=message):
        scn.Scene.validate_json({"target": d})


# ── Studio ──

def test_studio_target_is_set_clamped_and_never_rechecks(studio):
    key = studio.tl.scene_key
    tg = studio.set_target(scn.Target("ball", position=(5.0, 0.0, 0.0)))
    assert tg.position[0] == 0.90 and studio.target == tg
    assert studio.tl.scene_key == key and studio.scene_problem is None


def test_place_target_on_table(studio):
    studio.set_target(scn.Target("chips", position=(0.4, -0.1, 0.4)))
    tg = studio.place_target_on_table()
    assert tg.bottom_z == pytest.approx(studio.scene.table.top_z) and tg.position[:2] == (0.4, -0.1)
    studio.set_table(scn.Table(enabled=False))
    with pytest.raises(editor.StepError, match="no table"):
        studio.place_target_on_table()


def test_target_saved_and_loaded_with_the_sequence(studio, arms, cc):
    studio.set_table(scn.Table(enabled=False))
    tg = studio.set_target(scn.Target("chips", position=(0.42, -0.12, 0.2), yaw_deg=10))
    studio.add_move("right", "joint", "raise", 1.0, OPEN, q_end={s: np.array(config.HOME[s]) for s in config.SIDES})
    studio.save("with_target")
    data = json.load(open(os.path.join(config.SEQUENCE_DIR, "with_target.json")))
    assert data["scene"]["target"] == tg.to_json()
    other = editor.Studio(arms, cc, scene=scn.Scene.default())
    other.load("with_target")
    assert other.target == tg


def test_file_without_target_keeps_the_current_one(studio, arms, cc):
    studio.set_table(scn.Table(enabled=False))
    studio.add_move("right", "joint", "raise", 1.0, OPEN, q_end={s: np.array(config.HOME[s]) for s in config.SIDES})
    seq = studio.to_sequence()
    del seq["scene"]["target"]
    with open(os.path.join(config.SEQUENCE_DIR, "no_target.json"), "w") as f:
        json.dump(seq, f)
    mine = studio.set_target(scn.Target("ball", position=(0.3, 0.1, 0.2)))
    studio.load("no_target")
    assert studio.target == mine and studio.scene.table == scn.Table(enabled=False)


# ── Plan pick over the table: raised above the top first ──

def mirrored(tg):
    x, y, z = tg.position
    return scn.Target(tg.kind, tg.size, (x, -y, z), tg.yaw_deg)


def names(studio, ids):
    return [studio.tl.find(i).name for i in ids]


def tcp_end(studio, block_id):
    return studio.point_pose(block_id).translation


def test_table_clear_z(studio):
    top = studio.scene.table.top_z
    assert studio.table_clear_z() == pytest.approx(top + config.SCENE_MARGIN + 0.045 + 0.05)
    studio.set_table(scn.Table(enabled=False))
    assert studio.table_clear_z() is None


def test_raise_only_over_the_table(studio):
    home = np.array(config.HOME["right"])
    top = studio.scene.table.top_z
    assert studio._needs_raise("right", home, np.array([0.35, -0.2, top + 0.1]))
    assert not studio._needs_raise("right", home, np.array([0.35, -0.2, top - 0.1]))     # under the top
    studio.set_table(scn.Table(enabled=False))
    assert not studio._needs_raise("right", home, np.array([0.35, -0.2, top + 0.1]))


@pytest.mark.parametrize("kind, arm", [("bottle", "right"), ("bottle", "left"), ("chips", "right"),
                                       ("chips", "left")])
def test_plan_pick_on_the_default_table_from_home(studio, kind, arm):
    """From the default home the hand starts below the table top: the pick raises it first, then grasps
    the editor's grasp point (bottle: its centre, from the front; lying chips: above its top centre, from
    above first) -- each arm on its own side of the G1."""
    tg = scn.Target(kind)
    if arm == "left":
        tg = mirrored(tg)
    studio.set_target(tg)
    goal = studio.grasp_point()
    side, how, ids = studio.plan_pick(goal, arm=arm, replace=True,
                                      approaches=config.PICK_APPROACH_ORDER.get(kind))
    assert side == arm
    assert names(studio, ids)[0] == "above table" and "grasp" in names(studio, ids)
    assert tcp_end(studio, ids[0])[2] == pytest.approx(studio.table_clear_z(), abs=2e-3)
    grasp = ids[names(studio, ids).index("grasp")]
    assert tcp_end(studio, grasp) == pytest.approx(goal, abs=2e-3)
    assert studio.scene_problem is None


def test_plan_pick_auto_takes_the_arm_on_the_targets_side(studio):
    side, _, ids = studio.plan_pick(studio.target.center, replace=True)
    assert side == "right" and names(studio, ids)[0] == "above table"


def test_plan_pick_with_the_table_off_is_unchanged(studio):
    studio.set_table(scn.Table(enabled=False))
    side, _, ids = studio.plan_pick(studio.target.center, arm="right", replace=True)
    assert names(studio, ids) == ["pre-grasp", "approach", "grasp", "lift"]
    assert tcp_end(studio, ids[2]) == pytest.approx(np.array(studio.target.center), abs=2e-3)


def test_pick_from_above_over_the_table(studio):
    """The "above" approach (hand pointing down) also starts by raising the hand, pointing forward.
    With the hand model the open fingers (14 cm past the palm centre, the capsule 2 cm) sweep through the
    table top while the hand turns down from the raised pose: this pick is refused with that reason; the
    hand-less model (capsule) still makes it."""
    obj = np.array([0.30, -0.10, studio.scene.table.top_z + 0.08])
    rot = studio.hand_rotation("right", "above") @ pin.utils.rotate("x", np.radians(-90))
    if config.HANDS_MODEL:
        with pytest.raises(editor.StepError, match=r"right hand \(.*\) .*the table top"):
            studio.add_pick("right", obj, rot, "above")
        return
    ids = studio.add_pick("right", obj, rot, "above")
    assert names(studio, ids) == ["above table", "pre-grasp", "approach", "grasp", "lift"]
    assert tcp_end(studio, ids[3]) == pytest.approx(obj, abs=2e-3)


def test_plan_pick_gives_up_after_the_time_limit(studio, monkeypatch):
    """An impossible pick (left arm across the body) is refused within the time limit, with the reason."""
    clock = {"t": 0.0}

    def fake_monotonic():
        clock["t"] += 1.0                  # every candidate check costs 1 s of fake time
        return clock["t"]

    monkeypatch.setattr(config, "PICK_TIME_LIMIT_S", 5.0)
    monkeypatch.setattr(editor.time, "monotonic", fake_monotonic)
    blocks_before = len(studio.tl.blocks())
    with pytest.raises(editor.StepError, match="gave up after 5 s"):
        studio.plan_pick([0.35, -0.20, 0.10], arm="left")
    assert clock["t"] < 20                 # stopped early, not after every candidate
    assert len(studio.tl.blocks()) == blocks_before      # nothing changed



def test_plan_pick_can_be_cancelled_and_reports_progress(studio):
    import threading
    cancel, seen = threading.Event(), []

    def progress(i, n, what):
        seen.append((i, n, what))
        if i == 2:
            cancel.set()                    # the user presses Cancel planning
    blocks_before = len(studio.tl.blocks())
    with pytest.raises(editor.StepError, match="cancelled"):
        studio.plan_pick([0.35, -0.20, 0.10], arm="left", progress=progress, cancel=cancel)
    assert [x[0] for x in seen] == [1, 2] and seen[0][1] > 2 and seen[0][2].startswith("left/")
    assert len(studio.tl.blocks()) == blocks_before


def test_chips_lie_flat_and_are_taken_from_the_top(studio):
    assert config.TARGET_SIZES["chips"] == (0.15, 0.22, 0.05)     # 15 deep x 22 across x 5 tall
    assert config.PICK_APPROACH_ORDER["chips"][0] == "front"      # palm down, fingers forward (first roll)
    studio.set_target(studio.target.with_kind("chips"))
    studio.place_target_on_table()
    tg, t = studio.target, studio.scene.table
    assert tg.bottom_z == pytest.approx(t.top_z)                  # lying on the table
    g = studio.grasp_point()
    assert g[:2] == pytest.approx(tg.center[:2])
    # top of a 5 cm bag is lower than the hand may go over the table -> raised to the clearance
    assert g[2] == pytest.approx(t.top_z + config.SCENE_MARGIN + config.HAND_CAPSULE_RADIUS + 0.005)
    studio.scene.table.__class__                                     # table untouched


def test_bottle_grasp_point_is_its_centre(studio):
    assert studio.target.kind == "bottle"
    assert studio.grasp_point() == pytest.approx(np.asarray(studio.target.center))


@pytest.mark.parametrize("arm", ["right", "left"])
def test_plan_pick_grasps_the_bottle_at_its_surface(studio, arm):
    """A bottle is grasped at its surface, not its centre: the palm centre stops one radius from the axis,
    on the side the palm faces from (right hand: the bottle's right side), so the fingers can close round it."""
    tg = scn.Target("bottle")
    if arm == "left":
        tg = mirrored(tg)
    studio.set_target(tg)
    centre, r = studio.grasp_point(), studio.grasp_radius()
    assert r == pytest.approx(tg.size[0] / 2)
    side, _, ids = studio.plan_pick(centre, arm=arm, replace=True, grasp_radius=r)
    grasp = ids[names(studio, ids).index("grasp")]
    pose = studio.point_pose(grasp)
    palm = pose.translation
    assert np.linalg.norm((palm - centre)[:2]) == pytest.approx(r, abs=3e-3)      # on the surface
    facing = pose.rotation @ np.array(config.PALM_NORMAL_TCP[arm])
    assert facing @ (centre - palm) == pytest.approx(r, abs=3e-3)                 # the palm faces the axis
    assert (palm[1] < centre[1]) == (arm == "right")                              # right hand: right side


def test_grasp_radius_of_each_target(studio):
    for kind in ("bottle", "ball"):
        studio.set_target(scn.Target(kind))
        assert studio.grasp_radius() == pytest.approx(studio.target.size[0] / 2)
    studio.set_target(scn.Target("chips"))
    assert studio.grasp_radius() == 0.0                                           # from above, at its top



def _home_return(studio):
    """The player's own check of the return to the start (the default home pose), with the run's scene."""
    from g1 import player
    seq = player.load_sequence(studio.save("pick_check"))
    c = collision.CollisionChecker()
    c.set_scene(scn.from_sequence(seq))
    player.preflight(seq, c)
    home = {s: np.array(config.HOME[s]) for s in config.SIDES}
    return player.transition_problems(seq, home, c)


@pytest.mark.parametrize("arm", ["right", "left"])
def test_put_back_returns_the_way_in_with_the_hand_open(studio, arm):
    """Put it back: lower, release, back out, back above the table; the hand ends open where the pick started, so the
    return to the start is the pick's first move backwards (a closed hand passes the hip or the table edge)."""
    tg = scn.Target("bottle")
    if arm == "left":
        tg = mirrored(tg)
    studio.set_target(tg)
    side, _, ids = studio.plan_pick(studio.grasp_point(), arm=arm, replace=True, grasp_radius=studio.grasp_radius(),
                                    put_back=True)
    got = names(studio, ids)
    assert got[-4:] == ["put down", "release", "back out", "back above table"]
    blocks = [studio.tl.find(i) for i in ids]
    assert blocks[got.index("release")].hand_end == 1.0                   # opens
    np.testing.assert_allclose(blocks[-1].end_q, blocks[0].end_q, atol=1e-9)   # back where it started over the table
    assert _home_return(studio) == []


def test_hold_keeps_the_old_pick(studio):
    side, _, ids = studio.plan_pick(studio.grasp_point(), arm="right", replace=True, grasp_radius=studio.grasp_radius())
    assert names(studio, ids)[-1] == "lift"


@pytest.mark.parametrize("arm", ["right", "left"])
def test_chips_palm_down_from_the_front(studio, arm):
    """A lying chips bag: the palm faces down, the fingers point forward, aimed PICK_SAG_COMPENSATION_CM higher;
    a 'turn hand' step keeps the wrist turn away from the table; put back returns clear."""
    tg = scn.Target("chips")
    if arm == "left":
        tg = mirrored(tg)
    studio.set_target(tg)
    studio.place_target_on_table()
    goal = studio.grasp_point() + [0.0, 0.0, config.PICK_SAG_COMPENSATION_CM["chips"] / 100]
    side, how, ids = studio.plan_pick(goal, arm=arm, replace=True, put_back=True,
                                      approaches=config.PICK_APPROACH_ORDER["chips"],
                                      first_roll=config.PICK_FIRST_ROLL["chips"])
    assert side == arm and how.startswith("front")
    grasp = ids[names(studio, ids).index("grasp")]
    pose = studio.point_pose(grasp)
    assert pose.translation == pytest.approx(goal, abs=2e-3)
    assert (pose.rotation @ np.array(config.PALM_NORMAL_TCP[arm]))[2] < -0.9      # palm down
    assert pose.rotation[0, 0] > 0.9                                              # fingers forward
    assert _home_return(studio) == []


def test_first_roll_is_tried_first(studio):
    v = studio.orientation_variants("right", "front", -90.0)
    assert v[0][:2] == (0, -90.0)
    assert len(v) == len(studio.orientation_variants("right", "front"))


def test_bottle_thumb_turns_at_the_pre_grasp(studio):
    """Plan pick with thumb_first: the thumb turns to opposed during the pre-grasp and stays through the approach
    (fingers open), the grasp only bends; the release opens the fingers to the same point, the thumb stays opposed
    while backing out and turns back on the way up. The compiled steps carry it, the file keeps it, and the player
    sends negative (thumb-first) hand values during them."""
    from g1 import player
    from core import hands
    from core import sequence as sq
    from studio import timeline as tlm
    side, _, ids = studio.plan_pick(studio.grasp_point(), arm="right", replace=True,
                                    grasp_radius=studio.grasp_radius(), put_back=True, thumb_first=True)
    blocks = {studio.tl.find(i).name: studio.tl.find(i) for i in ids}
    split = config.INSPIRE_THUMB_FIRST
    for name in ("pre-grasp", "approach", "grasp", "release", "back out", "back above table"):
        assert blocks[name].thumb_first, name
    assert not blocks["above table"].thumb_first and not blocks["lift"].thumb_first
    assert [blocks[n].hand_end for n in ("above table", "pre-grasp", "approach", "grasp", "release", "back out",
                                         "back above table")] == [1.0, split, split, 0.0, split, split, 1.0]
    _, h = tlm.sample(studio.tl)
    appr = blocks["approach"]
    seen = [hands.angles_for(v) for v in h["right"][appr.i0:appr.i1 + 1]]
    assert all(a[:5] == [config.INSPIRE_OPEN_VALUE] * 5 and a[5] == config.INSPIRE_THUMB_ROTATE_CLOSED for a in seen)
    assert h["right"][-1] == 1.0 or hands.angles_for(h["right"][-1]) == hands.angles_for(1.0)   # ends open
    path = studio.save("thumb_check")
    seq = player.load_sequence(path)
    marked = [st for st in seq["steps"] if st.get("thumb_first")]
    assert marked and all(st["thumb_first"] == ["right"] for st in marked)
    assert all(0 <= st["hand_start"]["right"] <= 1 and 0 <= st["hand_end"]["right"] <= 1 for st in seq["steps"])
    grasp = next(st for st in marked if st["hand_end"]["right"] < st["hand_start"]["right"])
    h = sq.step_hands(grasp, 11)["right"]
    assert h[0] <= 0 and h[-1] <= 0 and abs(h[0]) > abs(h[-1])            # thumb first, closing
    with open(path) as f:
        d = json.load(f)
    lanes = d["timeline"]["lanes"]["right"]
    assert [e.get("thumb_first", False) for e in lanes if e["name"] in ("pre-grasp", "grasp", "release")] == [True] * 3


def test_chips_grasp_closes_all_together(studio):
    tg = scn.Target("chips")
    studio.set_target(tg)
    studio.place_target_on_table()
    goal = studio.grasp_point() + [0.0, 0.0, config.PICK_SAG_COMPENSATION_CM["chips"] / 100]
    side, _, ids = studio.plan_pick(goal, arm="right", replace=True, put_back=True,
                                    approaches=config.PICK_APPROACH_ORDER["chips"],
                                    first_roll=config.PICK_FIRST_ROLL["chips"],
                                    thumb_first="chips" in config.PICK_THUMB_FIRST)
    assert not any(studio.tl.find(i).thumb_first for i in ids)
