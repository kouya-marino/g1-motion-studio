"""Editor logic (Studio, no GUI): two-lane timeline edits, pick helper, undo/redo, save/load/delete."""
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from core import config
from studio import editor
from core import sequence as sq
from studio import timeline as tlm

OPEN = {s: 1.0 for s in config.SIDES}
# right arm raised from the side; left arm stays at the default home
RAISE = {"left": np.array(config.HOME["left"]), "right": np.array([0.0, -1.2, 0.0, 1.0, 0.0, 0.0, 0.0])}
REACH = {"right": np.array([-0.6, -0.3, 0.0, 0.8, 0.0, 0.0, 0.0]),
         "left": np.array([-0.6, 0.3, 0.0, 0.8, 0.0, 0.0, 0.0])}


@pytest.fixture(scope="module")
def shared():
    st = editor.Studio()
    return st.arms, st.cc


@pytest.fixture
def studio(shared, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    return editor.Studio(*shared)


def forward(studio):
    """Hand pointing forward (+x), the zero-pose wrist orientation."""
    return studio.arms["right"].fk(np.zeros(7)).rotation


def names(studio, side="right"):
    return [b.name for b in studio.tl.lanes[side]]


def ids(studio, side="right"):
    return [b.id for b in studio.tl.lanes[side]]


def build_example(studio):
    """Right lane: raise, pre-grasp, approach, grasp, lift (back to back)."""
    studio.add_move("right", "joint", "raise from the side", 1.0, OPEN, q_end=RAISE)
    studio.add_pick("right", [0.35, -0.20, 0.05], forward(studio), "front", 0.10, 0.08)


def snapshot(studio):
    return json.dumps(tlm.to_json(studio.tl), sort_keys=True)


def test_example_pick(studio):
    build_example(studio)
    assert names(studio) == ["raise from the side", "pre-grasp", "approach", "grasp", "lift"]
    assert studio.tl.lanes["left"] == []
    grasp = studio.tl.lanes["right"][3]
    tcp = studio.arms["right"].fk(grasp.traj[-1]).translation
    assert np.linalg.norm(tcp - [0.35, -0.20, 0.05]) < 1e-3
    assert grasp.hand_end == 0.0 and studio.tl.lanes["right"][1].hand_end == 1.0
    lane = studio.tl.lanes["right"]
    for a, b in zip(lane, lane[1:]):                                    # back to back
        assert b.start == pytest.approx(a.start + a.duration)
    seq = studio.to_sequence()
    assert sq.safety_problems(seq, studio.cc) == []


def test_add_pick_returns_ids(studio):
    got = studio.add_pick("right", [0.35, -0.20, 0.05], forward(studio), "front", 0.10, 0.08)
    assert got == ids(studio)


def test_pick_is_all_or_nothing(studio):
    studio.add_move("right", "joint", "raise", 1.0, OPEN, q_end=RAISE)
    before = snapshot(studio)
    with pytest.raises(editor.StepError):
        studio.add_pick("right", [1.5, -0.2, 0.05], forward(studio), "front")   # out of reach
    assert snapshot(studio) == before


def test_too_fast_move_is_refused(studio):
    with pytest.raises(editor.StepError, match="too fast"):
        studio.add_move("right", "joint", "snap", 0.2, OPEN, q_end=RAISE)
    assert studio.tl.blocks() == []


def test_colliding_move_is_refused(studio):
    a = studio.arms["right"]
    q, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest, position_only=True)
    with pytest.raises(editor.StepError, match="collision"):
        studio.add_move("right", "joint", "into chest", 2.0, OPEN, q_end={"right": q})
    assert studio.tl.blocks() == []


def test_save_load_round_trip(studio):
    build_example(studio)
    path = studio.save("example_pick")
    other = editor.Studio(studio.arms, studio.cc)
    other.load("example_pick")
    assert names(other) == names(studio)
    a = np.array(sq.load(path)["steps"][-1]["traj"]["right"])
    b = np.array(other.to_sequence()["steps"][-1]["traj"]["right"])
    assert np.max(np.abs(a - b)) < 1e-3


def test_save_has_timeline_and_loads_back(studio):
    build_example(studio)
    studio.add_move("left", "joint", "left reach", 1.5, OPEN, q_end=REACH)
    path = studio.save("with_tl")
    data = json.loads(open(path).read())
    assert "timeline" in data and set(data["timeline"]["lanes"]) == set(config.SIDES)
    other = editor.Studio(studio.arms, studio.cc)
    other.load("with_tl")
    for s in config.SIDES:
        assert [(b.id, b.start, b.duration) for b in other.tl.lanes[s]] == \
               [(b.id, pytest.approx(b.start), pytest.approx(b.duration)) for b in studio.tl.lanes[s]]


def test_load_old_file_without_timeline(studio):
    build_example(studio)
    seq = studio.to_sequence()
    del seq["timeline"]
    sq.save(seq, os.path.join(config.SEQUENCE_DIR, "old_style.json"))
    other = editor.Studio(studio.arms, studio.cc)
    other.load("old_style")
    assert other.total_time() == pytest.approx(studio.total_time())
    q_a, _ = studio.pose_at(studio.total_time())
    q_b, _ = other.pose_at(other.total_time())
    assert np.max(np.abs(q_a["right"] - q_b["right"])) < 1e-3


def test_bad_file_name(studio):
    build_example(studio)
    with pytest.raises(editor.StepError, match="file name"):
        studio.save("../escape")


def test_hand_points(studio):
    build_example(studio)
    grasp_id = ids(studio)[3]
    assert np.allclose(studio.point_pose(grasp_id).translation, [0.35, -0.20, 0.05], atol=1e-3)
    path = studio.hand_path("right")
    assert path.shape[1] == 3 and len(path) > 20


def test_hand_rotation_points_along_approach(studio):
    for side in config.SIDES:
        assert np.allclose(studio.hand_rotation(side, "front")[:, 0], [1, 0, 0], atol=1e-3)
        assert np.allclose(studio.hand_rotation(side, "above")[:, 0], [0, 0, -1], atol=1e-3)
    assert np.allclose(studio.hand_rotation("right", "side")[:, 0], [0, 1, 0], atol=1e-3)
    assert np.allclose(studio.hand_rotation("left", "side")[:, 0], [0, -1, 0], atol=1e-3)


@pytest.mark.parametrize("obj, side", [([0.35, -0.20, 0.05], "right"), ([0.35, 0.20, 0.05], "left")])
def test_plan_pick_chooses_arm_by_side(studio, obj, side):
    got_side, approach, new_ids = studio.plan_pick(obj, replace=True)
    assert got_side == side
    other = "left" if side == "right" else "right"
    assert new_ids == ids(studio, side) and studio.tl.lanes[other] == []
    approach_end = studio.tl.lanes[side][2].traj[-1]
    assert np.linalg.norm(studio.arms[side].fk(approach_end).translation - obj) < 1e-3
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_plan_pick_unreachable_changes_nothing(studio):
    build_example(studio)
    before = snapshot(studio)
    with pytest.raises(editor.StepError, match="no arm/approach"):
        studio.plan_pick([1.5, 0.0, 0.0], replace=True)
    assert snapshot(studio) == before


def test_plan_pick_below_the_pelvis_with_tilt_or_roll(studio):
    """Needed a tilted/rolled hand: refused by the fixed-orientation planner, works with variants."""
    side, how, _ = studio.plan_pick([0.25, -0.20, -0.05], replace=True)
    assert side == "right"
    approach_end = studio.tl.lanes["right"][2].traj[-1]
    assert np.linalg.norm(studio.arms["right"].fk(approach_end).translation - [0.25, -0.20, -0.05]) < 1e-3
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_plan_pick_with_chosen_arm(studio):
    side, _, _ = studio.plan_pick([0.30, -0.05, 0.15], replace=True, arm="right")
    assert side == "right"


def test_pick_retime_rounds_up_onto_grid(studio):
    """1.5 s x 1.5 = 2.25 s is rounded UP to 2.3 s (never faster than the scaled timing)."""
    studio.PICK_TIME_SCALES = (1.5,)
    studio.add_pick("right", [0.35, -0.20, 0.05], forward(studio), "front", 0.10, 0.08)
    durs = [b.duration for b in studio.tl.lanes["right"]]
    assert durs == [pytest.approx(2.3), pytest.approx(3.0), pytest.approx(1.0), pytest.approx(1.5)]


def test_move_line_point_and_hold_follows(studio):
    build_example(studio)                                   # 0 raise, 1 pre-grasp, 2 approach, 3 grasp, 4 lift
    i = ids(studio)
    old = studio.point_pose(i[2])
    new = pin.SE3(old.rotation, old.translation + np.array([0.02, 0.0, 0.0]))
    studio.move_point(i[2], new)
    assert np.linalg.norm(studio.point_pose(i[2]).translation - new.translation) < 1e-3
    assert np.linalg.norm(studio.point_pose(i[3]).translation - new.translation) < 1e-3   # grasp holds it
    sq.validate_sequence(studio.to_sequence())
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_move_joint_point(studio):
    build_example(studio)
    i = ids(studio)
    old = studio.point_pose(i[1])
    new = pin.SE3(old.rotation, old.translation + np.array([0.0, 0.0, 0.03]))
    studio.move_point(i[1], new)
    assert np.linalg.norm(studio.point_pose(i[1]).translation - new.translation) < 1e-3


def test_move_point_out_of_reach_changes_nothing(studio):
    build_example(studio)
    before = snapshot(studio)
    far = pin.SE3(np.eye(3), np.array([1.5, -0.2, 0.0]))
    with pytest.raises(editor.StepError):
        studio.move_point(ids(studio)[2], far)
    assert snapshot(studio) == before


def test_set_block_pose(studio):
    build_example(studio)
    i = ids(studio)
    q = studio.tl.find(i[0]).end_q.copy()
    q[3] += 0.1
    studio.set_block_pose(i[0], q)
    b = studio.tl.find(i[0])
    assert b.kind == "joint" and np.allclose(b.traj[-1], q)
    sq.validate_sequence(studio.to_sequence())


def test_delete_any_block_keeps_continuity(studio):
    build_example(studio)
    studio.delete(ids(studio)[0])                           # pick now starts from home (still at 1.0 s)
    assert names(studio) == ["pre-grasp", "approach", "grasp", "lift"]
    sq.validate_sequence(studio.to_sequence())
    with pytest.raises(editor.StepError):
        studio.delete("nope")


def test_set_hand_end_carries_to_next_block(studio):
    build_example(studio)
    i = ids(studio)
    studio.set_hand_end(i[0], 0.0)                          # close the right hand after 'raise'
    assert studio.tl.find(i[0]).hand_end == 0.0
    _, h = studio.pose_at(studio.tl.find(i[1]).start)
    assert h["right"] == pytest.approx(0.0)


def test_clear_keeps_home(studio):
    build_example(studio)
    home = {s: studio.home[s].copy() for s in config.SIDES}
    studio.clear()
    assert studio.tl.blocks() == [] and all(np.array_equal(home[s], studio.home[s]) for s in config.SIDES)
    with pytest.raises(editor.StepError, match="nothing to save"):
        studio.to_sequence()


def test_pick_without_lift(studio):
    studio.plan_pick([0.35, -0.20, 0.05], lift=0.0, replace=True)
    assert names(studio) == ["pre-grasp", "approach", "grasp"]
    assert studio.tl.lanes["right"][-1].hand_end == 0.0
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_one_arm_move_leaves_the_other_lane(studio):
    studio.add_move("right", "joint", "right only", 1.0, OPEN, q_end=REACH)
    assert studio.tl.lanes["left"] == []
    q, _ = studio.pose_at(1.0)
    assert np.allclose(q["left"], studio.home["left"]) and np.allclose(q["right"], REACH["right"], atol=1e-4)


def test_two_hand_line_move_and_round_trip(studio):
    ups = {s: studio.arms[s].fk(studio.home[s]) for s in config.SIDES}
    targets = {s: pin.SE3(ups[s].rotation, ups[s].translation + np.array([0.06, 0.0, 0.04])) for s in config.SIDES}
    new = studio.add_move("both", "line", "both forward", 2.0, OPEN, targets=targets)
    assert len(new) == 2
    for b_id in new:
        b = studio.tl.find(b_id)
        assert np.linalg.norm(studio.point_pose(b_id).translation - targets[b.side].translation) < 1e-3
    studio.save("both_line")
    other = editor.Studio(studio.arms, studio.cc)
    other.load("both_line")
    assert all(other.tl.find(b).kind == "line" for b in new)


def test_add_move_needs_its_targets(studio):
    with pytest.raises(editor.StepError):
        studio.add_move("both", "joint", "x", 1.0, OPEN, q_end={"right": REACH["right"]})
    with pytest.raises(editor.StepError):
        studio.add_move("left", "line", "x", 1.0, OPEN)
    with pytest.raises(editor.StepError):
        studio.add_move("middle", "joint", "x", 1.0, OPEN, q_end=REACH)
    assert studio.tl.blocks() == []


def test_both_arms_start_together(studio):
    studio.add_move("right", "joint", "r1", 2.0, OPEN, q_end=REACH)
    assert studio.tl.lane_end("right") == pytest.approx(2.0) and studio.tl.lane_end("left") == 0.0
    new = studio.add_move("both", "joint", "both back", 1.5, OPEN, q_end=studio.home)
    assert [studio.tl.find(b).start for b in new] == [pytest.approx(2.0)] * 2


def test_set_times_offset(studio):
    new = studio.add_move("both", "joint", "reach", 1.5, OPEN, q_end=REACH)
    left = next(b for b in new if studio.tl.find(b).side == "left")
    start = studio.tl.find(left).start
    studio.set_times(left, start + 0.5, 1.5)
    assert studio.tl.find(left).start == pytest.approx(start + 0.5)
    sq.validate_sequence(studio.to_sequence())


def test_set_times_snaps_half_up(studio):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    studio.set_times(b, 0.25, 1.53)
    blk = studio.tl.find(b)
    assert blk.start == pytest.approx(0.3) and blk.duration == pytest.approx(1.5)


def test_set_times_refuses_overlap_and_short(studio):
    (a,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    (b,) = studio.add_move("right", "joint", "back", 1.5, OPEN, q_end=studio.home)
    before = snapshot(studio)
    with pytest.raises(editor.StepError, match="would overlap 'reach'"):
        studio.set_times(b, 1.0, 1.5)
    with pytest.raises(editor.StepError, match="at least 0.2 s"):
        studio.set_times(b, 1.5, 0.1)
    with pytest.raises(editor.StepError):
        studio.set_times(a, -1.0, 1.5)
    assert snapshot(studio) == before


def test_moving_block_breaks_next_line_block_refused(studio):
    """Lane = joint reach then a line approach: changing the reach so the line (which starts where the
    reach ends) can no longer be followed in its time is refused, nothing changes."""
    (reach,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    p = studio.point_pose(reach)
    tgt = pin.SE3(p.rotation, p.translation + np.array([0.03, 0.0, 0.03]))
    studio.add_move("right", "line", "approach", 0.5, OPEN, targets={"right": tgt})
    before = snapshot(studio)
    far = pin.SE3(p.rotation, p.translation + np.array([-0.10, 0.0, 0.0]))     # reachable, but the
    with pytest.raises(editor.StepError, match="'approach': too fast"):         # 0.5 s line gets too long
        studio.move_point(reach, far)
    assert snapshot(studio) == before
    with pytest.raises(editor.StepError, match="'approach': too fast"):
        studio.set_block_pose(reach, studio.home["right"])
    assert snapshot(studio) == before


def test_undo_redo(studio):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    studio.set_times(b, 0.5, 2.0)
    assert studio.undo()
    blk = studio.tl.find(b)
    assert (blk.start, blk.duration) == (pytest.approx(0.0), pytest.approx(1.5))
    assert studio.redo()
    blk = studio.tl.find(b)
    assert (blk.start, blk.duration) == (pytest.approx(0.5), pytest.approx(2.0))
    assert not studio.redo()
    # a refused edit adds nothing
    with pytest.raises(editor.StepError):
        studio.set_times(b, 0.5, 0.1)
    assert studio.undo()
    assert studio.tl.find(b).start == pytest.approx(0.0)
    assert studio.undo()
    assert studio.tl.blocks() == []
    assert not studio.undo()
    # a new edit clears redo
    studio.redo()
    studio.clear()
    assert not studio.redo()


def test_undo_keeps_twenty(studio):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    for k in range(25):
        studio.set_times(b, 0.1 * (k + 1), 1.5)
    n = 0
    while studio.undo():
        n += 1
    assert n == config.UNDO_DEPTH
    assert studio.tl.find(b).start == pytest.approx(0.5)        # 25 - 20 = 5th edit


def test_load_is_undoable_and_resets_redo(studio):
    build_example(studio)
    studio.save("one")
    studio.clear()
    studio.undo()                                           # redo now has the cleared state
    studio.load("one")
    assert not studio.redo()
    assert studio.undo()


def test_set_home_is_undoable(studio):
    old = {s: studio.home[s].copy() for s in config.SIDES}
    studio.set_home(REACH)
    assert np.allclose(studio.home["right"], REACH["right"])
    studio.undo()
    assert np.allclose(studio.home["right"], old["right"])


def test_saved_names_and_exists(studio):
    build_example(studio)
    studio.save("first")
    import time as _t
    _t.sleep(0.02)
    studio.save("second")
    names_ = studio.saved_names()
    assert names_[:2] == ["second", "first"]                 # newest first
    assert studio.exists("first") and not studio.exists("nope")


def test_delete_saved(studio):
    build_example(studio)
    studio.save("tmp_del")
    assert "tmp_del" in studio.saved_names()
    editor.Studio.delete_saved("tmp_del")
    assert "tmp_del" not in studio.saved_names()
    assert studio.tl.blocks() != []                         # what is open is untouched
    for bad in (".robot_run", "../x"):
        with pytest.raises(editor.StepError):
            editor.Studio.delete_saved(bad)
    with pytest.raises(editor.StepError):
        editor.Studio.delete_saved("tmp_del")               # already gone


# ── damaged files ──

def _save_raw(seq, name):
    path = os.path.join(config.SEQUENCE_DIR, name + ".json")
    with open(path, "w") as f:
        json.dump(seq, f)
    return path


@pytest.mark.parametrize("damage", ["off_grid", "missing_field", "bad_type"])
def test_load_damaged_timeline_falls_back_to_steps(studio, damage):
    build_example(studio)
    seq = studio.to_sequence()
    blk0 = seq["timeline"]["lanes"]["right"][0]
    if damage == "off_grid":
        blk0["start"], blk0["duration"] = 0.03, 0.51
    elif damage == "missing_field":
        del blk0["name"]
    else:
        blk0["end_q"] = "x"
    _save_raw(seq, "damaged")
    other = editor.Studio(studio.arms, studio.cc)
    warn = other.load("damaged")
    assert "damaged" in warn and "steps" in warn
    assert other.total_time() == pytest.approx(studio.total_time())
    q_a, _ = studio.pose_at(studio.total_time())
    q_b, _ = other.pose_at(other.total_time())
    assert np.max(np.abs(q_a["right"] - q_b["right"])) < 1e-3
    assert other.load("damaged") == warn


def test_load_good_file_has_no_warning(studio):
    build_example(studio)
    studio.save("good")
    assert editor.Studio(studio.arms, studio.cc).load("good") is None


def test_load_damaged_beyond_repair(studio, monkeypatch):
    build_example(studio)
    seq = studio.to_sequence()
    seq["timeline"]["lanes"]["right"][0]["start"] = 0.03
    _save_raw(seq, "broken")

    def boom(_seq):
        raise KeyError("steps")
    monkeypatch.setattr(tlm, "from_steps", boom)
    other = editor.Studio(studio.arms, studio.cc)
    before = snapshot(other)
    with pytest.raises(editor.StepError, match="broken: timeline is damaged"):
        other.load("broken")
    assert snapshot(other) == before


# ── names and origin of a state ──

def test_next_move_name_unique_across_lanes(studio):
    assert studio.next_move_name() == "move1"
    studio.add_move("right", "joint", studio.next_move_name(), 1.0, OPEN, q_end=RAISE)
    studio.add_move("left", "joint", studio.next_move_name(), 1.0, OPEN, q_end=REACH)
    assert names(studio, "right") == ["move1"] and names(studio, "left") == ["move2"]
    assert studio.next_move_name() == "move3"


def test_origin_follows_undo(studio):
    assert studio.tl.source is None and "standing" in studio.tl.home_label
    build_example(studio)
    studio.save("orig")
    assert studio.tl.source == "orig"
    other = editor.Studio(studio.arms, studio.cc)
    other.set_home(REACH, "editor pose")
    assert other.tl.home_label == "editor pose"
    other.load("orig")
    assert (other.tl.source, other.tl.home_label) == ("orig", "from orig")
    last = other.tl.lanes["right"][-1]
    other.set_times(last.id, last.start + 0.5, last.duration)
    other.clear()
    assert (other.tl.source, other.tl.home_label) == ("orig", "from orig")   # New sequence keeps them
    for _ in range(3):
        other.undo()
    assert (other.tl.source, other.tl.home_label) == (None, "editor pose")
    other.redo()
    assert other.tl.source == "orig"


# ── lane sliders: handle values -> block edits ──

def _lane(*spans):
    from types import SimpleNamespace
    return [SimpleNamespace(id=f"b{i}", name=f"m{i}", start=s, duration=d) for i, (s, d) in enumerate(spans)]


def _handles(lane):
    return tuple(v for b in lane for v in (b.start, round(b.start + b.duration, 6)))


def test_lane_slider_single_edge_move():
    lane = _lane((0.0, 1.0), (2.0, 1.0))
    old = _handles(lane)
    assert editor.lane_slider_edits(old, old, lane) == []
    assert editor.lane_slider_edits(old, (0.0, 1.5, 2.0, 3.0), lane) == [("b0", 0.0, 1.5)]
    assert editor.lane_slider_edits(old, (0.0, 1.0, 1.6, 3.0), lane) == [("b1", 1.6, pytest.approx(1.4))]
    assert editor.lane_slider_edits(old, (0.0, 1.0, 2.0, 3.4), lane) == [("b1", 2.0, pytest.approx(1.4))]
    with pytest.raises(editor.StepError, match="one handle"):
        editor.lane_slider_edits(old, (0.1, 1.5, 2.0, 3.0), lane)
    assert editor.lane_slider_edits(old, (0.0, 1.0), lane) == []          # the lane changed meanwhile


def test_lane_slider_back_to_back_never_shortens_the_other_block():
    lane = _lane((0.0, 1.0), (1.0, 1.0))
    old = _handles(lane)
    # viser clamps a handle pushed into its neighbour to neighbour -/+ min_range: no edit at all
    assert editor.lane_slider_edits(old, (0.0, 1.0 - 1e-6, 1.0, 2.0), lane) == []
    assert editor.lane_slider_edits(old, (0.0, 1.0, 1.0 + 1e-6, 2.0), lane) == []
    # a handle pushed past its neighbour (clamp) or by a hair is ignored, never applied
    assert editor.lane_slider_edits(old, (0.0, 1.2, 1.0, 2.0), lane) == []
    assert editor.lane_slider_edits(old, (0.0, 1.0, 0.8, 2.0), lane) == []
    # a shared end dragged left: only its own block ends earlier (the next one is untouched)
    assert editor.lane_slider_edits(old, (0.0, 0.6, 1.0, 2.0), lane) == [("b0", 0.0, pytest.approx(0.6))]
    # a shared start dragged right: only the second block starts later
    assert editor.lane_slider_edits(old, (0.0, 1.0, 1.3, 2.0), lane) == [("b1", 1.3, pytest.approx(0.7))]


# ── timeline page edits (EditorApp handler without the GUI) ──

def _bare_app(studio):
    import threading
    app = editor.EditorApp.__new__(editor.EditorApp)       # no viser: only what the handler uses
    app.studio, app.lock, app._playing, app.sel = studio, threading.RLock(), False, None
    app.said, app.changed = [], 0
    app._say = app.said.append
    app.wbp = _FakeWbp(False)                               # the Whole body tab's 3D view: off

    def changed(keep_edit=False):
        app.changed += 1
    app._changed = changed
    return app


@pytest.mark.parametrize("body", [
    {"op": "set_times", "start": float("inf"), "duration": 1.0},   # JSON Infinity -> OverflowError
    {"op": "set_times", "start": float("nan"), "duration": 1.0},
    {"op": "set_times", "start": "x", "duration": 1.0},
    {"op": "set_times"},
    {"op": "nope"},
])
def test_timeline_edit_bad_body_always_republishes(studio, body):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    app = _bare_app(studio)
    before = snapshot(studio)
    app._on_timeline_edit(dict(body, id=b))
    assert app.changed == 1 and app.said and snapshot(studio) == before


def test_timeline_edit_unexpected_error_still_republishes(studio, monkeypatch):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    app = _bare_app(studio)

    def boom(*a):
        raise RuntimeError("kaputt")
    monkeypatch.setattr(studio, "set_times", boom)
    app._on_timeline_edit({"op": "set_times", "id": b, "start": 0.5, "duration": 1.0})
    assert app.changed == 1 and "kaputt" in app.said[-1]


def test_timeline_edit_set_times_applies(studio):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    app = _bare_app(studio)
    app._on_timeline_edit({"op": "set_times", "id": b, "start": 0.5, "duration": 2.0})
    assert app.changed == 1 and app.sel == b
    assert (studio.tl.find(b).start, studio.tl.find(b).duration) == (pytest.approx(0.5), pytest.approx(2.0))


# ── arm-editor actions turn the Whole body tab's 3D view off (else the model would not move) ──

class _FakeWbp:
    def __init__(self, view):
        self.view, self.calls = view, []

    def _set_view(self, on, draw=True):
        self.calls.append(on)
        self.view = on


def _app_with_wbp(studio, view=True):
    app = _bare_app(studio)
    app.wbp = _FakeWbp(view)
    app._robot_view = False
    app.played = []
    app._play = lambda note="": app.played.append(note)
    return app


class _SyncThread:
    def __init__(self, target, args=(), daemon=None):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


def test_play_preview_empty_says_so(studio, monkeypatch):
    app = _app_with_wbp(studio)
    monkeypatch.setattr(editor.threading, "Thread", _SyncThread)
    app._on_play()
    assert app.said == ["no blocks to preview"] and app.played == [] and app.wbp.view   # view untouched


def test_play_preview_turns_the_whole_body_view_off(studio, monkeypatch):
    studio.add_move("right", "joint", "right_arm_up", 1.5, OPEN, q_end=RAISE)
    app = _app_with_wbp(studio)
    monkeypatch.setattr(editor.threading, "Thread", _SyncThread)
    app._on_play()
    assert app.wbp.calls == [False] and not app.wbp.view
    assert app.played and "whole-body view off" in app.played[0]
    app.played.clear()
    app._on_play()                                   # already off: no note, no second switch
    assert app.wbp.calls == [False] and app.played == [""]


def test_timeline_select_turns_the_whole_body_view_off(studio):
    (b,) = studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    app = _app_with_wbp(studio)
    app._on_timeline_edit({"op": "select", "id": b})
    assert not app.wbp.view and app.sel == b and "whole-body view off" in app.said[-1]


def test_whole_body_view_off_keeps_the_live_robot_frame():
    """With the live robot view on, turning the whole-body view off leaves the robot's frame alone."""
    import types
    pnl = editor.WholeBodyPanel.__new__(editor.WholeBodyPanel)
    frame = types.SimpleNamespace(wxyz=(0.9, 0.1, 0.0, 0.0), position=(0.0, 0.0, -0.7))
    hidden = types.SimpleNamespace(visible=False)
    app = types.SimpleNamespace(arm_groups=[], gizmo=hidden, tcp_marker=hidden, robot_frame=frame, _robot_view=True,
                                _draw_scene=lambda *a: None, _refresh=lambda **k: None)
    pnl.app, pnl.view, pnl._syncing, pnl._nodes, pnl._playing = app, True, False, {}, False
    pnl.view_cb, pnl.gizmos, pnl._dragging = types.SimpleNamespace(value=True), {}, None
    pnl.marker, pnl._pt_nodes = None, []
    pnl._set_view(False)
    assert not pnl.view and frame.wxyz == (0.9, 0.1, 0.0, 0.0) and hidden.visible
    app._robot_view = False
    pnl._set_view(True, draw=False)
    pnl._set_view(False)
    assert frame.wxyz == (1.0, 0.0, 0.0, 0.0)
