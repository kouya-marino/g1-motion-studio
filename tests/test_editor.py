"""Editor logic (Studio, no GUI): example pick, all-or-nothing, rebuild on edits, save/load."""
import numpy as np
import pinocchio as pin
import pytest

import config
import editor
import sequence as sq

OPEN = {s: 1.0 for s in config.SIDES}
# right arm raised from the side; left arm stays at the default home
RAISE = {"left": np.array(config.HOME["left"]), "right": np.array([0.0, -1.2, 0.0, 1.0, 0.0, 0.0, 0.0])}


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


def build_example(studio):
    studio.add_joint_step("raise from the side", RAISE, OPEN, 1.0)
    studio.add_pick("right", [0.35, -0.20, 0.05], forward(studio), "front", 0.10, 0.08)


def test_example_pick(studio):
    build_example(studio)
    names = [it.name for it in studio.intents]
    assert names == ["raise from the side", "pre-grasp", "approach", "grasp", "lift"]
    grasp_end = np.array(studio.intents[3].built["traj"]["right"][-1])
    tcp = studio.arms["right"].fk(grasp_end).translation
    assert np.linalg.norm(tcp - [0.35, -0.20, 0.05]) < 1e-3
    assert studio.intents[3].hand_end["right"] == 0.0 and studio.intents[1].hand_end["right"] == 1.0
    seq = studio.to_sequence()
    assert sq.safety_problems(seq, studio.cc) == []


def test_pick_is_all_or_nothing(studio):
    studio.add_joint_step("raise", RAISE, OPEN, 1.0)
    before = list(studio.intents)
    with pytest.raises(editor.StepError):
        studio.add_pick("right", [1.5, -0.2, 0.05], forward(studio), "front")   # out of reach
    assert studio.intents == before


def test_too_fast_step_is_refused(studio):
    with pytest.raises(editor.StepError, match="too fast"):
        studio.add_joint_step("snap", RAISE, OPEN, 0.2)
    assert studio.intents == []


def test_colliding_step_is_refused(studio):
    a = studio.arms["right"]
    q, _ = a.solve(pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25])), a.q_rest, position_only=True)
    with pytest.raises(editor.StepError, match="collision"):
        studio.add_joint_step("into chest", {"left": np.array(config.HOME["left"]), "right": q}, OPEN, 2.0)


def test_edit_duration_rebuilds_and_keeps_continuity(studio):
    build_example(studio)
    studio.set_duration(0, 2.0)
    assert studio.intents[0].duration == 2.0
    sq.validate_sequence(studio.to_sequence())          # continuity still holds


def test_save_load_round_trip(studio):
    build_example(studio)
    path = studio.save("example_pick")
    other = editor.Studio(studio.arms, studio.cc)
    other.load("example_pick")
    assert [it.name for it in other.intents] == [it.name for it in studio.intents]
    a = np.array(sq.load(path)["steps"][-1]["traj"]["right"])
    b = np.array(other.to_sequence()["steps"][-1]["traj"]["right"])
    assert np.max(np.abs(a - b)) < 1e-3


def test_bad_file_name(studio):
    build_example(studio)
    with pytest.raises(editor.StepError, match="file name"):
        studio.save("../escape")


def test_hand_points(studio):
    build_example(studio)
    grasp = studio.intents[3]
    assert studio.moved_sides(studio.intents[2]) == ["right"]          # approach moves the right arm
    assert np.allclose(studio.hand_end(grasp, "right"), [0.35, -0.20, 0.05], atol=1e-3)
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
    got_side, approach = studio.plan_pick(obj, replace=True)
    assert got_side == side
    grasp_end = np.array(studio.intents[2].built["traj"][side][-1])         # end of approach
    assert np.linalg.norm(studio.arms[side].fk(grasp_end).translation - obj) < 1e-3
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_plan_pick_unreachable_changes_nothing(studio):
    build_example(studio)
    before = list(studio.intents)
    with pytest.raises(editor.StepError, match="no arm/approach"):
        studio.plan_pick([1.5, 0.0, 0.0], replace=True)
    assert studio.intents == before


def test_move_line_point_and_hold_follows(studio):
    build_example(studio)                                   # 0 raise, 1 pre-grasp, 2 approach, 3 grasp, 4 lift
    old = studio.point_pose(2, "right")
    new = pin.SE3(old.rotation, old.translation + np.array([0.02, 0.0, 0.0]))
    studio.move_point(2, "right", new)
    assert np.linalg.norm(studio.point_pose(2, "right").translation - new.translation) < 1e-3
    assert np.linalg.norm(studio.point_pose(3, "right").translation - new.translation) < 1e-3   # grasp holds it
    sq.validate_sequence(studio.to_sequence())
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_move_joint_point(studio):
    build_example(studio)
    old = studio.point_pose(1, "right")
    new = pin.SE3(old.rotation, old.translation + np.array([0.0, 0.0, 0.03]))
    studio.move_point(1, "right", new)
    assert np.linalg.norm(studio.point_pose(1, "right").translation - new.translation) < 1e-3


def test_move_point_out_of_reach_changes_nothing(studio):
    build_example(studio)
    before = [np.array(it.built["traj"]["right"]) for it in studio.intents]
    far = pin.SE3(np.eye(3), np.array([1.5, -0.2, 0.0]))
    with pytest.raises(editor.StepError):
        studio.move_point(2, "right", far)
    after = [np.array(it.built["traj"]["right"]) for it in studio.intents]
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


def test_plan_pick_below_the_pelvis_with_tilt_or_roll(studio):
    """Needed a tilted/rolled hand: refused by the fixed-orientation planner, works with variants."""
    side, how = studio.plan_pick([0.25, -0.20, -0.05], replace=True)
    assert side == "right"
    grasp_end = np.array(studio.intents[2].built["traj"]["right"][-1])
    assert np.linalg.norm(studio.arms["right"].fk(grasp_end).translation - [0.25, -0.20, -0.05]) < 1e-3
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_delete_any_step_keeps_continuity(studio):
    build_example(studio)                                   # 0 raise, 1 pre-grasp, 2 approach, 3 grasp, 4 lift
    studio.delete(0)                                        # pick now starts from home
    assert [it.name for it in studio.intents] == ["pre-grasp", "approach", "grasp", "lift"]
    sq.validate_sequence(studio.to_sequence())
    with pytest.raises(editor.StepError):
        studio.delete(9)


def test_set_hand_end_carries_to_next_step(studio):
    build_example(studio)
    studio.set_hand_end(0, "left", 0.0)                     # close the left hand after 'raise'
    assert studio.intents[0].hand_end["left"] == 0.0
    assert studio.intents[1].built["hand_start"]["left"] == 0.0


def test_clear_keeps_home(studio):
    build_example(studio)
    home = {s: studio.home[s].copy() for s in config.SIDES}
    studio.clear()
    assert studio.intents == [] and all(np.array_equal(home[s], studio.home[s]) for s in config.SIDES)
    with pytest.raises(editor.StepError, match="nothing to save"):
        studio.to_sequence()


def test_pick_without_lift(studio):
    studio.plan_pick([0.35, -0.20, 0.05], lift=0.0, replace=True)
    assert [it.name for it in studio.intents] == ["pre-grasp", "approach", "grasp"]
    assert studio.intents[-1].hand_end["right"] == 0.0
    assert sq.safety_problems(studio.to_sequence(), studio.cc) == []


def test_joint_step_one_arm_holds_the_other(studio):
    q = {s: studio.home[s].copy() for s in config.SIDES}
    q["right"][3] += 0.3
    q["left"][3] += 0.3                                    # ignored: only the right arm moves
    studio.add_joint_step("right only", q, OPEN, 1.0, arm="right")
    tr = studio.intents[0].built["traj"]
    assert np.allclose(tr["left"][-1], studio.home["left"]) and abs(tr["right"][-1][3] - q["right"][3]) < 1e-4
    studio.set_arm(0, "both")
    assert abs(studio.intents[0].built["traj"]["left"][-1][3] - q["left"][3]) < 1e-4


def test_two_hand_line_step_and_round_trip(studio):
    ups = {s: studio.arms[s].fk(studio.home[s]) for s in config.SIDES}
    targets = {s: pin.SE3(ups[s].rotation, ups[s].translation + np.array([0.06, 0.0, 0.04])) for s in config.SIDES}
    studio.add_line_step("both forward", "both", targets, OPEN, 2.0)
    for s in config.SIDES:
        assert np.linalg.norm(studio.point_pose(0, s).translation - targets[s].translation) < 1e-3
    studio.save("both_line")
    other = editor.Studio(studio.arms, studio.cc)
    other.load("both_line")
    assert other.intents[0].arm == "both" and set(editor.targets_of(other.intents[0])) == set(config.SIDES)


def test_plan_pick_with_chosen_arm(studio):
    side, _ = studio.plan_pick([0.30, -0.05, 0.15], replace=True, arm="right")
    assert side == "right"


def _one_arm_steps(studio, kind):
    q = {s: studio.home[s].copy() for s in config.SIDES}
    q["right"][3] -= 0.3
    q["left"][3] -= 0.3
    if kind == "joint":
        studio.add_joint_step("right up", q, OPEN, 1.0, arm="right")
        studio.add_joint_step("left up", q, {"left": 0.0, "right": 1.0}, 1.5, arm="left")
    else:
        for s, d in (("right", 1.0), ("left", 1.5)):
            p0 = studio.arms[s].fk(studio.home[s])
            studio.add_line_step(f"{s} fwd", s, pin.SE3(p0.rotation, p0.translation + [0.05, 0, 0.03]), OPEN, d)
    return q


def test_merge_two_joint_steps_of_different_arms(studio):
    q = _one_arm_steps(studio, "joint")
    studio.merge_with_next(0)
    assert len(studio.intents) == 1
    it = studio.intents[0]
    assert it.arm == "both" and it.duration == 1.5 and it.hand_end["left"] == 0.0
    for s in config.SIDES:
        assert abs(it.built["traj"][s][-1][3] - q[s][3]) < 1e-4          # both arms moved in the one step


def test_merge_two_line_steps_of_different_arms(studio):
    _one_arm_steps(studio, "line")
    studio.merge_with_next(0)
    it = studio.intents[0]
    assert it.kind == "line" and it.arm == "both" and set(editor.targets_of(it)) == set(config.SIDES)


def test_merge_refuses_same_arm_or_mixed(studio):
    build_example(studio)          # 0 raise (joint, both), 1 pre-grasp (joint, right), 2 approach (line, right)
    with pytest.raises(editor.StepError, match="both move"):
        studio.merge_with_next(0)                  # raise moves the right arm too
    with pytest.raises(editor.StepError, match="cannot merge a joint step with a line step"):
        studio.merge_with_next(1)                  # joint + line
    assert len(studio.intents) == 5                # nothing changed


def test_saved_names_and_exists(studio):
    build_example(studio)
    studio.save("first")
    import time as _t
    _t.sleep(0.02)
    studio.save("second")
    names = studio.saved_names()
    assert names[:2] == ["second", "first"]                  # newest first
    assert studio.exists("first") and not studio.exists("nope")
