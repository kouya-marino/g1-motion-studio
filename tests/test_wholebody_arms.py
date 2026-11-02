"""Whole body tab, arms: hands in the floor frame, arm IK with the legs and waist of the pose, the arm joint
sliders, Move hand and the hand gizmo handler (panel without viser). No robot needed."""
import threading
import types

import numpy as np
import pinocchio as pin
import pytest

from core import config
from studio import editor
from core import g1_core as gc
from studio import legs as lg
from studio import wholebody as wb

ARMS = {"left": np.array([-0.4, 0.3, 0, 0.8, 0, 0, 0]), "right": np.array([-0.4, -0.3, 0, 0.8, 0, 0, 0])}


@pytest.fixture(scope="module")
def checker():
    return wb.Checker()


@pytest.fixture(scope="module")
def ik(checker):
    return wb.HandIK(checker)


def squat(checker, waist=(0.0, 0.0, 0.0)) -> wb.Pose:
    p = wb.Pose.standing()
    p.legs, ok = lg.preset_legs(checker.stance, "Deep squat")
    assert ok
    p.waist = np.array(waist, dtype=float)
    p.arms = {s: ARMS[s].copy() for s in config.SIDES}
    return p


def test_hand_in_floor_frame_matches_full_model(checker, ik):
    """pelvis_floor * W(waist) * fk_arm == the full model's TCP placed by the fitted pelvis."""
    p = squat(checker, waist=(0.3, 0.1, 0.2))
    m = checker.cc.model
    d = m.createData()
    pin.framesForwardKinematics(m, d, checker.balance.q_full(p.arms, p.legs, p.waist, p.hands))
    pelvis = checker.stance.fit(p.legs).pelvis
    for s in config.SIDES:
        tcp = d.oMf[m.getFrameId(f"{s}_wrist_yaw_link")] * pin.SE3(np.eye(3), np.array(config.TCP_OFFSET))
        assert np.allclose((pelvis * tcp).homogeneous, ik.hand(p, s).homogeneous, atol=1e-9)


def test_squat_lowers_the_hand_in_the_floor_frame(checker, ik):
    stand = wb.Pose.standing()
    stand.arms = {s: ARMS[s].copy() for s in config.SIDES}
    drop = checker.stance.drop(squat(checker).legs)
    dz = ik.hand(stand, "right").translation[2] - ik.hand(squat(checker), "right").translation[2]
    assert drop > 0.1 and abs(dz - drop) < 0.03          # the hand goes down with the pelvis (tilt aside)


@pytest.mark.parametrize("delta", [(-0.05, 0, 0), (0, 0.05, 0), (0, 0, 0.03), (0, -0.04, 0)])
def test_move_hand_in_a_squat_measured_in_the_floor_frame(checker, ik, delta):
    p = squat(checker, waist=(0.15, 0.0, 0.0))
    assert checker.frame(p).problem is None
    before = ik.hand(p, "right")
    q = ik.move(p, "right", delta)
    after = ik.hand(q, "right")
    assert np.allclose(after.translation - before.translation, delta, atol=1.5e-3)
    assert np.degrees(np.linalg.norm(pin.log3(before.rotation.T @ after.rotation))) < 1.0
    # only the right arm moved
    assert np.allclose(q.vector()[:22], p.vector()[:22]) and q.hands == p.hands


def test_move_hand_refused_out_of_reach(checker, ik):
    p = squat(checker)
    with pytest.raises(wb.WholeBodyError, match="out of reach"):
        ik.move(p, "right", (0.6, 0, 0))


def test_move_hand_refused_by_a_check(checker, ik):
    p = squat(checker)
    with pytest.raises(wb.WholeBodyError, match="collision"):     # right elbow into the torso
        ik.to_point(p, "right", ik.hand(p, "right").translation + [-0.1, 0.2, 0.0])


def test_to_point_keeps_the_orientation(checker, ik):
    p = squat(checker)
    target = ik.hand(p, "left").translation + np.array([-0.03, 0.02, 0.04])
    q = ik.to_point(p, "left", target)
    h = ik.hand(q, "left")
    assert np.linalg.norm(h.translation - target) < 1.5e-3
    assert np.allclose(h.rotation, ik.hand(p, "left").rotation, atol=2e-2)


def test_scene_and_floor_frames():
    p = np.array([0.3, -0.2, 0.8])
    assert np.allclose(wb.scene_of(p), p - [0, 0, config.PELVIS_HEIGHT])
    assert np.allclose(wb.floor_of(wb.scene_of(p)), p)


# ── the panel's handlers without viser ──

class Ctl:
    """A stand-in GUI control / gizmo: only attributes."""

    def __init__(self, value=None, **kw):
        self.value, self.visible = value, True
        self.__dict__.update(kw)


class FakeTimeline:
    """Stand-in timeline server: records what the panel publishes (channel -> states / playheads)."""

    def __init__(self):
        self.states, self.heads = {}, {}

    def publish(self, state, channel="arm"):
        self.states.setdefault(channel, []).append(state)

    def playhead(self, t, channel="arm"):
        self.heads.setdefault(channel, []).append(t)


def bare_panel(checker):
    """WholeBodyPanel with stand-in controls: only what the arm handlers use."""
    app = types.SimpleNamespace(lock=threading.RLock(), _robot_view=False, said=[], server=None,
                                timeline_server=FakeTimeline())
    app._say = app.said.append
    pnl = editor.WholeBodyPanel.__new__(editor.WholeBodyPanel)
    pnl.app = app
    pnl.wb = wb.WholeBodyStudio(checker)
    pnl.checker, pnl.stance, pnl.hand_ik = checker, checker.stance, pnl.wb.hand_ik
    pnl.pose = squat(checker)
    pnl.sel, pnl.view, pnl._syncing, pnl._playing, pnl._dragging = None, True, False, False, None
    pnl._last, pnl._labels = None, {}
    pnl.marker, pnl.pt_sel, pnl._pt_nodes = None, None, []
    pnl.drawn = []
    pnl._draw = lambda pose, chk: pnl.drawn.append(pose.copy())
    pnl._readout = lambda: None
    pnl._changed = lambda: None
    pnl._set_view = lambda on, draw=True: setattr(pnl, "view", on)
    pnl.hands_md = Ctl("")
    pnl.leg_sl = {s: [Ctl(0.0) for _ in range(6)] for s in config.SIDES}
    pnl.arm_sl = {s: [Ctl(0.0) for _ in range(7)] for s in config.SIDES}
    pnl.hand_sl = {s: Ctl(1.0) for s in config.SIDES}
    pnl.waist_sl = [Ctl(0.0) for _ in range(3)]
    pnl.down = Ctl(0.0)
    pnl.mv_side, pnl.mv_step = Ctl("right"), Ctl(2.0)
    pnl.gizmos = {s: Ctl(None, position=(0, 0, 0), wxyz=(1, 0, 0, 0)) for s in config.SIDES}
    return pnl


def test_arm_slider_sets_the_pose(checker):
    pnl = bare_panel(checker)
    pnl.arm_sl["left"][3].value = 1.1
    pnl._do(lambda: pnl._on_arm_joint("left", 3))
    assert pnl.pose.arms["left"][3] == pytest.approx(1.1)
    assert np.allclose(pnl.pose.arms["right"], ARMS["right"])
    assert pnl.drawn and pnl.drawn[-1].arms["left"][3] == pytest.approx(1.1)


def test_sliders_follow_the_pose(checker):
    pnl = bare_panel(checker)
    pnl._sync_controls()
    assert [c.value for c in pnl.arm_sl["right"]] == pytest.approx(list(ARMS["right"]))


def test_move_hand_button(checker):
    pnl = bare_panel(checker)
    before = pnl.hand_ik.hand(pnl.pose, "right").translation
    pnl._do(lambda: pnl._on_move_hand("-x"))
    assert np.allclose(pnl.hand_ik.hand(pnl.pose, "right").translation - before, (-0.02, 0, 0), atol=1.5e-3)
    assert pnl.arm_sl["right"][0].value == pytest.approx(pnl.pose.arms["right"][0])     # sliders follow
    pnl.mv_step.value = 60.0
    old = pnl.pose.copy()
    pnl._do(lambda: pnl._on_move_hand("+x"))
    assert "out of reach" in pnl.app.said[-1] and old.key() == pnl.pose.key()


def test_gizmo_drag_moves_the_hand_and_the_gizmo_follows(checker):
    pnl = bare_panel(checker)
    pnl._place_gizmos()
    g = pnl.gizmos["right"]
    hand = pnl.hand_ik.hand(pnl.pose, "right")
    assert np.allclose(g.position, wb.scene_of(hand.translation)) and g.visible
    target = hand.translation + np.array([-0.03, 0.0, 0.02])
    pnl._dragging = "right"
    g.position = wb.scene_of(target)
    pnl._on_gizmo("right")
    assert np.linalg.norm(pnl.hand_ik.hand(pnl.pose, "right").translation - target) < 1.5e-3
    assert np.allclose(g.position, wb.scene_of(target))         # the dragged gizmo is left alone
    pnl._on_gizmo_end("right")
    assert pnl._dragging is None
    assert np.allclose(g.position, wb.scene_of(pnl.hand_ik.hand(pnl.pose, "right").translation))


def test_gizmo_refused_keeps_the_pose_and_snaps_back(checker):
    pnl = bare_panel(checker)
    pnl._place_gizmos()
    old = pnl.pose.copy()
    g = pnl.gizmos["right"]
    g.position = wb.scene_of(pnl.hand_ik.hand(pnl.pose, "right").translation + np.array([0.8, 0, 0]))
    pnl._on_gizmo("right")
    assert pnl.pose.key() == old.key() and "not reached" in pnl.app.said[-1]
    g.position = wb.scene_of(pnl.hand_ik.hand(pnl.pose, "right").translation + [-0.1, 0.2, 0.0])
    pnl._on_gizmo("right")                                                      # elbow into the torso
    assert pnl.pose.key() == old.key() and "collision" in pnl.app.said[-1]
    pnl._on_gizmo_end("right")
    assert np.allclose(g.position, wb.scene_of(pnl.hand_ik.hand(old, "right").translation))


def test_gizmos_hidden_off_the_whole_body_view(checker):
    pnl = bare_panel(checker)
    pnl.view = False
    pnl._place_gizmos()
    assert not any(g.visible for g in pnl.gizmos.values())
    pnl.view, pnl.app._robot_view = True, True
    pnl._place_gizmos()
    assert not any(g.visible for g in pnl.gizmos.values())


def test_gizmo_drag_phases(checker):
    pnl = bare_panel(checker)
    pnl._place_gizmos()
    g = pnl.gizmos["left"]
    target = pnl.hand_ik.hand(pnl.pose, "left").translation + np.array([-0.02, 0.0, 0.02])
    pnl._on_gizmo_event("left", "start")
    assert pnl._dragging == "left"
    g.position = wb.scene_of(target)
    pnl._on_gizmo_event("left", "update")
    pnl._on_gizmo_event("left", "end")
    assert pnl._dragging is None
    assert np.linalg.norm(pnl.hand_ik.hand(pnl.pose, "left").translation - target) < 1.5e-3
