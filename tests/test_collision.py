"""collision.py: neutral/rest clear, hand into the torso flagged, timing. No robot needed."""
import time

import numpy as np
import pinocchio as pin
import pytest

from core import collision
from core import config
from core import g1_core as gc


@pytest.fixture(scope="module")
def cc():
    return collision.CollisionChecker()


@pytest.fixture(scope="module")
def arms():
    return gc.G1Arms()


REST = {s: np.array(config.Q_REST[s]) for s in config.SIDES}


def test_pairs_and_hands_loaded(cc):
    # Was test_pairs_and_capsules_loaded: with the hand model (default) the hand is its 13 links' hulls
    # (palm + 12 finger links), not one capsule; MOTION_STUDIO_HANDS=0 keeps the capsule.
    names = {o.name for o in cc.geom.geometryObjects}
    if config.HANDS_MODEL:
        assert {len(cc.hand_parts[s]) for s in config.SIDES} == {13}
        assert {"L_hand_base_link_0", "R_index_intermediate_0"} <= names
        assert {cc._name(g) for g in cc.hand_parts["right"]} >= {"right_inspire_hand (palm)",
                                                                  "right_inspire_hand (thumb)"}
    else:
        assert {"left_inspire_hand", "right_inspire_hand"} <= names
    assert cc.n_pairs > 100


def test_neutral_and_rest_are_clear(cc):
    assert cc.check({s: np.zeros(7) for s in config.SIDES}) is None
    assert cc.check(REST) is None


def test_hand_pushed_into_torso_is_flagged(cc, arms):
    a = arms["right"]
    target = pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25]))   # chest centre
    q, ok = a.solve(target, a.q_rest, position_only=True)
    assert ok
    hit = cc.check({"left": REST["left"], "right": q})
    assert hit is not None and "torso_link" in hit


def test_forward_reach_is_clear(cc, arms):
    a = arms["right"]
    target = pin.SE3(a.fk(a.q_rest).rotation, np.array([0.30, -0.15, 0.10]))
    q, ok = a.solve(target, a.q_rest, position_only=True)
    assert ok and cc.check({"left": REST["left"], "right": q}) is None


def test_check_traj_reports_fraction(cc, arms):
    a = arms["right"]
    target = pin.SE3(a.fk(a.q_rest).rotation, np.array([0.05, 0.0, 0.25]))
    q_bad, _ = a.solve(target, a.q_rest, position_only=True)
    tr = {"left": np.tile(REST["left"], (51, 1)), "right": gc.joint_traj(REST["right"], q_bad, 51)}
    hit, frac = cc.check_traj(tr)
    assert hit is not None and 0.0 < frac <= 1.0


def test_env_box_is_checked(arms):
    a = arms["right"]
    target = pin.SE3(a.fk(a.q_rest).rotation, np.array([0.30, -0.15, 0.10]))
    q, _ = a.solve(target, a.q_rest, position_only=True)
    table = [{"center": [0.30, -0.15, 0.05], "size": [0.4, 0.4, 0.05]}]      # under the hand
    cc_box = collision.CollisionChecker(env_boxes=table)
    hit = cc_box.check({"left": REST["left"], "right": q})
    assert hit is not None and "env_box_0" in hit


def test_timing_under_10ms(cc, arms):
    rng = np.random.default_rng(0)
    poses = [{s: rng.uniform(arms[s].lower, arms[s].upper) for s in config.SIDES} for _ in range(100)]
    t = time.perf_counter()
    for p in poses:
        cc.check(p)
    ms = (time.perf_counter() - t) / len(poses) * 1000
    print(f"collision check: {ms:.2f} ms/pose")
    assert ms < 10.0
