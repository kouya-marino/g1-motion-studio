"""balance.py: CoM, support area, margin."""
import numpy as np
import pytest

import balance
import collision
import config


@pytest.fixture(scope="module")
def bal():
    cc = collision.CollisionChecker()
    return balance.Balance(cc.model, cc.geom)


HOME = {s: np.array(config.HOME[s]) for s in config.SIDES}


def test_home_com_inside_support(bal):
    com, hull, floor_z, m = bal.evaluate(HOME)
    assert 25 < bal.mass < 40
    assert m > 0.02                                   # well inside the feet
    assert abs(floor_z + config.PELVIS_HEIGHT) < 0.02  # feet on the configured floor


def test_arm_forward_moves_com_forward(bal):
    reach = {"left": HOME["left"], "right": np.array([-1.2, -0.2, 0, 0.2, 0, 0, 0])}
    c0, _, _, m0 = bal.evaluate(HOME)
    c1, _, _, m1 = bal.evaluate(reach)
    assert c1[0] > c0[0]


def test_margin_sign():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    assert abs(balance.margin([0.5, 0.5], sq) - 0.5) < 1e-9
    assert balance.margin([1.5, 0.5], sq) < 0


def test_tilt_moves_the_margin(bal):
    """Leaning forward (IMU pitch > 0) moves the CoM's floor point forward along gravity."""
    up = bal.evaluate_tilted(HOME)
    lean = bal.evaluate_tilted(HOME, rpy=(0.0, 0.05, 0.0))
    assert abs(up["margin"] - bal.evaluate(HOME)[3]) < 1e-9
    assert lean["shadow"][0] > up["shadow"][0] and lean["margin"] != up["margin"]
    assert lean["poly"].shape[1] == 3


def test_parts_follow_the_waist(bal):
    """Whole-body FK: turning the waist moves the hands, not the feet."""
    names = ("right_wrist_yaw_link", "right_ankle_roll_link")
    a = bal.parts(HOME, names=names)
    b = bal.parts(HOME, waist=(0.3, 0.0, 0.0), names=names)
    assert np.linalg.norm(a[names[0]].translation - b[names[0]].translation) > 0.05
    assert np.linalg.norm(a[names[1]].translation - b[names[1]].translation) < 1e-9
