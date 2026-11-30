"""balance.py: CoM, support area, margin."""
import numpy as np
import pytest

from studio import balance
from core import collision
from core import config


@pytest.fixture(scope="module")
def bal():
    cc = collision.CollisionChecker()
    return balance.Balance(cc.model, cc.geom)


HOME = {s: np.array(config.HOME[s]) for s in config.SIDES}


def test_home_com_inside_support(bal):
    com, hull, floor_z, m = bal.evaluate(HOME)
    assert 25 < bal.mass < 40
    assert m > 0.02                                   # well inside the feet
    # The soles of the URDF at the G1's measured leg angles are 0.763 m below the pelvis. PELVIS_HEIGHT used to
    # be 0.76, taken from these angles, and this test checked the two agreed within 2 cm. It is now 0.708 m
    # (the G1's odometry, 2026-10-28) for the grid, the CoM view and the table, so the URDF soles end ~5.5 cm
    # under the configured floor: the known gap until a tape measurement settles it. Pin both numbers.
    assert floor_z == pytest.approx(-0.763, abs=0.005)
    assert config.PELVIS_HEIGHT == pytest.approx(0.708)
    assert 0.03 < -floor_z - config.PELVIS_HEIGHT < 0.07


def test_floor_z_puts_shadow_and_outline_on_the_configured_floor(bal):
    """The editor draws the upright model's CoM shadow and support outline on the floor grid."""
    soles = bal.evaluate_tilted(HOME)
    on_grid = bal.evaluate_tilted(HOME, floor_z=-config.PELVIS_HEIGHT)
    assert on_grid["floor_z"] == pytest.approx(-config.PELVIS_HEIGHT) == on_grid["shadow"][2]
    assert np.allclose(on_grid["poly"][:, 2], -config.PELVIS_HEIGHT)
    assert on_grid["soles_z"] == soles["floor_z"] == soles["soles_z"]
    assert on_grid["margin"] == soles["margin"]                       # the floor height never changes it
    assert bal.evaluate(HOME, floor_z=-config.PELVIS_HEIGHT)[2] == pytest.approx(-config.PELVIS_HEIGHT)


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


def test_evaluate_frames_batch(bal):
    """Whole body: one margin per frame, the same as evaluate_tilted (waist as an array is fine)."""
    frames = [{"arms": HOME}, {"arms": HOME, "waist": np.array([0.0, 0.0, 0.3]), "rpy": (0.0, 0.04)}]
    m = bal.evaluate_frames(frames)
    assert m.shape == (2,)
    assert m[0] == pytest.approx(bal.evaluate(HOME)[3])
    assert m[1] == pytest.approx(bal.evaluate_tilted(HOME, waist=np.array([0.0, 0.0, 0.3]), rpy=(0.0, 0.04))["margin"])
