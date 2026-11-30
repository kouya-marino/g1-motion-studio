"""legs.py: the stance, feet kept flat, presets, squat depth limit. No robot needed."""
import numpy as np
import pinocchio as pin
import pytest

from core import config
from core import g1_core as gc
from studio import legs as lg


@pytest.fixture(scope="module")
def stance():
    return lg.Stance(gc.load_full_model())


def _rot_deg(A, B):
    return float(np.degrees(np.linalg.norm(pin.log3(A.rotation.T @ B.rotation))))


@pytest.mark.parametrize("side", config.SIDES)
def test_joint_order(stance, side):
    assert list(stance.legs[side].model.names[1:]) == lg.leg_joint_names(side)


def test_standing_fits_exactly(stance):
    """Standing = the stance: soles on their spots, ~0.5 deg rolled (inside 2 deg), pelvis 0.761 m up (the URDF
    soles at the G1's measured leg angles), leaning ~2.5 deg forward."""
    f = stance.fit(lg.standing_legs())
    assert f.problem() is None
    assert max(f.shift.values()) < 1e-9
    assert max(f.tilt.values()) < 1.0
    assert f.height == pytest.approx(0.761, abs=0.003)
    assert np.degrees(f.rpy[1]) == pytest.approx(2.5, abs=0.3)
    assert abs(f.pelvis.translation[0]) < 1e-9 and abs(f.pelvis.translation[1]) < 1e-9
    for s in config.SIDES:
        assert abs(stance.soles[s].translation[2]) < 1e-3          # soles on the floor


@pytest.mark.parametrize("side", config.SIDES)
def test_ik_round_trip(stance, side):
    leg = stance.legs[side]
    rng = np.random.default_rng(5 if side == "left" else 6)
    base = lg.standing_legs()[side]
    for _ in range(50):
        q_true = leg.clip(base + rng.uniform(-0.4, 0.4, 6))
        target = leg.fk(q_true)
        q, ok = leg.solve(target, q_true + rng.uniform(-0.1, 0.1, 6))
        assert ok
        assert np.linalg.norm(leg.fk(q).translation - target.translation) < 1e-3
        assert _rot_deg(leg.fk(q), target) < 0.5


def test_drop_keeps_feet_flat_and_pelvis_tilt(stance):
    stand = stance.fit(lg.standing_legs())
    for d in (0.0, 0.05, 0.1, 0.15):
        legs, ok = stance.at_drop(lg.standing_legs(), d)
        f = stance.fit(legs)
        assert ok and f.problem() is None
        assert f.height == pytest.approx(stand.height - d, abs=1e-3)
        assert _rot_deg(f.pelvis, stand.pelvis) < 0.5
        assert np.linalg.norm(f.pelvis.translation[:2]) < 1e-3       # straight down, above the same spot
    legs, _ = stance.at_drop(lg.standing_legs(), 0.0)
    for s in config.SIDES:
        assert np.allclose(legs[s], config.STANDING_LEGS[s], atol=1e-4)


def test_presets_reachable_squat_depth_limited_by_the_ankle(stance):
    """Half and deep squat are reached; past ~0.18 m the ankle pitch is at its limit (pelvis tilt kept)."""
    for name in config.WB_PRESETS:
        legs, ok = lg.preset_legs(stance, name)
        assert ok, name
        assert stance.fit(legs).problem() is None
    legs, ok = stance.at_drop(lg.standing_legs(), 0.19)
    assert not ok
    assert legs["left"][4] == pytest.approx(stance.legs["left"].lower[4])   # ankle pitch at its lower limit
    assert config.WB_PRESETS["Deep squat"] < 0.18 < config.WB_DROP_MAX + 1e-9


@pytest.mark.parametrize("side,i,value", [("left", 0, -0.55), ("right", 0, -0.2), ("left", 1, 0.08),
                                          ("right", 2, -0.15), ("left", 3, 0.9)])
def test_keep_flat_moves_one_joint_feet_stay(stance, side, i, value):
    before = stance.fit(lg.standing_legs())
    legs, ok = stance.keep_flat(lg.standing_legs(), side, i, value)
    f = stance.fit(legs)
    assert ok
    assert legs[side][i] == pytest.approx(value)
    assert f.problem() is None and max(f.shift.values()) < 1e-3
    # the pelvis keeps its tilt (only its heading may turn)
    assert np.degrees(np.arccos(np.clip(f.pelvis.rotation[:, 2] @ before.pelvis.rotation[:, 2], -1, 1))) < 0.2


def test_moving_a_joint_without_keep_flat_lifts_a_foot(stance):
    legs = lg.standing_legs()
    legs["left"][3] += 0.3                       # knee only
    assert stance.fit(legs).problem() is not None
