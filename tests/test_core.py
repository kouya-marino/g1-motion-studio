"""g1_core: FK/IK round trips, limits, posture, trajectories. No robot needed."""
import numpy as np
import pinocchio as pin
import pytest

from core import config
from core import g1_core as gc


@pytest.fixture(scope="module")
def arms():
    return gc.G1Arms()


def _rot_err_deg(A, B):
    return float(np.degrees(np.linalg.norm(pin.log3(A.rotation.T @ B.rotation))))


@pytest.mark.parametrize("side", config.SIDES)
def test_joint_order_matches_spec(arms, side):
    assert list(arms[side].model.names[1:]) == gc.arm_joint_names(side)


@pytest.mark.parametrize("side", config.SIDES)
def test_ik_round_trip_200_poses(arms, side):
    """200 random reachable poses, solved from a nearby start (as the editor and line moves do)."""
    a = arms[side]
    rng = np.random.default_rng(1 if side == "left" else 2)
    for _ in range(200):
        q_true = rng.uniform(a.lower, a.upper)
        target = a.fk(q_true)
        q, ok = a.solve(target, q_true + rng.uniform(-0.3, 0.3, 7))
        got = a.fk(q)
        assert ok
        assert np.linalg.norm(got.translation - target.translation) < 1e-3
        assert _rot_err_deg(got, target) < 0.5


@pytest.mark.parametrize("side", config.SIDES)
def test_solution_respects_limits(arms, side):
    a = arms[side]
    rng = np.random.default_rng(3)
    for _ in range(50):
        target = pin.SE3(pin.exp3(rng.normal(size=3)), rng.uniform(-1.0, 1.0, 3))   # mostly unreachable
        q, _ = a.solve(target, a.q_rest, max_iter=50)
        assert np.all(q >= a.lower - 1e-9) and np.all(q <= a.upper + 1e-9)


@pytest.mark.parametrize("side", config.SIDES)
def test_posture_does_not_prevent_convergence(arms, side):
    """Same targets with and without the posture pull: the pull may change the elbow, never the result."""
    a = arms[side]
    rng = np.random.default_rng(4)
    for _ in range(50):
        q_true = rng.uniform(a.lower, a.upper)
        target = a.fk(q_true)
        start = q_true + rng.uniform(-0.3, 0.3, 7)
        _, ok_off = a.solve(target, start, posture_gain=0.0)
        _, ok_on = a.solve(target, start, posture_gain=config.POSTURE_GAIN)
        assert ok_on or not ok_off


def test_posture_pulls_toward_rest(arms):
    """For a position-only target the redundant DOFs settle nearer the rest pose with the pull on."""
    a = arms["right"]
    target = a.fk(a.q_rest + np.array([0.3, -0.2, 0.2, -0.3, 0, 0, 0]))
    start = a.q_rest + np.array([0.6, 0.4, -0.5, 0.2, 0.5, 0.3, -0.3])
    q_off, ok1 = a.solve(target, start, position_only=True, posture_gain=0.0)
    q_on, ok2 = a.solve(target, start, position_only=True, posture_gain=config.POSTURE_GAIN)
    assert ok1 and ok2
    assert np.linalg.norm(q_on - a.q_rest) < np.linalg.norm(q_off - a.q_rest)


def test_min_jerk_endpoints():
    """Fit the exact quintic to the samples, then check value, velocity and acceleration at both ends."""
    n = 51
    t = np.linspace(0.0, 1.0, n)
    p = np.polynomial.Polynomial.fit(t, gc.min_jerk(n), 5).convert()
    v, a = p.deriv(1), p.deriv(2)
    assert abs(p(0.0)) < 1e-9 and abs(p(1.0) - 1.0) < 1e-9
    for end in (0.0, 1.0):
        assert abs(v(end)) < 1e-6 and abs(a(end)) < 1e-6


def test_joint_traj_shape_and_ends():
    q0, q1 = np.zeros(7), np.ones(7)
    tr = gc.joint_traj(q0, q1, 51)
    assert tr.shape == (51, 7)
    assert np.allclose(tr[0], q0) and np.allclose(tr[-1], q1)


def test_line_traj_is_straight(arms):
    a = arms["right"]
    q0 = a.q_rest
    start = a.fk(q0)
    target = pin.SE3(start.rotation, start.translation + np.array([0.10, -0.05, 0.05]))
    tr = gc.line_traj(a, q0, target, gc.n_samples(2.0))
    assert tr is not None
    p0, p1 = start.translation, target.translation
    for q in tr:
        p = a.fk(q).translation
        # distance from the segment p0-p1
        d = np.linalg.norm(np.cross(p1 - p0, p0 - p)) / np.linalg.norm(p1 - p0)
        assert d < 1e-3
    assert np.linalg.norm(a.fk(tr[-1]).translation - p1) < 1e-3


def test_line_traj_unreachable_returns_none(arms):
    a = arms["right"]
    start = a.fk(a.q_rest)
    far = pin.SE3(start.rotation, start.translation + np.array([1.5, 0, 0]))
    assert gc.line_traj(a, a.q_rest, far, gc.n_samples(1.0)) is None


def test_max_speed():
    tr = np.zeros((11, 7))
    tr[:, 0] = np.linspace(0, 1, 11)       # 1 rad over 1 s, evenly
    assert abs(gc.max_speed(tr, 1.0) - 1.0) < 1e-9
