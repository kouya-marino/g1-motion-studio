"""Kinematics, natural-posture IK and minimum-jerk trajectories for the G1 arms.

One reduced Pinocchio model per arm (every non-arm joint locked at zero), rooted at the pelvis:
positions in metres in the pelvis frame, +x forward, +y left, +z up. Joints are mapped by name.
With the Inspire hand model the finger joints are locked too: the arm chain and the TCP
(config.TCP_OFFSET from wrist_yaw_link) are the same as in the hand-less model.
"""
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin

from core import config
from core import fingers


def arm_joint_names(side: str):
    return [f"{side}_{j}_joint" for j in config.ARM_JOINT_SUFFIXES]


def load_full_model(urdf: str = config.URDF_PATH) -> pin.Model:
    """The whole robot; with Inspire hands, each hand weighs config.HAND_MASS_KG (fingers.load_model)."""
    return fingers.load_model(urdf)


class ArmKinematics:
    """FK / IK of one arm's TCP (Inspire palm centre)."""

    def __init__(self, side: str, full_model: Optional[pin.Model] = None):
        if side not in config.SIDES:
            raise ValueError(f"side must be one of {config.SIDES}")
        self.side = side
        full = full_model if full_model is not None else load_full_model()
        names = arm_joint_names(side)
        lock = [full.getJointId(n) for n in full.names[1:] if n not in names]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        got = list(self.model.names[1:])
        assert got == names, f"reduced {side} arm joints {got} != expected {names}"

        wrist = self.model.getFrameId(f"{side}_wrist_yaw_link")
        wf = self.model.frames[wrist]
        tcp_in_joint = wf.placement * pin.SE3(np.eye(3), np.array(config.TCP_OFFSET, dtype=float))
        self.tcp = self.model.addFrame(
            pin.Frame(f"{side}_tcp", wf.parentJoint, wrist, tcp_in_joint, pin.FrameType.OP_FRAME))
        self.data = self.model.createData()
        self.lower = self.model.lowerPositionLimit.copy()
        self.upper = self.model.upperPositionLimit.copy()
        self.q_rest = np.array(config.Q_REST[side], dtype=float)

    def clip(self, q):
        return np.clip(q, self.lower, self.upper)

    def fk(self, q) -> pin.SE3:
        q = np.asarray(q, dtype=float)
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.tcp].copy()

    def _error(self, q, target: pin.SE3, position_only: bool):
        cur = self.fk(q)
        if position_only:
            return cur.rotation.T @ (target.translation - cur.translation)   # in the TCP (LOCAL) frame
        return pin.log6(cur.actInv(target)).vector

    def _dls(self, target: pin.SE3, q, position_only: bool, max_iter: int, tol: float,
             posture_gain: float) -> Tuple[np.ndarray, bool]:
        lam = config.IK_DAMPING
        eye = np.eye(self.model.nv)
        for _ in range(max_iter):
            e = self._error(q, target, position_only)   # also leaves FK in self.data for the Jacobian
            if np.linalg.norm(e) < tol:
                return q, True
            J = pin.computeFrameJacobian(self.model, self.data, q, self.tcp, pin.LOCAL)
            if position_only:
                J = J[:3]
            k = J.shape[0]
            J_pinv = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(k), np.eye(k))
            dq = J_pinv @ e
            if posture_gain:
                # Posture pull through the EXACT null-space projector (undamped pseudo-inverse): with
                # the damped one, (I - J_pinv J) leaks into the task and the hand misses the target.
                N = eye - np.linalg.pinv(J, rcond=1e-6) @ J
                dq = dq + N @ (posture_gain * (self.q_rest - q))
            n = np.linalg.norm(dq)
            if n > config.IK_MAX_STEP:
                dq *= config.IK_MAX_STEP / n
            q = self.clip(q + dq)
        return q, self.accurate(q, target, position_only)

    def accurate(self, q, target: pin.SE3, position_only: bool = False) -> bool:
        """Within IK_ACCEPT_POS / IK_ACCEPT_ROT_DEG of the target. Near a singularity the 1e-4 stop
        tolerance can take more than the iteration budget while the pose is already sub-millimetre."""
        cur = self.fk(q)
        if np.linalg.norm(cur.translation - target.translation) > config.IK_ACCEPT_POS:
            return False
        if position_only:
            return True
        ang = np.linalg.norm(pin.log3(cur.rotation.T @ target.rotation))
        return bool(np.degrees(ang) <= config.IK_ACCEPT_ROT_DEG)

    def solve(self, target: pin.SE3, q_init, position_only: bool = False,
              max_iter: int = config.IK_MAX_ITER, tol: float = config.IK_TOL,
              posture_gain: float = config.POSTURE_GAIN) -> Tuple[np.ndarray, bool]:
        """Damped least squares on the 6D error log6(fk(q)^-1 * target) (LOCAL Jacobian), warm-started
        from q_init, with a null-space pull toward the rest pose. Returns (q, ok); q within limits.

        The posture term never costs convergence: it can walk a joint into its limit, where clipping
        breaks the null-space property. If the pulled solve misses, a posture-free solve finishes
        from where it stopped, then (if needed) from q_init."""
        q0 = self.clip(np.asarray(q_init, dtype=float))
        q, ok = self._dls(target, q0, position_only, max_iter, tol, posture_gain)
        if ok or not posture_gain:
            return q, ok
        q, ok = self._dls(target, q, position_only, max_iter, tol, 0.0)
        if ok:
            return q, ok
        return self._dls(target, q0, position_only, max_iter, tol, 0.0)


class G1Arms:
    """Both arms; built once (loading the URDF takes a moment)."""

    def __init__(self):
        full = load_full_model()
        self.arms: Dict[str, ArmKinematics] = {s: ArmKinematics(s, full) for s in config.SIDES}

    def __getitem__(self, side) -> ArmKinematics:
        return self.arms[side]


# ── Trajectories ──────────────────────────────────────────────────────────────────────────────

def n_samples(duration: float, rate: int = config.TRAJ_RATE) -> int:
    """Samples for a step of `duration` seconds, both ends included."""
    return max(2, int(round(duration * rate)) + 1)


def min_jerk(n: int) -> np.ndarray:
    """s(t) = 10t^3 - 15t^4 + 6t^5 on n samples of t in [0, 1] (zero velocity/acceleration at both ends)."""
    t = np.linspace(0.0, 1.0, n)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def min_jerk_value(t: float) -> float:
    """s(t) for one t in [0, 1] (clipped)."""
    t = min(max(float(t), 0.0), 1.0)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def joint_traj(q0, q1, n: int) -> np.ndarray:
    """Joint-space minimum-jerk interpolation; q0/q1 of any shape, result (n, *shape)."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    s = min_jerk(n).reshape((n,) + (1,) * q0.ndim)
    return q0 + s * (q1 - q0)


def line_traj(arm: ArmKinematics, q0, target: pin.SE3, n: int) -> Optional[np.ndarray]:
    """Straight-line TCP path from fk(q0) to `target` with minimum-jerk timing; rotation by
    exp3(s * log3(R0^T R1)). IK per sample, warm-started from the previous one. Returns (n, 7), or
    None if a sample fails or a joint jumps more than MAX_SAMPLE_JUMP (IK branch flip)."""
    q0 = np.asarray(q0, dtype=float)
    start = arm.fk(q0)
    p0, p1 = start.translation, target.translation
    R0, R1 = start.rotation, target.rotation
    w = pin.log3(R0.T @ R1)
    out = np.empty((n, 7))
    out[0] = q0
    q = q0
    for i, s in enumerate(min_jerk(n)[1:], start=1):
        pose = pin.SE3(R0 @ pin.exp3(s * w), p0 + s * (p1 - p0))
        q_next, ok = arm.solve(pose, q)
        if not ok or np.max(np.abs(q_next - q)) > config.MAX_SAMPLE_JUMP:
            return None
        out[i] = q = q_next
    return out


def max_speed(traj, duration: float) -> float:
    """Peak joint speed (rad/s) of a trajectory sampled evenly over `duration`."""
    traj = np.asarray(traj, dtype=float)
    if len(traj) < 2 or duration <= 0:
        return 0.0
    dt = duration / (len(traj) - 1)
    return float(np.max(np.abs(np.diff(traj, axis=0))) / dt)


def se3_from(pos: Sequence[float], wxyz: Sequence[float]) -> pin.SE3:
    w, x, y, z = wxyz
    return pin.SE3(pin.Quaternion(w, x, y, z).normalized().toRotationMatrix(), np.asarray(pos, dtype=float))


def wxyz_of(M: pin.SE3):
    q = pin.Quaternion(M.rotation)
    return [q.w, q.x, q.y, q.z]
