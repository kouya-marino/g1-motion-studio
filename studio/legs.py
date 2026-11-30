"""Leg kinematics of the Whole body tab (simulation only): feet flat on the floor, pelvis moved above them.

One reduced Pinocchio model per leg (6 joints, hip pitch .. ankle roll, every other joint locked), rooted at
the pelvis like g1_core's arms. The SOLE frame of a foot is its ankle roll link moved to the middle of its
four sole corner spheres, on their underside (config.WB_SOLE_OFFSET): the point that stands on the floor.

The floor frame ("world"): the G1 standing at config.STANDING_LEGS with both soles flat on the floor at z = 0,
the pelvis straight above the middle of the feet at x = y = 0 (heading +x). At those measured angles the
URDF soles are tilted ~2.5 deg in the pelvis frame: standing, the pelvis leans forward that much, which is
what the IMU of a standing G1 shows. The two sole poses of this stance never change: a whole-body pose
only moves the pelvis above them (`Stance`).

For any leg angles, `Stance.fit` puts the pelvis where both feet best match the stance (the middle of the two
soles onto the middle of the stance) and reports how far each sole is off (shift, tilt): the feet "did not
move" when both are within config.WB_FOOT_MOVE_TOL and config.WB_MAX_SOLE_TILT_DEG.

Solving (damped least squares, as g1_core):
- `legs_for(pelvis)`: both legs for a pelvis pose in the floor frame (6D target per sole);
- `at_drop(legs, d)`: the pelvis lowered by d (m) from standing, its tilt and its spot above the feet kept;
- `keep_flat(legs, side, i, value)`: one joint set, the other five of that leg re-solved so the pelvis keeps
  its tilt (its heading may turn) with that sole where it was, then the other leg re-solved onto its sole.
Nothing here is ever sent to the robot.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pinocchio as pin

from core import config
from core import g1_core

Legs = Dict[str, np.ndarray]


def leg_joint_names(side: str):
    return [f"{side}_{j}_joint" for j in config.LEG_JOINT_SUFFIXES]


def copy_legs(legs) -> Legs:
    return {s: np.array(legs[s], dtype=float) for s in config.SIDES}


def standing_legs() -> Legs:
    return copy_legs(config.STANDING_LEGS)


def tilt_deg(R: np.ndarray) -> float:
    """Angle (deg) between a frame's z axis and the vertical."""
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _mid(A: pin.SE3, B: pin.SE3) -> pin.SE3:
    """Halfway between two poses (position average, rotation halfway along the geodesic)."""
    R = A.rotation @ pin.exp3(0.5 * pin.log3(A.rotation.T @ B.rotation))
    return pin.SE3(R, 0.5 * (A.translation + B.translation))


class LegKinematics:
    """FK / IK of one sole in the pelvis frame."""

    def __init__(self, side: str, full_model: Optional[pin.Model] = None):
        if side not in config.SIDES:
            raise ValueError(f"side must be one of {config.SIDES}")
        self.side = side
        full = full_model if full_model is not None else g1_core.load_full_model()
        names = leg_joint_names(side)
        lock = [full.getJointId(n) for n in full.names[1:] if n not in names]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        got = list(self.model.names[1:])
        assert got == names, f"reduced {side} leg joints {got} != expected {names}"
        ankle = self.model.getFrameId(f"{side}_ankle_roll_link")
        af = self.model.frames[ankle]
        sole = af.placement * pin.SE3(np.eye(3), np.array(config.WB_SOLE_OFFSET, dtype=float))
        self.sole = self.model.addFrame(pin.Frame(f"{side}_sole", af.parentJoint, ankle, sole, pin.FrameType.OP_FRAME))
        self.data = self.model.createData()
        self.lower = self.model.lowerPositionLimit.copy()
        self.upper = self.model.upperPositionLimit.copy()

    def clip(self, q):
        return np.clip(q, self.lower, self.upper)

    def fk(self, q) -> pin.SE3:
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        return pin.SE3(self.data.oMf[self.sole])

    def solve(self, target: pin.SE3, q_init, max_iter: int = config.IK_MAX_ITER) -> Tuple[np.ndarray, bool]:
        """Damped least squares on log6(fk(q)^-1 * target) (LOCAL Jacobian) from q_init; q within limits.
        ok: within config.WB_IK_ACCEPT_POS and config.WB_IK_ACCEPT_ROT_DEG."""
        q = self.clip(np.asarray(q_init, dtype=float))
        lam = config.IK_DAMPING
        for _ in range(max_iter):
            pin.framesForwardKinematics(self.model, self.data, q)
            e = pin.log6(self.data.oMf[self.sole].actInv(target)).vector
            if np.linalg.norm(e) < config.IK_TOL:
                break
            J = pin.computeFrameJacobian(self.model, self.data, q, self.sole, pin.LOCAL)
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > config.IK_MAX_STEP:
                dq *= config.IK_MAX_STEP / n
            q = self.clip(q + dq)
        return q, self.reached(q, target)

    def reached(self, q, target: pin.SE3) -> bool:
        cur = self.fk(q)
        if np.linalg.norm(cur.translation - target.translation) > config.WB_IK_ACCEPT_POS:
            return False
        ang = np.degrees(np.linalg.norm(pin.log3(cur.rotation.T @ target.rotation)))
        return bool(ang <= config.WB_IK_ACCEPT_ROT_DEG)


class Fit:
    """Where the pelvis stands for some leg angles (`Stance.fit`): its pose in the floor frame and how far
    each sole is from its place in the stance."""

    def __init__(self, pelvis: pin.SE3, shift: Dict[str, float], tilt: Dict[str, float], soles: Dict[str, pin.SE3]):
        self.pelvis = pelvis                 # pelvis pose in the floor frame
        self.shift = shift                   # m, each sole's distance from its stance place
        self.tilt = tilt                     # deg, each sole's tilt against the floor
        self.soles = soles                   # sole poses in the floor frame

    @property
    def height(self) -> float:
        """Pelvis origin above the floor (m)."""
        return float(self.pelvis.translation[2])

    @property
    def rpy(self) -> Tuple[float, float, float]:
        return tuple(float(v) for v in pin.rpy.matrixToRpy(self.pelvis.rotation))

    def problem(self) -> Optional[str]:
        """None while both soles are flat and in place, else why not (plain words)."""
        for s in config.SIDES:
            if self.tilt[s] > config.WB_MAX_SOLE_TILT_DEG:
                return f"{s} sole tilted {self.tilt[s]:.1f} deg (max {config.WB_MAX_SOLE_TILT_DEG:g})"
        for s in config.SIDES:
            if self.shift[s] > config.WB_FOOT_MOVE_TOL:
                return (f"{s} foot moved {self.shift[s] * 100:.1f} cm "
                        f"(max {config.WB_FOOT_MOVE_TOL * 100:g} cm; both feet stay on their spots)")
        return None


class Stance:
    """Both legs and the fixed stance (the sole poses of the G1 standing at config.STANDING_LEGS)."""

    def __init__(self, full_model: Optional[pin.Model] = None):
        full = full_model if full_model is not None else g1_core.load_full_model()
        self.legs = {s: LegKinematics(s, full) for s in config.SIDES}
        stand = standing_legs()
        soles_p = {s: self.legs[s].fk(stand[s]) for s in config.SIDES}     # pelvis frame
        mid_p = _mid(soles_p["left"], soles_p["right"])
        # floor frame: the middle of the soles flat on z = 0 (heading kept), pelvis above x = y = 0
        mid_w_rot = _rz(yaw_of(mid_p.rotation))
        R_wp = mid_w_rot @ mid_p.rotation.T
        p_mid_w = R_wp @ mid_p.translation                  # middle of the soles, pelvis at the origin
        self.pelvis_stand = pin.SE3(R_wp, np.array([0.0, 0.0, -p_mid_w[2]]))
        # the soles as they stand (each ~0.5 deg rolled outward at the measured angles: inside the tolerance)
        self.soles = {s: self.pelvis_stand * soles_p[s] for s in config.SIDES}
        self.mid = _mid(self.soles["left"], self.soles["right"])
        self.stand_height = float(self.pelvis_stand.translation[2])

    # ── where the pelvis is ──
    def soles_in_pelvis(self, legs) -> Dict[str, pin.SE3]:
        return {s: self.legs[s].fk(legs[s]) for s in config.SIDES}

    def fit(self, legs) -> Fit:
        """The pelvis placed so the middle of the two soles lands on the middle of the stance."""
        sp = self.soles_in_pelvis(legs)
        pelvis = self.mid * _mid(sp["left"], sp["right"]).inverse()
        soles = {s: pelvis * sp[s] for s in config.SIDES}
        shift = {s: float(np.linalg.norm(soles[s].translation - self.soles[s].translation)) for s in config.SIDES}
        tilt = {s: tilt_deg(soles[s].rotation) for s in config.SIDES}
        return Fit(pelvis, shift, tilt, soles)

    def drop(self, legs) -> float:
        """How far the pelvis is below standing (m)."""
        return self.stand_height - self.fit(legs).height

    # ── solving ──
    def legs_for(self, pelvis: pin.SE3, legs_init=None) -> Tuple[Legs, bool]:
        """Both legs for a pelvis pose in the floor frame, warm-started from legs_init (default standing)."""
        init = copy_legs(legs_init) if legs_init is not None else standing_legs()
        out, ok = {}, True
        for s in config.SIDES:
            out[s], ok_s = self.legs[s].solve(pelvis.actInv(self.soles[s]), init[s])
            ok = ok and ok_s
        return out, ok

    def at_drop(self, legs, d: float) -> Tuple[Legs, bool]:
        """Legs with the pelvis d metres below standing, its tilt, heading and spot above the feet kept."""
        p = self.fit(legs).pelvis
        t = p.translation.copy()
        t[2] = self.stand_height - float(d)
        return self.legs_for(pin.SE3(p.rotation, t), legs)

    def keep_flat(self, legs, side: str, i: int, value: float, max_iter: int = 100) -> Tuple[Legs, bool]:
        """Joint i of `side` set to `value`; the other five joints of that leg re-solved (smallest change) so
        the pelvis keeps its tilt with this sole where it is, then the other leg re-solved onto its sole.
        ok = both soles back on their spots (the result is returned either way)."""
        legs = copy_legs(legs)
        before = self.fit(legs)
        up = before.pelvis.rotation[:, 2]                    # pelvis z axis in the floor frame: kept
        leg = self.legs[side]
        sole_w = self.soles[side]
        q = legs[side].copy()
        q[i] = float(np.clip(value, leg.lower[i], leg.upper[i]))
        free = [k for k in range(6) if k != i]

        def err(qq):
            R_wp = sole_w.rotation @ leg.fk(qq).rotation.T  # pelvis orientation with this sole flat in place
            return np.cross(R_wp[:, 2], up)

        h = 1e-6
        for _ in range(max_iter):
            e = err(q)
            if np.linalg.norm(e) < 1e-7:
                break
            J = np.empty((3, len(free)))
            for c, k in enumerate(free):
                dq = q.copy()
                dq[k] += h
                J[:, c] = (err(dq) - e) / h
            step = -J.T @ np.linalg.solve(J @ J.T + config.IK_DAMPING * np.eye(3), e)
            n = np.linalg.norm(step)
            if n > config.IK_MAX_STEP:
                step *= config.IK_MAX_STEP / n
            q[free] += step
            q = leg.clip(q)
        legs[side] = q
        pelvis = sole_w * leg.fk(q).inverse()
        other = next(o for o in config.SIDES if o != side)
        legs[other], ok_other = self.legs[other].solve(pelvis.actInv(self.soles[other]), legs[other])
        ok = ok_other and self.fit(legs).problem() is None
        return legs, ok

    def limits(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        return self.legs[side].lower, self.legs[side].upper


def preset_legs(stance: Stance, name: str) -> Tuple[Legs, bool]:
    """Legs of a preset (config.WB_PRESETS: pelvis drop in m) from standing."""
    return stance.at_drop(standing_legs(), config.WB_PRESETS[name])
