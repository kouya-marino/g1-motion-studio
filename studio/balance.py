"""Center of mass and static balance (display only).

Whole-robot CoM from the URDF masses (Pinocchio) for a pose of the arms, legs and waist, and the
support area under the feet: the convex hull of the sole corner spheres of both feet. The margin is
the distance from the CoM's floor shadow to the nearest edge of that area (negative = outside).
With the Inspire hand model (config.HANDS_MODEL) the hands count with config.HAND_MASS_KG each (the model
comes from g1_core.load_full_model, e.g. CollisionChecker.model) and their fingers sit at the hand values
(`hands`, default open). The hand-less model has only Unitree's 0.17 kg rubber-hand stub per wrist.

The floor: the editor's upright model draws the CoM shadow and the support outline on the configured floor
(z = -config.PELVIS_HEIGHT, the floor grid) by passing floor_z. Without it they lie at the lowest sole point
of the URDF legs (0.763 m below the pelvis at config.STANDING_LEGS); the live view uses that and shifts the
model so the soles land on the floor. The margin does not depend on the floor height.
"""
import threading
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin

from core import config
from core import fingers as fingers_mod


def _hull(points: np.ndarray) -> np.ndarray:
    """2D convex hull (monotone chain), counter-clockwise."""
    pts = sorted(map(tuple, points))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def margin(point_xy: Sequence[float], hull: np.ndarray) -> float:
    """Signed distance (m) from a 2D point to a CCW convex polygon's edges: + inside, - outside."""
    p = np.asarray(point_xy, dtype=float)
    best = np.inf
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)        # inward normal for CCW
        best = min(best, float(np.dot(p - a, n)))
    return best


class Balance:
    def __init__(self, model: pin.Model, geom: pin.GeometryModel,
                 fingers: Optional["fingers_mod.Fingers"] = None):
        self.model, self.geom = model, geom
        self.fingers = fingers if fingers is not None else fingers_mod.Fingers()
        self.data = model.createData()
        self.gdata = pin.GeometryData(geom)
        self.mass = pin.computeTotalMass(model)
        self._soles = [i for i, o in enumerate(geom.geometryObjects) if "ankle_roll_link" in o.name]
        self._lock = threading.Lock()             # the editor's live view calls in from another thread

    def q_full(self, arms: Dict[str, Sequence[float]], legs: Optional[Dict[str, Sequence[float]]] = None,
               waist: Optional[Sequence[float]] = None, hands: Optional[Dict[str, float]] = None) -> np.ndarray:
        q = pin.neutral(self.model)
        legs = legs or config.STANDING_LEGS

        def put(name, v):
            q[self.model.joints[self.model.getJointId(name)].idx_q] = v
        for s in config.SIDES:
            for suffix, v in zip(config.ARM_JOINT_SUFFIXES, arms[s]):
                put(f"{s}_{suffix}_joint", v)
            for suffix, v in zip(config.LEG_JOINT_SUFFIXES, legs[s]):
                put(f"{s}_{suffix}_joint", v)
        for name, v in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"),
                           waist if waist is not None else (0, 0, 0)):
            put(name, v)
        return self.fingers.fill(self.model, q, hands)

    def evaluate(self, arms, legs=None, waist=None, floor_z: Optional[float] = None,
                 hands=None) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """(CoM xyz, support hull (k, 2), floor z, margin m) for a pose, pelvis frame, pelvis upright."""
        r = self.evaluate_tilted(arms, legs, waist, floor_z=floor_z, hands=hands)
        return r["com"], r["hull"], r["floor_z"], r["margin"]

    def evaluate_tilted(self, arms, legs=None, waist=None, rpy=None, floor_z: Optional[float] = None,
                        hands=None) -> dict:
        """CoM and support for a pose with the pelvis tilted by the IMU roll/pitch (yaw ignored).

        The margin is measured along gravity. Returned points are in the pelvis frame, so they draw on
        the upright model: com, shadow (the CoM's floor point along gravity), poly (k, 3 support outline);
        plus hull (k, 2) and floor_z in the gravity-aligned frame, margin (m, + inside) and rot (pelvis
        orientation: gravity-aligned from pelvis), soles_z (lowest sole point, gravity-aligned).
        floor_z: the floor height to draw on (gravity-aligned; e.g. -config.PELVIS_HEIGHT); None = soles_z.
        hands: {side: 0..1} finger pose (hand model only; None = open).
        """
        q = self.q_full(arms, legs, waist, hands)
        with self._lock:
            com = pin.centerOfMass(self.model, self.data, q).copy()
            pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
            corners = np.array([self.gdata.oMg[i].translation for i in self._soles])
        rot = pin.rpy.rpyToMatrix(float(rpy[0]), float(rpy[1]), 0.0) if rpy is not None else np.eye(3)
        com_w, corners_w = rot @ com, corners @ rot.T             # gravity-aligned, pelvis at the origin
        radius = float(getattr(self.geom.geometryObjects[self._soles[0]].geometry, "radius", 0.0))
        soles_z = float(corners_w[:, 2].min() - radius)
        floor_z = soles_z if floor_z is None else float(floor_z)
        hull = _hull(corners_w[:, :2])
        return {"com": com, "hull": hull, "floor_z": floor_z, "soles_z": soles_z,
                "margin": margin(com_w[:2], hull), "rot": rot,
                "shadow": rot.T @ np.array([com_w[0], com_w[1], floor_z]),
                "poly": np.column_stack([hull, np.full(len(hull), floor_z)]) @ rot}

    def evaluate_frames(self, frames: Sequence[dict]) -> np.ndarray:
        """Margins (m) of many whole-body frames, each {arms, legs, waist, rpy, hands} (the Whole body tab
        checks every compiled frame this way; rpy = the pelvis tilt that keeps the feet flat)."""
        return np.array([self.evaluate_tilted(f["arms"], f.get("legs"), f.get("waist"), f.get("rpy"),
                                              hands=f.get("hands"))["margin"] for f in frames])

    def parts(self, arms, legs=None, waist=None, names: Sequence[str] = (), hands=None) -> Dict[str, pin.SE3]:
        """Placement of named URDF links (pelvis frame) for a whole-body pose."""
        q = self.q_full(arms, legs, waist, hands)
        with self._lock:
            pin.framesForwardKinematics(self.model, self.data, q)
            return {n: pin.SE3(self.data.oMf[self.model.getFrameId(n)]) for n in names}
