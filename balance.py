"""Center of mass and static balance (display only).

Whole-robot CoM from the URDF masses (Pinocchio) for a pose of the arms, legs and waist, and the
support area under the feet: the convex hull of the sole corner spheres of both feet. The margin is
the distance from the CoM's floor shadow to the nearest edge of that area (negative = outside).
The URDF has no Inspire hands (about 0.5 kg each), so the real CoM sits slightly further out.
"""
import threading
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin

import config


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
    def __init__(self, model: pin.Model, geom: pin.GeometryModel):
        self.model, self.geom = model, geom
        self.data = model.createData()
        self.gdata = pin.GeometryData(geom)
        self.mass = pin.computeTotalMass(model)
        self._soles = [i for i, o in enumerate(geom.geometryObjects) if "ankle_roll_link" in o.name]
        self._lock = threading.Lock()             # the editor's live view calls in from another thread

    def q_full(self, arms: Dict[str, Sequence[float]], legs: Optional[Dict[str, Sequence[float]]] = None,
               waist: Optional[Sequence[float]] = None) -> np.ndarray:
        q = pin.neutral(self.model)
        legs = legs or config.STANDING_LEGS

        def put(name, v):
            q[self.model.joints[self.model.getJointId(name)].idx_q] = v
        for s in config.SIDES:
            for suffix, v in zip(config.ARM_JOINT_SUFFIXES, arms[s]):
                put(f"{s}_{suffix}_joint", v)
            for suffix, v in zip(config.LEG_JOINT_SUFFIXES, legs[s]):
                put(f"{s}_{suffix}_joint", v)
        for name, v in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), waist or (0, 0, 0)):
            put(name, v)
        return q

    def evaluate(self, arms, legs=None, waist=None) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """(CoM xyz, support hull (k, 2), floor z, margin m) for a pose, pelvis frame."""
        q = self.q_full(arms, legs, waist)
        with self._lock:
            com = pin.centerOfMass(self.model, self.data, q).copy()
            pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
            corners = np.array([self.gdata.oMg[i].translation for i in self._soles])
        radius = float(getattr(self.geom.geometryObjects[self._soles[0]].geometry, "radius", 0.0))
        floor_z = float(corners[:, 2].min() - radius)
        hull = _hull(corners[:, :2])
        return com, hull, floor_z, margin(com[:2], hull)
