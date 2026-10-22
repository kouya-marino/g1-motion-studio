"""Self-collision checking for the G1 arms (detection only, no planning).

The full 29-DoF model with the URDF collision geometry, plus one capsule per wrist for the Inspire hand
(the URDF has no hand). Legs at G1's standing angles (config.STANDING_LEGS), waist at zero. A pose is rejected when an arm or hand comes
within COLLISION_MARGIN of the body (or of an optional ENV_BOXES box).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin

try:
    import coal
except ImportError:                       # older stacks ship it as hpp-fcl
    import hppfcl as coal

import config
import g1_core

HAND_SUFFIX = "_inspire_hand"


def _q_full(model: pin.Model, q_arms: Dict[str, Sequence[float]]) -> np.ndarray:
    """Full configuration: the given arms, G1's standing legs, waist at zero."""
    q = pin.neutral(model)
    for side, vals in config.STANDING_LEGS.items():
        for suffix, v in zip(config.LEG_JOINT_SUFFIXES, vals):
            q[model.joints[model.getJointId(f"{side}_{suffix}_joint")].idx_q] = v
    for side, vals in q_arms.items():
        for name, v in zip(g1_core.arm_joint_names(side), vals):
            q[model.joints[model.getJointId(name)].idx_q] = v
    return q


class CollisionChecker:
    def __init__(self, urdf: str = config.URDF_PATH, margin: float = config.COLLISION_MARGIN,
                 env_boxes: Optional[List[dict]] = None):
        self.model = pin.buildModelFromUrdf(urdf)
        self.geom = pin.buildGeomFromUrdf(self.model, urdf, pin.COLLISION, config.MESH_DIR)
        if self.geom.ngeoms == 0:
            raise RuntimeError(f"no collision geometry loaded from {urdf}")
        self.margin = margin

        arm_joints = {self.model.getJointId(n) for s in config.SIDES for n in g1_core.arm_joint_names(s)}
        self.hand_ids = {}
        for side in config.SIDES:
            self.hand_ids[side] = self._add_hand_capsule(side)
        self.env_ids = [self._add_box(i, b) for i, b in enumerate(env_boxes if env_boxes is not None
                                                                   else config.ENV_BOXES)]
        moving = {i for i, o in enumerate(self.geom.geometryObjects) if o.parentJoint in arm_joints}
        moving |= set(self.hand_ids.values())
        self.moving = moving

        self.geom.addAllCollisionPairs()
        data = self.model.createData()
        gdata = pin.GeometryData(self.geom)
        q0 = _q_full(self.model, {})              # neutral arms, standing legs
        pin.updateGeometryPlacements(self.model, data, self.geom, gdata, q0)

        keep = []
        for cp in self.geom.collisionPairs:
            a, b = cp.first, cp.second
            ga, gb = self.geom.geometryObjects[a], self.geom.geometryObjects[b]
            if a not in moving and b not in moving:
                continue                                      # body vs body: never changes
            if self._hops(ga.parentJoint, gb.parentJoint) <= 2:
                continue                                      # same, adjacent or 2 apart (e.g. elbow-wrist
                                                              # pitch over the short wrist-roll link)
            if (a in self.env_ids or b in self.env_ids) and not (a in moving or b in moving):
                continue
            if a not in self.env_ids and b not in self.env_ids and self._touch(gdata, a, b):
                continue                                      # already in contact at the neutral pose
            keep.append(cp)
        self.geom.removeAllCollisionPairs()
        for cp in keep:
            self.geom.addCollisionPair(cp)
        self.n_pairs = len(keep)

        self.data = self.model.createData()
        self.gdata = pin.GeometryData(self.geom)
        for req in self.gdata.collisionRequests:
            req.security_margin = self.margin
            req.num_max_contacts = 1

    # ── construction helpers ──
    def _add_hand_capsule(self, side: str) -> int:
        frame = self.model.getFrameId(f"{side}_wrist_yaw_link")
        f = self.model.frames[frame]
        r, length = config.HAND_CAPSULE_RADIUS, config.HAND_CAPSULE_LENGTH
        # coal capsules lie along z; turn z onto the hand's +x and span [0, length] from the wrist.
        R = pin.utils.rotate("y", np.pi / 2)
        local = pin.SE3(R, np.array([length / 2, 0.0, 0.0]))
        obj = pin.GeometryObject(f"{side}{HAND_SUFFIX}", f.parentJoint, frame, f.placement * local,
                                 coal.Capsule(r, max(length - 2 * r, 1e-3)))
        return self.geom.addGeometryObject(obj)

    def _add_box(self, i: int, box: dict) -> int:
        obj = pin.GeometryObject(f"env_box_{i}", 0, 0, pin.SE3(np.eye(3), np.array(box["center"], float)),
                                 coal.Box(*[float(v) for v in box["size"]]))
        return self.geom.addGeometryObject(obj)

    def _hops(self, ja: int, jb: int) -> int:
        """Joints between two links when one is an ancestor of the other, else a large number."""
        for lo, hi in ((ja, jb), (jb, ja)):
            n, j = 0, lo
            while True:
                if j == hi:
                    return n
                if j == 0:
                    break
                j, n = self.model.parents[j], n + 1
        return 99

    def _touch(self, gdata, a: int, b: int) -> bool:
        """Within the margin at the neutral pose: such pairs are always that close, not a collision."""
        ga, gb = self.geom.geometryObjects[a], self.geom.geometryObjects[b]
        req = coal.CollisionRequest()
        req.security_margin = self.margin
        res = coal.CollisionResult()
        return coal.collide(ga.geometry, gdata.oMg[a], gb.geometry, gdata.oMg[b], req, res) > 0

    # ── checks ──
    def _name(self, gid: int) -> str:
        """Link name for URDF geometry (drop pinocchio's "_0" suffix); boxes and hands as named."""
        n = self.geom.geometryObjects[gid].name
        return n[:-2] if n.endswith("_0") and gid not in self.env_ids else n

    def check(self, q_arms: Dict[str, Sequence[float]]) -> Optional[str]:
        """None if the pose is clear, else "linkA <-> linkB" (first pair within the margin)."""
        q = _q_full(self.model, q_arms)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
        if not pin.computeCollisions(self.geom, self.gdata, True):
            return None
        for k, res in enumerate(self.gdata.collisionResults):
            if res.isCollision():
                cp = self.geom.collisionPairs[k]
                return f"{self._name(cp.first)} <-> {self._name(cp.second)}"
        return "collision"

    def check_traj(self, traj: Dict[str, np.ndarray]) -> Tuple[Optional[str], float]:
        """Check every sample of {side: (n, 7)}. Returns (pair or None, fraction of the step where hit)."""
        n = len(next(iter(traj.values())))
        for i in range(n):
            hit = self.check({s: traj[s][i] for s in traj})
            if hit:
                return hit, i / max(n - 1, 1)
        return None, 1.0
