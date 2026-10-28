"""Self-collision checking for the G1 arms (detection only, no planning).

The full 29-DoF model with the URDF collision geometry, plus one capsule per wrist for the Inspire hand
(the URDF has no hand). Legs at G1's standing angles (config.STANDING_LEGS), waist at zero. A pose is rejected when an arm or hand comes
within COLLISION_MARGIN of the body (or of an optional ENV_BOXES box).

Scene obstacles (scene.py, e.g. the table top) are set with set_scene() / using_scene(): every arm link
and both hands must stay SCENE_MARGIN away from them. They are checked after the body, by every check()
and check_traj(), so every path that checks self-collision checks the scene too.
"""
import contextlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin

try:
    import coal
except ImportError:                       # older stacks ship it as hpp-fcl
    import hppfcl as coal

import config
import g1_core
import scene as scn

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

        self.scene_margin = config.SCENE_MARGIN
        self.scene = scn.Scene()
        self._obstacles: List[Tuple[scn.Box, object, pin.SE3]] = []

    # ── scene obstacles ──
    def set_scene(self, scene: "scn.Scene") -> None:
        """Obstacles to avoid from now on (an empty Scene() = body only)."""
        obs = []
        for b in scene.obstacles():
            obs.append((b, coal.Box(*[float(v) for v in b.size]),
                        pin.SE3(np.eye(3), np.array(b.center, dtype=float))))
        self.scene, self._obstacles = scene, obs

    @contextlib.contextmanager
    def using_scene(self, scene: "scn.Scene"):
        """Check against `scene` inside the with block, then the previous scene again."""
        old = self.scene
        self.set_scene(scene)
        try:
            yield self
        finally:
            self.set_scene(old)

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

    def _part(self, gid: int) -> str:
        """Readable name of a moving part: "right hand", "right elbow link"."""
        n = self._name(gid)
        if n.endswith(HAND_SUFFIX):
            return f"{n[:-len(HAND_SUFFIX)]} hand"
        return n.replace("_", " ")

    def _scene_hit(self) -> Optional[str]:
        """The moving part closest to a scene obstacle, if within scene_margin (placements current)."""
        if not self._obstacles:
            return None
        req = coal.CollisionRequest()
        req.security_margin = self.scene_margin
        dreq = coal.DistanceRequest()
        worst = None
        for gid in sorted(self.moving):
            g = self.geom.geometryObjects[gid].geometry
            M = self.gdata.oMg[gid]
            for box, shape, pose in self._obstacles:
                res = coal.CollisionResult()
                if coal.collide(g, M, shape, pose, req, res) == 0:
                    continue
                dres = coal.DistanceResult()
                d = coal.distance(g, M, shape, pose, dreq, dres)
                if worst is None or d < worst[0]:
                    worst = (d, gid, box)
        if worst is None:
            return None
        d, gid, box = worst
        lim = f"(min {self.scene_margin * 100:.0f} cm)"
        if d <= 1e-4:
            return f"{self._part(gid)} touches {box.label} {lim}"
        cm = math.floor(d * 1000) / 10                  # rounded down: never shows the limit itself
        return f"{self._part(gid)} {cm:.1f} cm from {box.label} {lim}"

    def check(self, q_arms: Dict[str, Sequence[float]], body: bool = True) -> Optional[str]:
        """None if the pose is clear, else "linkA <-> linkB" (first pair within the margin) or, for a
        scene obstacle, e.g. "right hand 1.2 cm from the table top (min 2 cm)". body=False: scene only."""
        q = _q_full(self.model, q_arms)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
        if not body or not pin.computeCollisions(self.geom, self.gdata, True):
            return self._scene_hit()
        for k, res in enumerate(self.gdata.collisionResults):
            if res.isCollision():
                cp = self.geom.collisionPairs[k]
                return f"{self._name(cp.first)} <-> {self._name(cp.second)}"
        return "collision"

    def check_traj(self, traj: Dict[str, np.ndarray], body: bool = True) -> Tuple[Optional[str], float]:
        """Check every sample of {side: (n, 7)}. Returns (pair or None, fraction of the step where hit).
        body=False: the scene obstacles only."""
        n = len(next(iter(traj.values())))
        if not body and not self._obstacles:
            return None, 1.0
        for i in range(n):
            hit = self.check({s: traj[s][i] for s in traj}, body)
            if hit:
                return hit, i / max(n - 1, 1)
        return None, 1.0
