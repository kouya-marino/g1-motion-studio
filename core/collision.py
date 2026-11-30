"""Self-collision checking for the G1 arms (detection only, no planning).

The full 29-DoF model with the URDF collision geometry. Legs at the G1's standing angles
(config.STANDING_LEGS), waist at zero. A pose is rejected when an arm or hand comes within
COLLISION_MARGIN of the body (or of an optional ENV_BOXES box).

The hand: with the Inspire hand model (config.HANDS_MODEL) its own links (palm and 12 finger links), each
as the convex hull of its mesh, placed at the finger pose of the hand value (fingers.py; check() takes
`hands`, default open). Pairs inside one hand and hand vs its own forearm (elbow and wrist links) are not
checked. With the hand-less model: one capsule per wrist (HAND_CAPSULE_*).

Speed: the hand links add ~930 pairs to ~430. A hand pair is only handed to coal when the bounding spheres of
its two shapes come within the margin; the answer is the same (tests/test_inspire_hands.py) at 3.8 instead of
9 ms per pose on the G1's Jetson (hand-less model: 2.9 ms).

Scene obstacles (scene.py, e.g. the table top) are set with set_scene() / using_scene(): every arm link
and both hands must stay SCENE_MARGIN away from them. They are checked after the body, by every check()
and check_traj(), so every path that checks self-collision checks the scene too.

Whole body (whole_body=True, the Whole body tab): every link below the pelvis moves (legs, waist, torso,
head, arms, hands); check() then takes the legs and the waist too, and set_obstacles() places obstacles
by any pose (the table is fixed on the floor while the pelvis moves). Pairs are chosen as for the arms:
not 2 joints apart or less, and not already in contact at the G1's standing pose. What the URDF allows for
the legs: hip, thigh (hip yaw link), shin (knee link) and ankle pitch link are meshes; a FOOT has no
shape, only its four 5 mm sole corner spheres, so foot vs foot or foot vs the other shin is not seen.
Pairs in contact while standing (e.g. the thighs against the pelvis) are never checked. floor_hit()
keeps every part except the feet and ankle pitch links above the floor.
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

from core import config
from core import fingers as fingers_mod
from core import g1_core
from core import scene as scn

HAND_SUFFIX = "_inspire_hand"
FOREARM = ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")   # a hand is not checked against these links
# Hand link name -> the word messages use ("right hand (index finger) 1.2 cm from the table top")
HAND_PART_WORDS = (("hand_base", "palm"), ("thumb", "thumb"), ("index", "index finger"),
                   ("middle", "middle finger"), ("ring", "ring finger"), ("pinky", "little finger"))
Hands = Optional[Dict[str, float]]


WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
FEET = ("ankle_pitch", "ankle_roll")      # links that may touch the floor (floor_hit)


def _q_full(model: pin.Model, q_arms: Dict[str, Sequence[float]],
            fingers: Optional["fingers_mod.Fingers"] = None, hands: Hands = None,
            legs: Optional[Dict[str, Sequence[float]]] = None, waist: Optional[Sequence[float]] = None) -> np.ndarray:
    """Full configuration: the given arms, the legs (default the G1's standing legs), the waist (default
    zero), fingers (if the model has them) at the hand values {side: 0..1} (default open)."""
    q = pin.neutral(model)
    for side, vals in (legs or config.STANDING_LEGS).items():
        for suffix, v in zip(config.LEG_JOINT_SUFFIXES, vals):
            q[model.joints[model.getJointId(f"{side}_{suffix}_joint")].idx_q] = v
    for name, v in zip(WAIST_JOINTS, waist if waist is not None else ()):
        q[model.joints[model.getJointId(name)].idx_q] = v
    for side, vals in q_arms.items():
        for name, v in zip(g1_core.arm_joint_names(side), vals):
            q[model.joints[model.getJointId(name)].idx_q] = v
    if fingers is not None:
        fingers.fill(model, q, hands)
    return q


def _hands_at(hands, i: int) -> Hands:
    """Hand values at sample i of {side: (n,) array or one number}; None stays None (open)."""
    if hands is None:
        return None
    out = {}
    for s, v in hands.items():
        a = np.asarray(v, dtype=float).reshape(-1)
        out[s] = float(a[min(i, len(a) - 1)])
    return out


def _convex_hull(geometry):
    """Convex hull of a mesh (coal BVH) as a coal.Convex; other shapes are returned unchanged."""
    if not hasattr(geometry, "vertices"):
        return geometry
    pts = coal.StdVec_Vec3s()
    pts.extend(list(np.asarray(geometry.vertices(), dtype=float)))
    return coal.Convex.convexHull(pts, True, "Qt")


class CollisionChecker:
    def __init__(self, urdf: str = config.URDF_PATH, margin: float = config.COLLISION_MARGIN,
                 env_boxes: Optional[List[dict]] = None, whole_body: bool = False):
        self.model = g1_core.load_full_model(urdf)          # hands at config.HAND_MASS_KG (balance.py uses it)
        self.geom = pin.buildGeomFromUrdf(self.model, urdf, pin.COLLISION, config.MESH_DIR)
        if self.geom.ngeoms == 0:
            raise RuntimeError(f"no collision geometry loaded from {urdf}")
        self.margin = margin
        self.whole_body = whole_body
        self.fingers = fingers_mod.Fingers(urdf)

        arm_joints = {self.model.getJointId(n) for s in config.SIDES for n in g1_core.arm_joint_names(s)}
        # hand geometry per side: the hand links' hulls (hand model) or one capsule (hand-less model)
        self.hand_parts: Dict[str, List[int]] = {}
        for side in config.SIDES:
            self.hand_parts[side] = (self._hand_hulls(side) if self.fingers.present
                                     else [self._add_hand_capsule(side)])
        self._hand_side = {g: s for s, ids in self.hand_parts.items() for g in ids}
        self.env_ids = [self._add_box(i, b) for i, b in enumerate(env_boxes if env_boxes is not None
                                                                   else config.ENV_BOXES)]
        moving = {i for i, o in enumerate(self.geom.geometryObjects)
                  if ((o.parentJoint != 0 and i not in self.env_ids) if whole_body else o.parentJoint in arm_joints)}
        moving |= set(self._hand_side)
        self.moving = moving

        self.geom.addAllCollisionPairs()
        data = self.model.createData()
        gdata = pin.GeometryData(self.geom)
        q0 = _q_full(self.model, {}, self.fingers)  # neutral arms, standing legs, hands open
        pin.updateGeometryPlacements(self.model, data, self.geom, gdata, q0)

        keep = []
        for cp in self.geom.collisionPairs:
            a, b = cp.first, cp.second
            ga, gb = self.geom.geometryObjects[a], self.geom.geometryObjects[b]
            if a not in moving and b not in moving:
                continue                                      # body vs body: never changes
            if self._same_hand_or_forearm(a, b):
                continue                                      # inside one hand, or a hand vs its own forearm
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
        self._split_hand_pairs(gdata)

        self.scene_margin = config.SCENE_MARGIN
        self.scene = scn.Scene()
        self._obstacles: List[Tuple[scn.Box, object, pin.SE3]] = []
        self._feet = [g for g in self._moving_list
                      if any(f"_{f}_link" in self._name(g) for f in FEET)] if whole_body else []

    # ── scene obstacles ──
    def set_scene(self, scene: "scn.Scene") -> None:
        """Obstacles to avoid from now on (an empty Scene() = body only)."""
        self.set_obstacles([(b, pin.SE3(np.eye(3), np.array(b.center, dtype=float))) for b in scene.obstacles()])
        self.scene = scene

    def set_obstacles(self, boxes: Sequence[Tuple["scn.Box", pin.SE3]]) -> None:
        """Obstacles as (box, its centre pose in the pelvis frame): a box may be turned (the whole-body
        table stands on the floor while the pelvis tilts). Box.center is not used. The scene is emptied."""
        self._obstacles = [(b, coal.Box(*[float(v) for v in b.size]), pin.SE3(M)) for b, M in boxes]
        self.scene = scn.Scene()

    @contextlib.contextmanager
    def using_scene(self, scene: "scn.Scene"):
        """Check against `scene` inside the with block, then the previous scene again."""
        old = self.scene
        self.set_scene(scene)
        try:
            yield self
        finally:
            self.set_scene(old)

    # ── bounding-sphere pre-filter (hand model) ──
    def _split_hand_pairs(self, gdata0) -> None:
        """Pairs with a hand link are taken out of pin.computeCollisions (deactivated) and checked by
        _hand_hit() behind a bounding-sphere test. Body geometry never moves: its sphere centres are
        computed once (gdata0: placements at the neutral pose)."""
        geoms = self.geom.geometryObjects
        n = self.geom.ngeoms
        self._sph_c = np.zeros((n, 3))                      # local centre of each shape's bounding sphere
        self._sph_r = np.zeros(n)
        for g in range(n):
            shape = geoms[g].geometry
            shape.computeLocalAABB()
            self._sph_c[g], self._sph_r[g] = np.asarray(shape.aabb_center, dtype=float), float(shape.aabb_radius)
        self._world_c = np.array([gdata0.oMg[g].act(self._sph_c[g]) for g in range(n)])   # static: body
        self._moving_list = sorted(self.moving)
        gated = [k for k, cp in enumerate(self.geom.collisionPairs)
                 if self.fingers.present and (cp.first in self._hand_side or cp.second in self._hand_side)]
        for k in gated:
            self.gdata.deactivateCollisionPair(k)
        self._is_gated = np.zeros(self.n_pairs, dtype=bool)
        self._is_gated[gated] = True
        cps = self.geom.collisionPairs
        self._gated = np.array(gated, dtype=int)
        self._gated_a = np.array([cps[k].first for k in gated], dtype=int)
        self._gated_b = np.array([cps[k].second for k in gated], dtype=int)
        self._gated_r = self._sph_r[self._gated_a] + self._sph_r[self._gated_b] + self.margin

    def _update_centres(self) -> None:
        """World bounding-sphere centres of the moving shapes (placements current)."""
        for g in self._moving_list:
            M = self.gdata.oMg[g]
            self._world_c[g] = M.rotation @ self._sph_c[g] + M.translation

    def _hand_hit(self) -> Optional[int]:
        """Index of the first hand pair within the margin, else None (_update_centres() first)."""
        if not len(self._gated):
            return None
        d = np.linalg.norm(self._world_c[self._gated_a] - self._world_c[self._gated_b], axis=1)
        for k in self._gated[d <= self._gated_r]:
            if pin.computeCollision(self.geom, self.gdata, int(k)):
                return int(k)
        return None

    # ── construction helpers ──
    def _hand_hulls(self, side: str) -> List[int]:
        """The URDF geometry of one hand's links, each replaced by its convex hull. Returns their ids."""
        links = set(self.fingers.links[side])
        ids = []
        for gid, o in enumerate(self.geom.geometryObjects):
            if self.model.frames[o.parentFrame].name in links:
                o.geometry = _convex_hull(o.geometry)
                ids.append(gid)
        if not ids:
            raise RuntimeError(f"no collision geometry for the {side} hand links")
        return ids

    def _same_hand_or_forearm(self, a: int, b: int) -> bool:
        if not self.fingers.present:
            return False                                     # the capsule keeps its old pairs
        sa, sb = self._hand_side.get(a), self._hand_side.get(b)
        if sa is not None and sa == sb:
            return True
        for s, other in ((sa, b), (sb, a)):
            if s is not None and self._name(other) in {f"{s}_{x}_link" for x in FOREARM}:
                return True
        return False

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
    def _hand_word(self, gid: int) -> str:
        """" (index finger)" for a hand link of the hand model, "" for the capsule."""
        if not self.fingers.present:
            return ""
        frame = self.model.frames[self.geom.geometryObjects[gid].parentFrame].name
        return next((f" ({w})" for k, w in HAND_PART_WORDS if k in frame), "")

    def _name(self, gid: int) -> str:
        """Link name for URDF geometry (drop pinocchio's "_0" suffix); boxes as named; hand parts as
        "right_inspire_hand" (+ " (index finger)" with the hand model)."""
        side = self._hand_side.get(gid)
        if side is not None:
            return f"{side}{HAND_SUFFIX}{self._hand_word(gid)}"
        n = self.geom.geometryObjects[gid].name
        return n[:-2] if n.endswith("_0") and gid not in self.env_ids else n

    def _part(self, gid: int) -> str:
        """Readable name of a moving part: "right hand", "right hand (thumb)", "right elbow link"."""
        side = self._hand_side.get(gid)
        if side is not None:
            return f"{side} hand{self._hand_word(gid)}"
        return self._name(gid).replace("_", " ")

    def hand_mesh(self, side: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(vertices (n, 3), faces (m, 3)) of one hand's collision hulls at the last check()'s pose, pelvis
        frame (the editor tints it when the hand collides). None for the hand-less model's capsule."""
        if not self.fingers.present:
            return None
        verts, faces, n = [], [], 0
        for gid in self.hand_parts[side]:
            p, tri = self._display_hull(gid)
            M = self.gdata.oMg[gid]
            verts.append(p @ M.rotation.T + M.translation)
            faces.append(tri + n)
            n += len(p)
        return np.vstack(verts), np.vstack(faces)

    def _display_hull(self, gid: int, grid: float = 0.004) -> Tuple[np.ndarray, np.ndarray]:
        """A lighter copy of a hand link's hull for drawing (its points thinned to one per 4 mm cell, a few
        mm inside the checked hull): the full hulls are ~25k triangles per hand, too much to resend on
        every drag event. Cached per shape; local coordinates."""
        cache = self.__dict__.setdefault("_display_hulls", {})
        if gid not in cache:
            p = np.asarray(self.geom.geometryObjects[gid].geometry.points(), dtype=float)
            _, keep = np.unique(np.round(p / grid).astype(np.int64), axis=0, return_index=True)
            pts = coal.StdVec_Vec3s()
            pts.extend(list(p[np.sort(keep)]))
            c = coal.Convex.convexHull(pts, True, "Qt")
            cache[gid] = (np.asarray(c.points(), dtype=float),
                          np.array([[c.polygons(i)[k] for k in range(3)] for i in range(c.num_polygons)],
                                   dtype=np.int64))
        return cache[gid]

    def _scene_hit(self) -> Optional[str]:
        """The moving part closest to a scene obstacle, if within scene_margin (placements current)."""
        if not self._obstacles:
            return None
        req = coal.CollisionRequest()
        req.security_margin = self.scene_margin
        dreq = coal.DistanceRequest()
        worst = None
        ids = np.array(self._moving_list)
        c, r = self._world_c[ids], self._sph_r[ids] + self.scene_margin
        for box, shape, pose in self._obstacles:
            half = np.asarray(box.size, dtype=float) / 2
            local = (c - pose.translation) @ pose.rotation          # sphere centres in the box frame
            near = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1) <= r
            for gid in ids[near]:                             # bounding sphere within the margin of the box
                gid = int(gid)
                g = self.geom.geometryObjects[gid].geometry
                M = self.gdata.oMg[gid]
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

    def check(self, q_arms: Dict[str, Sequence[float]], body: bool = True, hands: Hands = None,
              legs=None, waist=None) -> Optional[str]:
        """None if the pose is clear, else "linkA <-> linkB" (first pair within the margin) or, for a
        scene obstacle, e.g. "right hand (thumb) 0.8 cm from the table top (min 1 cm)". body=False: scene
        only. hands: {side: 0..1} finger pose of the hand model (missing/None = open). legs, waist: the
        whole-body pose (default standing legs, waist zero; only a whole_body checker moves them)."""
        if (legs is not None or waist is not None) and not self.whole_body:
            raise ValueError("legs and waist move only in a whole_body CollisionChecker")
        q = _q_full(self.model, q_arms, self.fingers, hands, legs, waist)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
        if len(self._gated) or self._obstacles or self.whole_body:
            self._update_centres()
        if body:
            if pin.computeCollisions(self.geom, self.gdata, True):
                for k, res in enumerate(self.gdata.collisionResults):
                    if res.isCollision() and not self._is_gated[k]:   # gated pairs may hold stale results
                        cp = self.geom.collisionPairs[k]
                        return f"{self._name(cp.first)} <-> {self._name(cp.second)}"
                return "collision"
            k = self._hand_hit()
            if k is not None:
                cp = self.geom.collisionPairs[k]
                return f"{self._name(cp.first)} <-> {self._name(cp.second)}"
        return self._scene_hit()

    def floor_hit(self, pelvis: pin.SE3, margin: float = config.WB_FLOOR_MARGIN) -> Optional[str]:
        """Whole body, after check(): the part closest to the floor (z = 0 of the floor frame) if within
        `margin`, except the feet and ankle pitch links. pelvis: the pelvis pose in the floor frame."""
        R, t = pelvis.rotation, pelvis.translation
        worst = None
        for g in self._moving_list:
            if g in self._feet:
                continue
            if (R @ self._world_c[g] + t)[2] - self._sph_r[g] > margin:
                continue                                  # its bounding sphere is well above the floor
            M = pelvis * self.gdata.oMg[g]
            low = float(np.min(self._points(g) @ M.rotation[2] + M.translation[2]))
            if low < margin and (worst is None or low < worst[0]):
                worst = (low, g)
        if worst is None:
            return None
        low, g = worst
        lim = f"(min {margin * 100:.0f} cm)"
        if low <= 0:
            return f"{self._part(g)} below the floor {lim}"
        return f"{self._part(g)} {math.floor(low * 1000) / 10:.1f} cm above the floor {lim}"

    def _points(self, g: int) -> np.ndarray:
        """Points of a shape in its own frame (hull points of a mesh or hull; other shapes: the corners of a
        cube around their bounding sphere), cached."""
        cache = self.__dict__.setdefault("_shape_points", {})
        if g not in cache:
            shape = self.geom.geometryObjects[g].geometry
            if hasattr(shape, "points"):
                pts = np.asarray(shape.points(), dtype=float)
            elif hasattr(shape, "vertices"):              # a mesh: its hull's points (the lowest point is one)
                pts = np.asarray(_convex_hull(shape).points(), dtype=float)
            else:
                c, r = self._sph_c[g], self._sph_r[g]
                pts = c + r * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
            cache[g] = pts
        return cache[g]

    def check_traj(self, traj: Dict[str, np.ndarray], body: bool = True,
                   hands=None) -> Tuple[Optional[str], float]:
        """Check every sample of {side: (n, 7)}. Returns (pair or None, fraction of the step where hit).
        body=False: the scene obstacles only. hands: {side: (n,) values or one value 0..1} (None = open)."""
        n = len(next(iter(traj.values())))
        if not body and not self._obstacles:
            return None, 1.0
        for i in range(n):
            hit = self.check({s: traj[s][i] for s in traj}, body, _hands_at(hands, i))
            if hit:
                return hit, i / max(n - 1, 1)
        return None, 1.0
