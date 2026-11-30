"""Whole-body sequences of the Whole body tab: design and simulate ONLY, nothing here is ever played.

A sequence is a list of keyframes. Each keyframe is a whole-body pose (6 joints per leg, 3 waist joints,
7 per arm, a hand value per side) and a duration: the time to move into it from the previous keyframe; the
first one moves from the G1's standing start pose (config.STANDING_LEGS, waist straight, arms config.HOME,
hands open). Between keyframes: minimum-jerk in joint space (as the arm editor), compiled at TRAJ_RATE.

Every compiled frame is checked; one failing frame refuses the edit (as a collision does in the arm editor):
- feet: both soles flat (tilt <= WB_MAX_SOLE_TILT_DEG) and on their standing spots (legs.Stance.fit);
- centre of mass: its floor shadow inside the support area of both feet by >= WB_MIN_COM_MARGIN
  (balance.py; the pelvis tilted as the feet put it);
- joint limits: all 29 joints inside the URDF limits;
- speed: legs <= WB_MAX_LEG_SPEED, waist <= WB_MAX_WAIST_SPEED, arms <= WB_MAX_ARM_SPEED (rad/s);
- collisions: whole-body self-collision (collision.py, whole_body=True), every part but the feet above the
  floor, and the table if it is shown (fixed on the floor: the pelvis moves, the table does not).
Quasi-static: no dynamics. A clear sequence would stand still in every frame; it says nothing about
playing it fast, hence the low speed limits.

Files: wholebody/<name>.json, {"kind": "wholebody", "version": 1, ...}; sequence.validate_sequence refuses
them, so neither player.py nor the arm server nor the arm editor can open one.
"""
import datetime
import json
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin

from studio import balance
from core import collision
from core import config
from core import g1_core as gc
from studio import legs as lg
from core import scene as scn
from studio.timeline import StepError

KIND = "wholebody"
VERSION = 1
RATE = config.TRAJ_RATE
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
WAIST_SUFFIXES = ("yaw", "roll", "pitch")
WAIST_NAMES = tuple(f"waist_{w}_joint" for w in WAIST_SUFFIXES)
# The 29 joints in Unitree's motor order (LowCmd slots 0..28): left leg, right leg, waist, left arm, right arm.
JOINTS = tuple(lg.leg_joint_names("left") + lg.leg_joint_names("right") + list(WAIST_NAMES)
               + gc.arm_joint_names("left") + gc.arm_joint_names("right"))
GROUPS = {"legs": slice(0, 12), "waist": slice(12, 15), "arms": slice(15, 29)}
SPEED_LIMIT = {"legs": config.WB_MAX_LEG_SPEED, "waist": config.WB_MAX_WAIST_SPEED, "arms": config.WB_MAX_ARM_SPEED}
DECIMALS = 5


class WholeBodyError(StepError):
    """An edit or a file is refused; the message is shown to the user as is."""


# ── poses ─────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Pose:
    legs: Dict[str, np.ndarray]
    waist: np.ndarray
    arms: Dict[str, np.ndarray]
    hands: Dict[str, float]

    @classmethod
    def standing(cls) -> "Pose":
        """The G1 standing: measured legs, waist straight, arms at config.HOME, hands open (the start)."""
        return cls(lg.standing_legs(), np.zeros(3), {s: np.array(config.HOME[s], dtype=float) for s in config.SIDES},
                   {s: 1.0 for s in config.SIDES})

    def copy(self) -> "Pose":
        return Pose(lg.copy_legs(self.legs), np.array(self.waist, dtype=float),
                    {s: np.array(self.arms[s], dtype=float) for s in config.SIDES},
                    {s: float(self.hands[s]) for s in config.SIDES})

    def vector(self) -> np.ndarray:
        """The 29 joints in motor order (JOINTS)."""
        return np.concatenate([self.legs["left"], self.legs["right"], self.waist, self.arms["left"],
                               self.arms["right"]]).astype(float)

    def hand_vector(self) -> np.ndarray:
        return np.array([self.hands[s] for s in config.SIDES], dtype=float)

    @classmethod
    def from_vector(cls, q, hands) -> "Pose":
        q = np.asarray(q, dtype=float)
        h = np.asarray(hands, dtype=float).reshape(-1)
        return cls({"left": q[0:6].copy(), "right": q[6:12].copy()}, q[12:15].copy(),
                   {"left": q[15:22].copy(), "right": q[22:29].copy()},
                   {s: float(h[i]) for i, s in enumerate(config.SIDES)})

    def key(self) -> bytes:
        return np.round(np.concatenate([self.vector(), self.hand_vector()]), 9).tobytes()

    def to_json(self) -> dict:
        r = lambda v: [round(float(x), DECIMALS) for x in v]       # noqa: E731
        return {"legs": {s: r(self.legs[s]) for s in config.SIDES}, "waist": r(self.waist),
                "arms": {s: r(self.arms[s]) for s in config.SIDES},
                "hands": {s: round(float(self.hands[s]), 4) for s in config.SIDES}}

    @classmethod
    def from_json(cls, d, where: str) -> "Pose":
        def vec(v, n, what):
            if not isinstance(v, list) or len(v) != n or not all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v):
                raise WholeBodyError(f"{where}.{what}: expected {n} numbers, got {v!r:.60}")
            return np.array(v, dtype=float)

        def per_side(v, n, what):
            if not isinstance(v, dict) or set(v) != set(config.SIDES):
                raise WholeBodyError(f"{where}.{what} must have left and right")
            return {s: vec(v[s], n, f"{what}.{s}") for s in config.SIDES}
        hands = d.get("hands")
        if not isinstance(hands, dict) or set(hands) != set(config.SIDES):
            raise WholeBodyError(f"{where}.hands must have left and right")
        for s in config.SIDES:
            v = hands[s]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                raise WholeBodyError(f"{where}.hands.{s} must be between 0 (closed) and 1 (open)")
        return cls(per_side(d.get("legs"), 6, "legs"), vec(d.get("waist"), 3, "waist"),
                   per_side(d.get("arms"), 7, "arms"), {s: float(hands[s]) for s in config.SIDES})


@dataclass
class Keyframe:
    name: str
    duration: float                       # s, time to move into this pose from the previous one
    pose: Pose
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def k(self) -> int:
        return int(round(self.duration * RATE))

    def copy(self) -> "Keyframe":
        return Keyframe(self.name, self.duration, self.pose.copy(), self.id)

    def to_json(self) -> dict:
        return {"name": self.name, "duration": round(float(self.duration), 4), **self.pose.to_json()}


@dataclass
class Point:
    """A named hand point in the floor frame (x forward, y left, z up from the floor), m."""
    name: str
    xyz: np.ndarray

    def copy(self) -> "Point":
        return Point(self.name, np.array(self.xyz, dtype=float))

    def to_json(self) -> dict:
        return {"name": self.name, "xyz": [round(float(v), DECIMALS) for v in self.xyz]}


POINT_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
POINT_RANGE = ((-1.5, 1.5), (-1.5, 1.5), (0.0, 2.0))      # m, floor frame: a sanity bound for typed / loaded points


def point_xyz(xyz, where: str = "point") -> np.ndarray:
    """A floor-frame point as 3 finite numbers inside POINT_RANGE (z: on or above the floor)."""
    try:
        v = np.array([float(x) for x in xyz], dtype=float)
    except (TypeError, ValueError):
        raise WholeBodyError(f"{where}: x, y, z must be numbers")
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise WholeBodyError(f"{where}: x, y, z must be 3 finite numbers")
    for a, (lo, hi), x in zip("xyz", POINT_RANGE, v):
        if not lo <= x <= hi:
            raise WholeBodyError(f"{where}: {a} = {x:+.2f} m is outside {lo:+.1f} .. {hi:+.1f} m"
                                 + (" (z is up from the floor)" if a == "z" else ""))
    return v


def snap_duration(t: float) -> float:
    """Onto the TIMELINE_GRID (0.1 s); refused below WB_MIN_DURATION or above WB_MAX_DURATION."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        raise WholeBodyError(f"duration must be a number, got {t!r}")
    if not math.isfinite(t) or t < config.WB_MIN_DURATION - 1e-9:
        raise WholeBodyError(f"duration must be at least {config.WB_MIN_DURATION:g} s")
    if t > config.WB_MAX_DURATION + 1e-9:
        raise WholeBodyError(f"duration must be at most {config.WB_MAX_DURATION:g} s")
    g = config.TIMELINE_GRID
    return round(max(math.floor(t / g + 0.5 + 1e-9) * g, config.WB_MIN_DURATION), 6)


# ── checks ────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameCheck:
    """One frame: the measures and the first problem (None = clear)."""
    margin: float                         # m, CoM floor shadow inside (+) / outside (-) the support area
    height: float                         # m, pelvis origin above the floor
    problem: Optional[str]
    fit: Optional[lg.Fit] = None
    result: Optional[dict] = None         # balance.evaluate_tilted() of the frame (pelvis frame)


def table_boxes(scene: Optional[scn.Scene]) -> List[Tuple[scn.Box, pin.SE3]]:
    """The table top in the FLOOR frame (legs.Stance): `height` above the soles' floor, its near edge
    `edge_x` in front of the standing pelvis, shifted `shift_y`. Empty without a shown table."""
    t = scene.table if scene is not None else None
    if t is None or not t.enabled:
        return []
    th = config.TABLE_TOP_THICKNESS
    box = scn.Box("table/top", scn.Table.LABEL, (0.0, 0.0, 0.0), (config.TABLE_DEPTH, config.TABLE_WIDTH, th))
    return [(box, pin.SE3(np.eye(3), np.array([t.edge_x + config.TABLE_DEPTH / 2, t.shift_y, t.height - th / 2])))]


class Checker:
    """The whole-body checks of one frame, of a segment between two poses and of a keyframe list."""

    def __init__(self, cc: Optional[collision.CollisionChecker] = None, stance: Optional[lg.Stance] = None):
        self.cc = cc or collision.CollisionChecker(whole_body=True)
        if not self.cc.whole_body:
            raise ValueError("the whole-body checks need CollisionChecker(whole_body=True)")
        self.stance = stance or lg.Stance(self.cc.model)
        self.balance = balance.Balance(self.cc.model, self.cc.geom, self.cc.fingers)
        m = self.cc.model
        idx = [m.joints[m.getJointId(n)].idx_q for n in JOINTS]
        self.lower = m.lowerPositionLimit[idx].copy()
        self.upper = m.upperPositionLimit[idx].copy()
        self._seg_cache: Dict[tuple, Tuple[List[FrameCheck], Dict[str, float]]] = {}

    def limit_problem(self, q: np.ndarray) -> Optional[str]:
        bad = np.where((q < self.lower - 1e-6) | (q > self.upper + 1e-6))[0]
        if not len(bad):
            return None
        i = int(bad[0])
        return (f"{JOINTS[i].replace('_joint', '').replace('_', ' ')} at {q[i]:+.2f} rad is outside its limits "
                f"{self.lower[i]:+.2f} .. {self.upper[i]:+.2f}")

    def frame(self, pose: Pose, scene: Optional[scn.Scene] = None, keep: bool = False) -> FrameCheck:
        """Every check of one pose. keep: also return the fit and the balance result (for drawing)."""
        fit = self.stance.fit(pose.legs)
        r = self.balance.evaluate_tilted(pose.arms, pose.legs, pose.waist, rpy=fit.rpy[:2], hands=pose.hands)
        out = FrameCheck(float(r["margin"]), fit.height, None, fit if keep else None, r if keep else None)
        out.problem = (self.limit_problem(pose.vector()) or fit.problem() or self._com_problem(out.margin)
                       or self._collision(pose, fit, scene))
        return out

    @staticmethod
    def _com_problem(m: float) -> Optional[str]:
        if m >= config.WB_MIN_COM_MARGIN:
            return None
        where = "inside" if m > 0 else "OUTSIDE"
        return (f"centre of mass {where} the feet by {abs(m) * 100:.1f} cm "
                f"(needs {config.WB_MIN_COM_MARGIN * 100:g} cm inside)")

    def _collision(self, pose: Pose, fit: lg.Fit, scene: Optional[scn.Scene]) -> Optional[str]:
        cc = self.cc
        cc.set_obstacles([(b, fit.pelvis.actInv(M)) for b, M in table_boxes(scene)])
        hit = cc.check(pose.arms, hands=pose.hands, legs=pose.legs, waist=pose.waist)
        if hit:
            return f"collision: {hit}"
        hit = cc.floor_hit(fit.pelvis)
        return f"collision: {hit}" if hit else None

    def segment(self, a: Pose, b: Pose, k: int, scene: Optional[scn.Scene]) -> Tuple[np.ndarray, np.ndarray,
                                                                                      List[FrameCheck], Dict[str, float]]:
        """Frames 1..k of a min-jerk blend a -> b over k samples: (q (k, 29), hands (k, 2), checks, peak
        speed per group). Checks are cached by (a, b, k, table)."""
        qa, qb = a.vector(), b.vector()
        s = gc.min_jerk(k + 1)[1:, None]
        q = qa + s * (qb - qa)
        h = a.hand_vector() + s * (b.hand_vector() - a.hand_vector())
        prev = np.vstack([qa, q])
        speed = {g: float(np.max(np.abs(np.diff(prev[:, sl], axis=0))) * RATE) for g, sl in GROUPS.items()}
        key = (a.key(), b.key(), k, tuple(M.translation.tobytes() for _, M in table_boxes(scene)))
        hit = self._seg_cache.get(key)
        if hit is None:
            checks = [self.frame(Pose.from_vector(q[i], h[i]), scene) for i in range(k)]
            if len(self._seg_cache) > 256:
                self._seg_cache.clear()
            self._seg_cache[key] = hit = (checks, speed)
        return q, h, hit[0], speed

    def compile(self, keyframes: List["Keyframe"], scene: Optional[scn.Scene], start: Optional[Pose] = None) -> "Compiled":
        """Compile and check; WholeBodyError at the first failing frame (or segment speed)."""
        start = start or Pose.standing()
        first = self.frame(start, scene)
        qs, hs, checks, bounds = [start.vector()[None]], [start.hand_vector()[None]], [first], []
        peaks = {g: 0.0 for g in GROUPS}
        if first.problem:
            raise WholeBodyError(f"the start pose (standing): {first.problem}")
        prev, i0 = start, 0
        for kf in keyframes:
            k = kf.k
            if k < 1:
                raise WholeBodyError(f"'{kf.name}': too short ({kf.duration:.2f} s)")
            q, h, fc, speed = self.segment(prev, kf.pose, k, scene)
            for g, v in speed.items():
                if v > SPEED_LIMIT[g] + 1e-9:
                    need = _long_enough(prev.vector()[GROUPS[g]], kf.pose.vector()[GROUPS[g]], SPEED_LIMIT[g],
                                        kf.duration * v / SPEED_LIMIT[g])
                    raise WholeBodyError(f"'{kf.name}': {g} too fast ({v:.2f} rad/s, limit {SPEED_LIMIT[g]:g}); "
                                         f"make it at least {need:.1f} s")
                peaks[g] = max(peaks[g], v)
            for j, c in enumerate(fc):
                if c.problem:
                    i = i0 + j + 1
                    raise WholeBodyError(f"'{kf.name}' at {i / RATE:.2f} s (frame {i}): {c.problem}")
            qs.append(q)
            hs.append(h)
            checks.extend(fc)
            bounds.append((i0, i0 + k))
            prev, i0 = kf.pose, i0 + k
        return Compiled(np.vstack(qs), np.vstack(hs), checks, bounds, peaks)


def _peak_speed(qa: np.ndarray, qb: np.ndarray, k: int) -> float:
    """Peak joint speed (rad/s) of the min-jerk blend qa -> qb over k samples (as compiled)."""
    s = gc.min_jerk(k + 1)
    return float(np.max(np.abs(np.diff(s))) * np.max(np.abs(qb - qa)) * RATE)


def _long_enough(qa: np.ndarray, qb: np.ndarray, limit: float, guess: float) -> float:
    """Shortest duration on the TIMELINE_GRID (from about `guess` s) that keeps the blend within `limit`."""
    g = config.TIMELINE_GRID
    t = max(math.ceil(guess / g - 1e-6) * g, config.WB_MIN_DURATION)
    while _peak_speed(qa, qb, int(round(t * RATE))) > limit + 1e-9:
        t += g
    return round(t, 6)


@dataclass
class Compiled:
    q: np.ndarray                         # (N, 29) motor order
    hands: np.ndarray                     # (N, 2) left, right
    checks: List[FrameCheck]
    bounds: List[Tuple[int, int]]         # per keyframe: (first, last) frame of its move
    peaks: Dict[str, float]               # rad/s per group

    @property
    def n(self) -> int:
        return len(self.q)

    @property
    def total_time(self) -> float:
        return (self.n - 1) / RATE

    def worst(self) -> int:
        """Frame with the smallest CoM margin."""
        return int(np.argmin([c.margin for c in self.checks]))

    def summary(self) -> dict:
        """The "checks" entry of the file."""
        m = np.array([c.margin for c in self.checks])
        h = np.array([c.height for c in self.checks])
        w = self.worst()
        return {"min_com_margin_m": round(float(m.min()), 4), "worst_frame": w, "worst_time_s": round(w / RATE, 3),
                "min_pelvis_height_m": round(float(h.min()), 4), "max_pelvis_height_m": round(float(h.max()), 4),
                "max_leg_speed": round(self.peaks["legs"], 3), "max_waist_speed": round(self.peaks["waist"], 3),
                "max_arm_speed": round(self.peaks["arms"], 3), "frames": self.n}

    def pose(self, i: int) -> Pose:
        i = min(max(int(i), 0), self.n - 1)
        return Pose.from_vector(self.q[i], self.hands[i])


# ── the hands in the floor frame (arm IK in a whole-body pose) ──────────────────────────────────

def scene_of(p_floor) -> np.ndarray:
    """Floor frame -> the 3D view's frame (pelvis origin of the arm editor: the grid at -PELVIS_HEIGHT)."""
    return np.asarray(p_floor, dtype=float) + np.array([0.0, 0.0, -float(config.PELVIS_HEIGHT)])


def floor_of(p_scene) -> np.ndarray:
    """The 3D view's frame -> floor frame (x forward, y left, z up from the floor)."""
    return np.asarray(p_scene, dtype=float) + np.array([0.0, 0.0, float(config.PELVIS_HEIGHT)])


class HandIK:
    """The hands (TCP, as in the arm editor) in the FLOOR frame of a whole-body pose, and arm IK to a floor-
    frame target with the legs and the waist of that pose kept.

    The arm models of g1_core are rooted at the pelvis with the waist locked at zero. In a whole-body pose:
        hand_floor = pelvis_floor * W(waist) * fk_arm(q),   W(waist) = torso(waist) * torso(0)^-1
    pelvis_floor: where the legs put the pelvis with the soles on the floor (legs.Stance.fit); torso(): the
    torso link (both shoulders hang on it) in the pelvis frame. IK solves fk_arm(q) = (pelvis_floor * W)^-1 *
    target with g1_core's solver (6D: the hand orientation of the target is reached too)."""

    def __init__(self, checker: Checker):
        self.checker = checker
        self.stance = checker.stance
        m = checker.cc.model
        self.arms = {s: gc.ArmKinematics(s, m) for s in config.SIDES}
        self.model, self.data = m, m.createData()
        self.torso = m.getFrameId("torso_link")
        self._waist_q = [m.joints[m.getJointId(n)].idx_q for n in WAIST_NAMES]
        self._torso0 = self._torso(np.zeros(3))

    def _torso(self, waist) -> pin.SE3:
        q = pin.neutral(self.model)
        q[self._waist_q] = np.asarray(waist, dtype=float)
        pin.framesForwardKinematics(self.model, self.data, q)
        return pin.SE3(self.data.oMf[self.torso])

    def base(self, pose: Pose, fit: Optional[lg.Fit] = None) -> pin.SE3:
        """Floor frame <- the arm models' root (the pelvis with the waist at zero), for this pose."""
        fit = fit or self.stance.fit(pose.legs)
        return fit.pelvis * self._torso(pose.waist) * self._torso0.inverse()

    def hand(self, pose: Pose, side: str, fit: Optional[lg.Fit] = None) -> pin.SE3:
        """The TCP of `side` in the floor frame."""
        return self.base(pose, fit) * self.arms[side].fk(pose.arms[side])

    def hands(self, pose: Pose) -> Dict[str, pin.SE3]:
        fit = self.stance.fit(pose.legs)
        return {s: self.hand(pose, s, fit) for s in config.SIDES}

    def solve(self, pose: Pose, side: str, target: pin.SE3, max_iter: int = config.IK_MAX_ITER,
              spread: bool = True) -> Tuple[Pose, bool]:
        """`pose` with the arm of `side` moved so its hand is at `target` (floor frame, 6D); legs, waist, the
        other arm and the hands kept. ok False: not reached (the pose returned is the closest try).
        spread: when the warm start misses, also try from the rest pose (as the arm editor's Move hand)."""
        arm = self.arms[side]
        local = self.base(pose).actInv(target)
        starts = [pose.arms[side]] + ([arm.q_rest] if spread else [])
        q, ok = None, False
        for st in starts:
            q_try, ok = arm.solve(local, st, max_iter=max_iter)
            if q is None or ok:
                q = q_try
            if ok:
                break
        out = pose.copy()
        out.arms[side] = np.asarray(q, dtype=float)
        return out, bool(ok)

    def reach(self, pose: Pose, side: str, target: pin.SE3, scene: Optional[scn.Scene] = None,
              what: str = "target", max_iter: int = config.IK_MAX_ITER, spread: bool = True) -> Pose:
        """solve(), refused (WholeBodyError, plain words) if the hand cannot get there or the new pose fails a
        check (balance, feet, limits, collision)."""
        p = np.asarray(target.translation, dtype=float)
        out, ok = self.solve(pose, side, target, max_iter=max_iter, spread=spread)
        where = f"({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}) m"
        if not ok:
            raise WholeBodyError(f"{side} hand to {what} {where}: out of reach in this pose (hand orientation kept)")
        problem = self.checker.frame(out, scene).problem
        if problem:
            raise WholeBodyError(f"{side} hand to {what} {where}: {problem}")
        return out

    def move(self, pose: Pose, side: str, delta, scene: Optional[scn.Scene] = None) -> Pose:
        """The hand of `side` moved by `delta` (m, floor frame: x forward, y left, z up), orientation kept."""
        cur = self.hand(pose, side)
        target = pin.SE3(cur.rotation, cur.translation + np.asarray(delta, dtype=float))
        d = np.asarray(delta, dtype=float) * 100
        return self.reach(pose, side, target, scene, what=f"move ({d[0]:+.1f}, {d[1]:+.1f}, {d[2]:+.1f}) cm")

    def to_point(self, pose: Pose, side: str, xyz, scene: Optional[scn.Scene] = None, name: str = "point") -> Pose:
        """The hand of `side` at `xyz` (floor frame), its current orientation kept."""
        target = pin.SE3(self.hand(pose, side).rotation, np.asarray(xyz, dtype=float))
        return self.reach(pose, side, target, scene, what=name)


# ── the editable sequence (no GUI) ───────────────────────────────────────────────────────────────

class WholeBodyStudio:
    """Keyframe list with undo/redo, every edit compiled and checked (all or nothing: on failure a
    WholeBodyError says why and nothing changes), save/load in config.WHOLEBODY_DIR.

    `scene`: the table (fixed on the floor) is checked when shown. Changing it re-checks; a failure then
    is kept in `problem` (saving refused) until the table or the keyframes change, as in the arm editor.
    A loaded file that fails today's checks opens with its `problem` too."""

    def __init__(self, checker: Optional[Checker] = None, scene: Optional[scn.Scene] = None):
        self.checker = checker or Checker()
        self.hand_ik = HandIK(self.checker)
        self.scene = scene if scene is not None else scn.Scene()
        self.keyframes: List[Keyframe] = []
        self.points: List[Point] = []                # hand points (floor frame), saved with the file
        self.compiled: Compiled = self.checker.compile([], self.scene)
        self.problem: Optional[str] = None
        self.source: Optional[str] = None
        self._undo: List[List[Keyframe]] = []
        self._redo: List[List[Keyframe]] = []

    # ── state ──
    def _copy(self, kfs=None) -> List[Keyframe]:
        return [k.copy() for k in (self.keyframes if kfs is None else kfs)]

    def _apply(self, new: List[Keyframe]) -> None:
        """Compile + check `new`; on success it becomes the list (undoable), else WholeBodyError."""
        compiled = self.checker.compile(new, self.scene)
        self._undo.append(self._copy())
        del self._undo[:-config.UNDO_DEPTH]
        self._redo.clear()
        self.keyframes, self.compiled, self.problem = new, compiled, None

    def _set_unchecked(self, kfs: List[Keyframe]) -> None:
        """Make `kfs` current even if it fails today (undo/redo, load, scene change): problem kept."""
        self.keyframes = kfs
        try:
            self.compiled, self.problem = self.checker.compile(kfs, self.scene), None
        except WholeBodyError as e:
            self.problem = str(e)
            self.compiled = self._compile_raw(kfs)

    def _compile_raw(self, kfs: List[Keyframe]) -> Compiled:
        """Frames without the checks (only to show a list that fails them)."""
        prev = Pose.standing()
        qs, hs, bounds, i0 = [prev.vector()[None]], [prev.hand_vector()[None]], [], 0
        for kf in kfs:
            s = gc.min_jerk(kf.k + 1)[1:, None]
            qs.append(prev.vector() + s * (kf.pose.vector() - prev.vector()))
            hs.append(prev.hand_vector() + s * (kf.pose.hand_vector() - prev.hand_vector()))
            bounds.append((i0, i0 + kf.k))
            prev, i0 = kf.pose, i0 + kf.k
        n = sum(len(q) for q in qs)
        nan = FrameCheck(float("nan"), float("nan"), "not checked")
        return Compiled(np.vstack(qs), np.vstack(hs), [nan] * n, bounds, {g: float("nan") for g in GROUPS})

    def set_scene(self, scene: scn.Scene) -> Optional[str]:
        self.scene = scene
        self._set_unchecked(self.keyframes)
        return self.problem

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._copy())
        self._set_unchecked(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._copy())
        self._set_unchecked(self._redo.pop())
        return True

    def index(self, kf_id: str) -> int:
        for i, k in enumerate(self.keyframes):
            if k.id == kf_id:
                return i
        raise WholeBodyError("no such keyframe")

    def find(self, kf_id: str) -> Keyframe:
        return self.keyframes[self.index(kf_id)]

    def total_time(self) -> float:
        return self.compiled.total_time

    def time_of(self, kf_id: str) -> float:
        """When the keyframe's pose is reached (s)."""
        return self.compiled.bounds[self.index(kf_id)][1] / RATE

    def next_name(self, prefix: str = "pose") -> str:
        used = {k.name for k in self.keyframes}
        n = 1
        while f"{prefix}{n}" in used:
            n += 1
        return f"{prefix}{n}"

    # ── edits ──
    def add(self, name: str, duration: float, pose: Pose, after: Optional[str] = None) -> Keyframe:
        """New keyframe at the end (or right after keyframe `after`)."""
        kf = Keyframe((name or "").strip() or self.next_name(), snap_duration(duration), pose.copy())
        new = self._copy()
        new.insert(self.index(after) + 1 if after else len(new), kf)
        self._apply(new)
        return kf

    def update(self, kf_id: str, name: Optional[str] = None, duration: Optional[float] = None,
               pose: Optional[Pose] = None) -> None:
        new = self._copy()
        kf = new[self.index(kf_id)]
        if name is not None:
            kf.name = name.strip() or kf.name
        if duration is not None:
            kf.duration = snap_duration(duration)
        if pose is not None:
            kf.pose = pose.copy()
        self._apply(new)

    def move(self, kf_id: str, delta: int) -> None:
        i = self.index(kf_id)
        j = i + int(delta)
        if not 0 <= j < len(self.keyframes):
            raise WholeBodyError("already first" if j < 0 else "already last")
        new = self._copy()
        new.insert(j, new.pop(i))
        self._apply(new)

    def delete(self, kf_id: str) -> None:
        new = self._copy()
        new.pop(self.index(kf_id))
        self._apply(new)

    def clear(self) -> None:
        if self.keyframes:
            self._apply([])

    def move_to(self, kf_id: str, index: int) -> None:
        """The keyframe to position `index` (0 = first) in the list (the timeline's drag)."""
        i = self.index(kf_id)
        j = int(index)
        if not 0 <= j < len(self.keyframes):
            raise WholeBodyError(f"position {j + 1} is outside 1 .. {len(self.keyframes)}")
        if i == j:
            return
        new = self._copy()
        new.insert(j, new.pop(i))
        self._apply(new)

    # ── hand points (not on the keyframe undo stack) ──
    def point_index(self, name: str) -> int:
        for i, p in enumerate(self.points):
            if p.name == name:
                return i
        raise WholeBodyError(f"no point '{name}'")

    def point(self, name: str) -> Point:
        return self.points[self.point_index(name)]

    def next_point_name(self) -> str:
        used = {p.name for p in self.points}
        n = 1
        while f"point{n}" in used:
            n += 1
        return f"point{n}"

    def add_point(self, xyz, name: Optional[str] = None) -> Point:
        """A new point at the end of the list (name: point1, point2, ... when empty)."""
        name = (name or "").strip() or self.next_point_name()
        self._check_point_name(name)
        p = Point(name, point_xyz(xyz, name))
        self.points.append(p)
        return p

    def _check_point_name(self, name: str, own: Optional[str] = None) -> None:
        if not POINT_NAME.match(name):
            raise WholeBodyError("point name: letters, digits, - and _ only (at most 32)")
        if name != own and any(p.name == name for p in self.points):
            raise WholeBodyError(f"there is a point '{name}' already")

    def rename_point(self, name: str, new: str) -> None:
        p = self.point(name)
        new = (new or "").strip()
        self._check_point_name(new, own=name)
        p.name = new

    def set_point(self, name: str, xyz) -> None:
        self.point(name).xyz = point_xyz(xyz, name)

    def delete_point(self, name: str) -> None:
        self.points.pop(self.point_index(name))

    def move_point(self, name: str, delta: int) -> None:
        i = self.point_index(name)
        j = i + int(delta)
        if not 0 <= j < len(self.points):
            raise WholeBodyError("already first" if j < 0 else "already last")
        self.points.insert(j, self.points.pop(i))

    def go_to_point(self, pose: Pose, side: str, name: str) -> Pose:
        """`pose` with the hand of `side` at the point (IK, legs/waist kept, hand orientation kept);
        refused if out of reach or the pose fails a check."""
        p = self.point(name)
        return self.hand_ik.to_point(pose, side, p.xyz, self.scene, name=f"'{p.name}'")

    def points_to_keyframes(self, pose: Pose, side: str, duration: float) -> List[Keyframe]:
        """One keyframe per point, in order, at the end of the list: `pose` (legs, waist, other arm, hands)
        with the hand of `side` at the point, its orientation the one of `pose`; each solve warm-started
        from the previous point. All or nothing: a point out of reach, a pose or a move failing a check
        refuses the lot (the reason names the point)."""
        if not self.points:
            raise WholeBodyError("no points yet: add one first")
        dur = snap_duration(duration)
        rot = self.hand_ik.hand(pose, side).rotation
        prev, kfs = pose, []
        for pt in self.points:
            target = pin.SE3(rot, pt.xyz)
            prev = self.hand_ik.reach(prev, side, target, self.scene, what=f"'{pt.name}'")
            kfs.append(Keyframe(pt.name, dur, prev.copy()))
        self._apply(self._copy() + kfs)
        return kfs

    # ── file ──
    def to_json(self) -> dict:
        if not self.keyframes:
            raise WholeBodyError("nothing to save: add a keyframe first")
        if self.problem:
            raise WholeBodyError(f"not saved: {self.problem}")
        c = self.compiled
        return {"kind": KIND, "version": VERSION, "rate": RATE,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "keyframes": [k.to_json() for k in self.keyframes],
                "traj": {"joints": list(JOINTS), "q": [[round(float(v), DECIMALS) for v in row] for row in c.q]},
                "scene": self.scene.to_json(), "checks": c.summary(),
                "points": [p.to_json() for p in self.points]}

    @staticmethod
    def path(name: str) -> str:
        if not SAFE_NAME.match(name or ""):
            raise WholeBodyError("file name: letters, digits, - and _ only")
        return os.path.join(config.WHOLEBODY_DIR, name + ".json")

    def save(self, name: str) -> str:
        path = self.path(name)
        d = self.to_json()
        os.makedirs(config.WHOLEBODY_DIR, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, path)
        self.source = name
        return path

    @staticmethod
    def saved_names() -> List[str]:
        d = config.WHOLEBODY_DIR
        if not os.path.isdir(d):
            return []
        files = [f for f in os.listdir(d) if f.endswith(".json") and not f.startswith(".")]
        files.sort(key=lambda f: os.path.getmtime(os.path.join(d, f)), reverse=True)
        return [f[:-5] for f in files]

    @classmethod
    def exists(cls, name: str) -> bool:
        return os.path.isfile(cls.path(name))

    @classmethod
    def delete_saved(cls, name: str) -> None:
        try:
            os.remove(cls.path(name))
        except FileNotFoundError:
            raise WholeBodyError(f"no saved whole-body sequence '{name}'")

    @staticmethod
    def validate(d) -> Tuple[List[Keyframe], scn.Scene]:
        """Keyframes and scene of a file's JSON; WholeBodyError (plain words) if it is not a valid one."""
        if not isinstance(d, dict) or d.get("kind") != KIND:
            raise WholeBodyError("not a whole-body file (kind must be 'wholebody')")
        if d.get("version") != VERSION:
            raise WholeBodyError(f"unsupported version {d.get('version')!r} (expected {VERSION})")
        if d.get("rate") != RATE:
            raise WholeBodyError(f"rate must be {RATE}, got {d.get('rate')!r}")
        kfs = d.get("keyframes")
        if not isinstance(kfs, list) or not kfs:
            raise WholeBodyError("keyframes must be a non-empty list")
        out = []
        for i, e in enumerate(kfs):
            where = f"keyframes[{i}]"
            if not isinstance(e, dict) or not isinstance(e.get("name"), str) or not e["name"].strip():
                raise WholeBodyError(f"{where}: needs a name")
            dur = e.get("duration")
            if isinstance(dur, bool) or not isinstance(dur, (int, float)):
                raise WholeBodyError(f"{where}: duration must be a number")
            out.append(Keyframe(e["name"], snap_duration(dur), Pose.from_json(e, where)))
        tr = d.get("traj")
        if not isinstance(tr, dict) or tr.get("joints") != list(JOINTS) or not isinstance(tr.get("q"), list):
            raise WholeBodyError("traj must have the 29 joints in motor order and q")
        try:
            sc = scn.Scene.validate_json(d.get("scene", {}))
        except ValueError as e:
            raise WholeBodyError(str(e))
        return out, sc

    @staticmethod
    def validate_points(d) -> List[Point]:
        """The file's hand points; a file without `points` (older files) has none."""
        raw = d.get("points", [])
        if not isinstance(raw, list):
            raise WholeBodyError("points must be a list")
        out, seen = [], set()
        for i, e in enumerate(raw):
            where = f"points[{i}]"
            if not isinstance(e, dict) or not isinstance(e.get("name"), str) or not POINT_NAME.match(e["name"]):
                raise WholeBodyError(f"{where}: needs a name (letters, digits, - and _)")
            if e["name"] in seen:
                raise WholeBodyError(f"{where}: '{e['name']}' twice")
            seen.add(e["name"])
            xyz = e.get("xyz")
            if not isinstance(xyz, list) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in xyz):
                raise WholeBodyError(f"{where}.xyz: expected 3 numbers")
            out.append(Point(e["name"], point_xyz(xyz, where)))
        return out

    def load(self, name: str) -> Optional[str]:
        """Open wholebody/<name>.json (undoable). Returns a warning, else None: the file fails today's checks
        (kept in `problem`, saving refused), or its stored traj differs from the recompiled one. The file's
        scene is returned through `loaded_scene` for the editor to show (the studio uses it)."""
        try:
            with open(self.path(name)) as f:
                d = json.load(f)
        except FileNotFoundError:
            raise WholeBodyError(f"no saved whole-body sequence '{name}'")
        except json.JSONDecodeError as e:
            raise WholeBodyError(f"{name}.json is not valid JSON ({e})")
        kfs, sc = self.validate(d)
        self.points = self.validate_points(d)
        self._undo.append(self._copy())
        del self._undo[:-config.UNDO_DEPTH]
        self._redo.clear()
        self.scene = sc
        self._set_unchecked(kfs)
        self.source = name
        if self.problem:
            return f"{name} fails the checks now: {self.problem}"
        stored = np.asarray(d["traj"]["q"], dtype=float)
        if stored.shape != self.compiled.q.shape or np.max(np.abs(stored - self.compiled.q)) > 1e-3:
            return f"{name}: its stored trajectory differs from the recompiled one (the start pose changed?); Save writes the new one"
        return None
