"""G1 Upper-Body Motion Studio — editor (viser web GUI on :8080).

Design, preview and save upper-body sequences. It never imports the Unitree SDK and never moves the
robot: it only writes sequences/*.json, which player.py replays.

    python studio/editor.py            # then open http://<robot>:8080

`Studio` holds the sequence logic (no GUI, unit-tested); `EditorApp` is the viser front end.
The Whole body tab (`WholeBodyPanel`, logic in wholebody.py / legs.py) designs and simulates whole-body
keyframe sequences in wholebody/*.json: simulation only, never played (no robot code at all).
A sequence is edited as a two-lane timeline (timeline.py: right and left arm blocks that may overlap);
every edit rebuilds and re-checks the whole timeline, and it is compiled to the unchanged step format
on save (the timeline itself is stored alongside, under `timeline`, and the scene, e.g. the table,
under `scene`).
"""
if __package__ in (None, ""):   # run as a file (python studio/editor.py): make the repo root importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import dataclasses
import json
import math
import os
import re
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin

from studio import balance
from core import collision
from core import config
from core import g1_core as gc
from studio import grasp_export as gx
from studio import legs as lg
from studio import motor_temps as mt
from core import scene as scn
from core import sequence as sq
from studio import timeline as tlm
from studio import status_banner
from studio import target_models
from studio.carry import Carry
from studio import wholebody as wbm
from studio import i18n
from studio.slide_grasp_tab import SlideGraspPanel
from g1.robot_runner import PLAYER, RUN_PREFIX, LocalRunner, RemoteRunner, make_runner  # noqa: F401
from studio.timeline import StepError
from studio.timeline_web import TimelineServer

SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
APPROACH_DIRS = ("front", "above", "side")


ARM_CHOICES = ("both", "right", "left")
HOLD_TOL = 1e-4                                 # rad: a joint block whose end equals this "holds" it


def arms_of(arm: Optional[str]) -> List[str]:
    """Sides that move for an arm choice ("both"/None = both)."""
    return list(config.SIDES) if arm in (None, "both") else [arm]


def _copy_q(q):
    return {s: np.array(q[s], dtype=float) for s in config.SIDES}


def _grid_up(t: float) -> float:
    """Round a duration UP onto the TIMELINE_GRID (a retimed pick is never faster than asked)."""
    g = config.TIMELINE_GRID
    return round(math.ceil(float(t) / g - 1e-9) * g, 6)


def _samples(t: float) -> int:
    return int(round(float(t) * config.TRAJ_RATE))


LANE_SLIDER_MIN_RANGE = 1e-6    # s; viser turns min_range 0 into its step, so handles could not meet


def lane_slider_edits(old, new, blocks) -> List[Tuple[str, float, float]]:
    """A lane's multi-slider handles moved from `old` to `new` -> the edits [(block id, start,
    duration)] to apply. Handles are each block's start and end, blocks in time order.

    New values are snapped onto the grid first (viser keeps a handle pushed against its neighbour at
    neighbour -/+ min_range). One handle at a time, else StepError. A handle that ends up past its
    neighbour handle is ignored. Back-to-back blocks share an edge (end of one == start of the next):
    there the handle the slider picked only ever changes its own block: a shared end can only move
    left (its block ends earlier), a shared start only right (its block starts later); the other
    block is never shortened or moved. The lane changed meanwhile (other handle count) -> no edits."""
    old = [float(v) for v in old]
    new = [tlm.snap(v) for v in new]
    if len(old) != len(new) or len(old) != 2 * len(blocks):
        return []
    moved = [j for j in range(len(old)) if abs(new[j] - old[j]) > 1e-6]
    if not moved:
        return []
    if len(moved) > 1:
        raise StepError("move one handle at a time")
    j = moved[0]
    v = new[j]
    if j > 0 and v < old[j - 1] - 1e-6:            # past the previous handle
        return []
    if j + 1 < len(old) and v > old[j + 1] + 1e-6:  # past the next handle
        return []
    b = blocks[j // 2]
    start, end = float(b.start), float(b.start) + float(b.duration)
    if j % 2 == 0:
        start = v
    else:
        end = v
    return [(b.id, start, round(end - start, 6))]


class Studio:
    """Sequence building without a GUI: the two-lane timeline (right, left), checks, pick helper,
    undo/redo, load/save. Every edit is all or nothing: on failure StepError says why and `tl` is
    unchanged. `tl` is always built (trajectories filled).

    `scene` (scene.Scene, e.g. the table) is what the arms must avoid besides the body; every build checks
    it. It is not part of undo. Changing it re-checks the current timeline: a collision then is kept in
    `scene_problem` and blocks saving until the table or the moves change."""

    PICK_TIME_SCALES = (1.0, 1.5, 2.0)

    def __init__(self, arms: Optional[gc.G1Arms] = None, checker=None, scene: Optional[scn.Scene] = None):
        self.arms = arms or gc.G1Arms()
        self.cc = checker or collision.CollisionChecker()
        self.scene = scene if scene is not None else scn.Scene()
        self.cc.set_scene(self.scene)
        self.tl: tlm.Timeline = self._mark(tlm.build(tlm.Timeline(config.HOME), self.arms, self.cc))
        self._undo: List[tlm.Timeline] = []
        self._redo: List[tlm.Timeline] = []
        self.load_warning: Optional[str] = None     # set by the last load (a damaged timeline)
        self._raise_cache: Tuple[Optional[tuple], List[np.ndarray]] = (None, [])   # see _above_table

    @property
    def home(self) -> Dict[str, np.ndarray]:
        return self.tl.home

    # ── scene (table) ──
    def _mark(self, built: tlm.Timeline, problem: Optional[str] = None) -> tlm.Timeline:
        """Remember that `built` was checked against the current scene (and what it hit)."""
        built.scene_key, built.scene_problem = self.scene.key(), problem
        return built

    @property
    def scene_problem(self) -> Optional[str]:
        """Where the current timeline hits the scene (e.g. "collision at 2.1 s: right hand 1.2 cm from
        the table top (min 1 cm) (blocks 'lift' R)"), None if clear. Checked once per timeline and scene."""
        tl = self.tl
        if tl.scene_key != self.scene.key():
            q, h = tlm.sample(tl)
            hit, frac = self.cc.check_traj(q, body=False, hands=h)   # the body was checked when it was built
            problem = None
            if hit:
                i = int(round(frac * (len(q[config.SIDES[0]]) - 1)))
                active = [f"'{b.name}' {b.side[0].upper()}" for b in tl.blocks() if b.i0 <= i <= b.i1]
                problem = (f"collision at {i / tlm.RATE:.1f} s: {hit}"
                           + (f" (blocks {', '.join(active)})" if active else ""))
            self._mark(tl, problem)
        return tl.scene_problem

    def set_scene(self, scene: scn.Scene) -> Optional[str]:
        """Use `scene` from now on (always applied: it describes the real world). Returns where the
        current timeline hits it (see scene_problem), else None."""
        self._use_scene(scene)
        return self.scene_problem

    def _use_scene(self, scene: scn.Scene) -> None:
        self.scene = scene
        self.cc.set_scene(scene)

    def set_table(self, table: scn.Table) -> Optional[str]:
        """Replace the table (values clamped to their ranges); see set_scene."""
        return self.set_scene(self.scene.with_object(table.clamped()))

    @property
    def target(self) -> Optional[scn.Target]:
        """What Plan pick grasps (scene.Target), None if the scene has none."""
        return self.scene.target

    def set_target(self, target: scn.Target) -> scn.Target:
        """Replace the pick target (values clamped). It is no obstacle: nothing is re-checked."""
        self._use_scene(self.scene.with_object(target.clamped()))
        return self.scene.target

    def place_target_on_table(self) -> scn.Target:
        """Stand the target on the table top (x, y kept)."""
        t, tg = self.scene.table, self.scene.target
        if t is None or not t.enabled:
            raise StepError("no table: turn on Show table first")
        if tg is None:
            raise StepError("no target to place")
        return self.set_target(tg.on_table(t))

    def table_clear_z(self) -> Optional[float]:
        """Palm-centre height that keeps the hand clear above the table top (top + SCENE_MARGIN + hand
        capsule radius + PICK_TABLE_CLEARANCE); None when the table is off."""
        t = self.scene.table
        if t is None or not t.enabled:
            return None
        return t.top_z + config.SCENE_MARGIN + config.HAND_CAPSULE_RADIUS + config.PICK_TABLE_CLEARANCE

    # ── edit plumbing: build, then remember the old state ──
    def _push(self, built: tlm.Timeline) -> None:
        """Make an already built timeline current (old one onto the undo stack, redo cleared)."""
        self._undo.append(self.tl)
        del self._undo[:-config.UNDO_DEPTH]
        self._redo.clear()
        self.tl = self._mark(built)                 # built with self.cc, i.e. against the current scene

    def _commit(self, new: tlm.Timeline) -> None:
        self._push(tlm.build(new, self.arms, self.cc))      # raises before anything changes

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.tl)
        self.tl = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.tl)
        self.tl = self._redo.pop()
        return True

    # ── poses ──
    def lane_end_pose(self, side: str, tl: Optional[tlm.Timeline] = None) -> Tuple[np.ndarray, float]:
        """Arm angles and hand (1 open, 0 closed) where a built lane ends (home and open if empty)."""
        tl = self.tl if tl is None else tl
        if not tl.lanes[side]:
            return np.array(tl.home[side]), 1.0
        last = max(tl.lanes[side], key=lambda b: b.i0)
        return np.array(last.traj[-1]), float(last.hand_end)

    @staticmethod
    def _q_before(tl: tlm.Timeline, b: tlm.Block) -> np.ndarray:
        """Where a built lane has the arm when block b starts."""
        prev = [o for o in tl.lanes[b.side] if o.i0 < b.i0]
        return np.array(max(prev, key=lambda o: o.i0).traj[-1]) if prev else np.array(tl.home[b.side])

    def pose_at(self, t: float) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        return tlm.pose_at(self.tl, t)

    def total_time(self) -> float:
        return self.tl.total_time()

    def point_pose(self, block_id: str) -> pin.SE3:
        """Hand (TCP) pose at the end of a block."""
        b = self.tl.find(block_id)
        return self.arms[b.side].fk(np.array(b.traj[-1]))

    def hand_path(self, side: str, every: int = 5) -> np.ndarray:
        """TCP positions over the whole timeline (every n-th sample), shape (k, 3)."""
        q, _ = tlm.sample(self.tl)
        qs = list(q[side][::every]) + [q[side][-1]]
        return np.array([self.arms[side].fk(np.array(x)).translation.copy() for x in qs])

    def solve_anywhere(self, side: str, target: pin.SE3, q_hint) -> Tuple[np.ndarray, bool]:
        """IK from the hint, then from the rest pose and a few spread starts; prefers collision-free."""
        arm = self.arms[side]
        rng = np.random.default_rng(0)
        starts = [np.asarray(q_hint, float), arm.q_rest] + [rng.uniform(arm.lower, arm.upper) for _ in range(6)]
        fallback = None
        for st in starts:
            q, ok = arm.solve(target, st)
            if ok:
                return q, True
            if fallback is None:
                fallback = q
        return fallback, False

    # ── adding ──
    def next_move_name(self, prefix: str = "move") -> str:
        """prefix1, prefix2, ...: the first one no block in either lane is called."""
        taken = {b.name for b in self.tl.blocks()}
        k = 1
        while f"{prefix}{k}" in taken:
            k += 1
        return f"{prefix}{k}"

    @staticmethod
    def _duration(duration: float) -> float:
        d = tlm.snap(duration)
        if _samples(d) < _samples(config.TIMELINE_MIN_DURATION):
            raise StepError(f"a block lasts at least {config.TIMELINE_MIN_DURATION:g} s")
        return d

    def add_move(self, arm: str, kind: str, name: str, duration: float, hands_end: Dict[str, float],
                 q_end: Optional[Dict[str, np.ndarray]] = None,
                 targets: Optional[Dict[str, pin.SE3]] = None) -> List[str]:
        """A block in the lane of each moving arm, appended at the lane's end; with "both" both blocks
        start at the later lane end, so they run together. joint: `q_end` {side: angles};
        line: `targets` {side: SE3}. Returns the new block ids."""
        if arm not in ARM_CHOICES:
            raise StepError(f"arm must be one of {ARM_CHOICES}")
        if kind not in ("joint", "line"):
            raise StepError("motion must be 'joint' or 'line'")
        sides = arms_of(arm)
        given = q_end if kind == "joint" else targets
        if given is None or any(given.get(s) is None for s in sides):
            what = "joint target" if kind == "joint" else "hand target"
            raise StepError(f"a {kind} move needs a {what} for the {' and '.join(sides)} arm")
        dur = self._duration(duration)
        new = self.tl.copy()
        start = max(new.lane_end(s) for s in sides)
        ids = []
        for s in sides:
            if kind == "joint":
                end_q, target = np.array(q_end[s], dtype=float), None
            else:
                end_q, target = self.lane_end_pose(s)[0], pin.SE3(targets[s])  # end_q set by build
            b = tlm.Block(tlm.new_id(), s, name, kind, start, dur, float(hands_end[s]), end_q, target)
            new.lanes[s].append(b)
            ids.append(b.id)
        self._commit(new)
        return ids

    @staticmethod
    def _approach_offset(arm: str, approach: str, dist: float) -> np.ndarray:
        """Pre-grasp position relative to the object: the hand comes in along the approach."""
        if approach == "front":
            return np.array([-dist, 0.0, 0.0])
        if approach == "above":
            return np.array([0.0, 0.0, dist])
        return np.array([0.0, -dist if arm == "right" else dist, 0.0])

    def _needs_raise(self, arm: str, q_prev: np.ndarray, obj: np.ndarray) -> bool:
        """A pick over the table starts with the hand raised: table on, object above the top, hand lower
        than table_clear_z()."""
        z = self.table_clear_z()
        return (z is not None and obj[2] > self.scene.table.top_z
                and self.arms[arm].fk(q_prev).translation[2] < z)

    def _above_table(self, arm: str, q_prev: np.ndarray, base: tlm.Timeline) -> List[np.ndarray]:
        """Arm angles for the "above table" move that starts a pick over the table: the palm straight up
        from where it is to table_clear_z(), so the pre-grasp swing passes over the near edge instead of
        brushing it and the hips. The hand points forward on the way up (raising a hand that points down,
        as for "above", swings it through the near edge), else keeps its orientation. Only poses whose
        straight joint move clears the body and the table (other arm where its lane ends) are returned,
        most direct first. The same for every approach and hand orientation: cached per start and scene."""
        other = [s for s in config.SIDES if s != arm][0]
        q_other, h_other = self.lane_end_pose(other, base)
        hands = {arm: self.lane_end_pose(arm, base)[1], other: h_other}      # fingers as the lanes end
        key = (arm, tuple(np.round(q_prev, 9)), tuple(np.round(q_other, 9)), self.scene.key(),
               tuple(sorted(hands.items())))
        if self._raise_cache[0] == key:
            return self._raise_cache[1]
        z, t, a = self.table_clear_z(), self.scene.table, self.arms[arm]
        here = a.fk(q_prev)
        p = here.translation.copy()
        x = min(p[0], t.edge_x - config.HAND_CAPSULE_RADIUS - config.SCENE_MARGIN)
        out = []
        for rot in (self.hand_rotation(arm, "front"), here.rotation.copy()):
            q, ok = self.solve_anywhere(arm, pin.SE3(rot, np.array([x, p[1], z])), q_prev)
            if not ok:
                continue
            n = gc.n_samples(1.5)
            path = {arm: gc.joint_traj(q_prev, q, n), other: np.tile(q_other, (n, 1))}
            if self.cc.check_traj(path, hands=hands)[0] is None:
                out.append(q)
        self._raise_cache = (key, out)
        return out

    def _pick(self, base: tlm.Timeline, arm: str, obj_xyz, rotation: np.ndarray, approach: str,
              approach_dist: float, lift: float, put_back: bool = False,
              thumb_first: bool = False) -> Tuple[tlm.Timeline, List[str]]:
        """Built copy of `base` with the pick blocks appended to `arm`'s lane (nothing committed).
        With the table on and the hand below its top, an "above table" joint move comes first."""
        if approach not in APPROACH_DIRS:
            raise StepError(f"approach must be one of {APPROACH_DIRS}")
        obj = np.asarray(obj_xyz, dtype=float)
        offset = self._approach_offset(arm, approach, approach_dist)
        q_prev, _ = self.lane_end_pose(arm, base)
        q_pre, ok = self.solve_anywhere(arm, pin.SE3(rotation, obj + offset), q_prev)
        if not ok:
            raise StepError("pick: the pre-grasp pose is out of reach")
        if not self._needs_raise(arm, q_prev, obj):
            return self._pick_from(base, arm, obj, rotation, q_pre, None, lift, offset, put_back, thumb_first)
        last = StepError("pick: the hand cannot be raised above the table")
        for q_up in self._above_table(arm, q_prev, base):
            try:
                return self._pick_from(base, arm, obj, rotation, q_pre, q_up, lift, offset, put_back, thumb_first)
            except StepError as e:
                last = e
        raise last

    def _pick_from(self, base: tlm.Timeline, arm: str, obj: np.ndarray, rotation: np.ndarray,
                   q_pre: np.ndarray, q_up: Optional[np.ndarray], lift: float, offset: Optional[np.ndarray] = None,
                   put_back: bool = False, thumb_first: bool = False) -> Tuple[tlm.Timeline, List[str]]:
        """The pick blocks (after an "above table" move to q_up unless None), built, nothing committed.
        The pre-grasp is a joint move, which is straight in the joints but not for the hand: it can dip, e.g. into
        the table between "above table" (hand forward) and a palm-down grasp. On a collision a "turn hand" step is
        tried (PICK_TURN_RAISE above the "above table" spot the hand turns to the grasp orientation, so the move to
        the pre-grasp is short), then the pre-grasp along a straight line. The first error is reported."""
        modes = ["joint"] + (["turn"] if q_up is not None else []) + (["line"] if offset is not None else [])
        first = None
        for mode in modes:
            try:
                return self._pick_blocks(base, arm, obj, rotation, q_pre, q_up, lift, mode, offset, put_back,
                                         thumb_first)
            except StepError as e:
                first = first or e
                if "collision" not in str(first):
                    raise first
        raise first

    def _pick_blocks(self, base: tlm.Timeline, arm: str, obj: np.ndarray, rotation: np.ndarray,
                     q_pre: np.ndarray, q_up: Optional[np.ndarray], lift: float, mode: str,
                     offset: Optional[np.ndarray], put_back: bool,
                     thumb_first: bool = False) -> Tuple[tlm.Timeline, List[str]]:
        q_turn = None
        if mode == "turn":
            up = self.arms[arm].fk(q_up).translation + [0.0, 0.0, config.PICK_TURN_RAISE]
            q_turn, ok = self.solve_anywhere(arm, pin.SE3(rotation, up), q_up)
            if not ok:
                raise StepError("pick: the hand cannot turn above the table (out of reach)")
        t0 = base.lane_end(arm)
        # Near the edge of the workspace the default timing can exceed MAX_JOINT_SPEED: take more time
        # (1.5x, then 2x; rounded up onto the grid) before refusing. Only the timing changes.
        for k, scale in enumerate(self.PICK_TIME_SCALES):
            new = base.copy()
            t = t0

            def add(name, kind, dur, hand, end_q, target=None, thumb=False):
                nonlocal t
                b = tlm.Block(tlm.new_id(), arm, name, kind, t, dur, hand, np.array(end_q), target, thumb_first=thumb)
                new.lanes[arm].append(b)
                t = round(t + dur, 6)
                return b
            if q_up is not None:
                add("above table", "joint", _grid_up(1.5 * scale), 1.0, q_up)
            if mode == "turn":
                add("turn hand", "joint", _grid_up(1.5 * scale), 1.0, q_turn)
            # thumb first: the thumb turns to opposed during the pre-grasp (fingers open, hand value
            # INSPIRE_THUMB_FIRST), the grasp only bends; the release opens the fingers, the thumb stays opposed
            # while backing out and turns back on the way up (or while backing out when nothing follows)
            th = thumb_first
            pre_h = float(config.INSPIRE_THUMB_FIRST) if th else 1.0
            more = mode == "turn" or q_up is not None
            if mode == "line":
                add("pre-grasp", "line", _grid_up(1.5 * scale), pre_h, q_pre, pin.SE3(rotation, obj + offset), thumb=th)
            else:
                add("pre-grasp", "joint", _grid_up(1.5 * scale), pre_h, q_pre, thumb=th)
            appr = add("approach", "line", _grid_up(2.0 * scale), pre_h, q_pre, pin.SE3(rotation, obj), thumb=th)
            try:
                # grasp holds where the approach ends: build in two passes
                q_grasp = tlm.build(new, self.arms, self.cc).find(appr.id).end_q
                add("grasp", "joint", 1.0, 0.0, q_grasp, thumb=th)
                if lift > 0:
                    add("lift", "line", _grid_up(1.0 * scale), 0.0, q_grasp,
                        pin.SE3(rotation, obj + [0.0, 0.0, lift]))
                if put_back:
                    # the way in, backwards with the object put down and the hand open: the return to the start
                    # then starts where the pick started (open hand; the closed hand or the object would pass the
                    # hip or the table's near edge)
                    if lift > 0:
                        add("put down", "line", _grid_up(1.0 * scale), 0.0, q_grasp, pin.SE3(rotation, obj))
                    add("release", "joint", 1.0, pre_h, q_grasp, thumb=th)
                    out_h = pre_h if more else 1.0
                    if offset is not None:
                        add("back out", "line", _grid_up(2.0 * scale), out_h, q_pre, pin.SE3(rotation, obj + offset),
                            thumb=th)
                    else:
                        add("back out", "joint", _grid_up(2.0 * scale), out_h, q_pre, thumb=th)
                    if mode == "turn":
                        add("turn back", "joint", _grid_up(1.5 * scale), 1.0, q_turn, thumb=th)
                    if q_up is not None:
                        add("back above table", "joint", _grid_up(1.5 * scale), 1.0, q_up, thumb=th)
                built = tlm.build(new, self.arms, self.cc)
                return built, [b.id for b in new.lanes[arm][len(base.lanes[arm]):]]
            except StepError as e:
                if "too fast" not in str(e) or k == len(self.PICK_TIME_SCALES) - 1:
                    raise
        raise AssertionError("unreachable")

    def add_pick(self, arm: str, obj_xyz, rotation: np.ndarray, approach: str = "front",
                 approach_dist: float = 0.10, lift: float = 0.08, put_back: bool = False,
                 thumb_first: bool = False) -> List[str]:
        """Pre-grasp (joint 1.5 s, hand opens), approach (line 2.0 s), grasp (1.0 s, hand closes),
        lift (line 1.0 s; left out when lift <= 0), back to back at the end of `arm`'s lane. Over the
        table (on, object above its top, hand below the clearance height) an "above table" joint move
        (1.5 s) raises the hand first. `put_back`: then put down, release, back out and back above the table.
        Hand orientation = `rotation`. All or nothing. Returns the new block ids."""
        built, ids = self._pick(self.tl, arm, obj_xyz, rotation, approach, approach_dist, lift, put_back, thumb_first)
        self._push(built)
        return ids

    def hand_rotation(self, side: str, approach: str) -> np.ndarray:
        """Hand orientation for an approach direction: the hand (wrist +x) points along the motion.
        front: forward (+x); above: down (-z); side: across toward the body's midline."""
        r_fwd = self.arms[side].fk(np.zeros(7)).rotation      # zero pose: hand points forward
        if approach == "front":
            return r_fwd
        if approach == "above":
            return pin.utils.rotate("y", np.pi / 2) @ r_fwd
        return pin.utils.rotate("z", np.pi / 2 if side == "right" else -np.pi / 2) @ r_fwd

    ROLLS_DEG = (0, 30, -30, 60, -60, 90, -90)      # hand roll about its own pointing axis
    FRONT_TILTS_DEG = (0, 20, 40)                    # front approach: hand tilted down

    def orientation_variants(self, side: str, approach: str, first_roll: Optional[float] = None):
        """Hand orientations for an approach, most natural first: the base orientation, then rolled
        about the pointing axis and (front) tilted down. The pointing direction is what matters for a
        grasp; a 7-DoF arm often reaches a spot only with some roll or tilt. `first_roll` (deg) is tried
        first at every tilt, e.g. the palm down for a bag lying on the table (config.PICK_FIRST_ROLL)."""
        base = self.hand_rotation(side, approach)
        tilts = self.FRONT_TILTS_DEG if approach == "front" else (0,)
        rolls = self.ROLLS_DEG if first_roll is None else \
            (first_roll,) + tuple(r for r in self.ROLLS_DEG if r != first_roll)
        out = []
        for tilt in tilts:
            tilted = pin.utils.rotate("y", np.radians(tilt)) @ base       # world y: tip goes down
            for roll in rolls:
                out.append((tilt, roll, tilted @ pin.utils.rotate("x", np.radians(roll))))
        return out

    def _quick_reach(self, side: str, rotation: np.ndarray, obj: np.ndarray, offset: np.ndarray,
                     tl: tlm.Timeline) -> bool:
        """Cheap pre-check: pre-grasp and grasp poses solvable from the lane's end or the rest pose."""
        arm = self.arms[side]
        q_prev, _ = self.lane_end_pose(side, tl)
        for start in (q_prev, arm.q_rest):
            q_pre, ok = arm.solve(pin.SE3(rotation, obj + offset), start)
            if ok and arm.solve(pin.SE3(rotation, obj), q_pre)[1]:
                return True
        return False

    def grasp_radius(self) -> float:
        """How far the palm centre stays from grasp_point(): a standing bottle's radius or a ball's, so the
        palm ends on its surface; 0 for chips (taken from above at the top of the bag)."""
        tg = self.scene.target
        return 0.0 if tg.kind == "chips" else float(tg.size[0]) / 2

    def grasp_point(self) -> np.ndarray:
        """Where Plan pick sends the hand for the current target: its centre, except a lying chips bag,
        which is taken from above at its top centre -- raised, when the table is on, to the lowest
        height the hand may reach over the table (its capsule + the margin; a 5 cm bag is lower)."""
        tg = self.scene.target
        c = np.asarray(tg.center, dtype=float)
        if tg.kind != "chips":
            return c
        z = c[2] + tg.size[2] / 2                                    # top of the bag
        t = self.scene.table
        if t is not None and t.enabled and c[2] > t.top_z:
            z = max(z, t.top_z + config.SCENE_MARGIN + config.HAND_CAPSULE_RADIUS + 0.005)
        return np.array([c[0], c[1], z])

    def plan_pick(self, obj_xyz, approach_dist: float = 0.10, lift: float = 0.08,
                  replace: bool = False, arm: str = "auto", approaches=None,
                  progress=None, cancel=None, grasp_radius: float = 0.0, put_back: bool = False,
                  first_roll: Optional[Dict[str, float]] = None,
                  thumb_first: bool = False) -> Tuple[str, str, List[str]]:
        """Pick the object at obj_xyz automatically: the arm on the object's side first, then the
        other; approaches front, above, side; for each, hand orientations from orientation_variants().
        The first candidate that is reachable, collision-free and within the speed limit wins; its
        blocks go to the end of that arm's lane (`replace`: both lanes are cleared first).
        Returns (arm, description, new block ids); nothing changes if none works.
        `approaches`: the order to try (default APPROACH_DIRS). `progress(i, n, label)` is called before
        each candidate; `cancel` (a threading.Event) stops the search between candidates. Safety: gives
        up after config.PICK_TIME_LIMIT_S seconds with the reasons found so far.
        `grasp_radius` > 0 (a bottle's or ball's radius, grasp_radius()): obj_xyz is the object's centre and the
        palm centre goes to its surface, `grasp_radius` from the centre along the way the palm faces in that
        candidate's hand orientation (config.PALM_NORMAL_TCP): the right hand takes a bottle at its right side.
        `put_back`: after the lift the object is put down, released, and the hand backs out the way it came
        (add_pick). `first_roll` {side: deg}: the hand roll tried first (config.PICK_FIRST_ROLL). `thumb_first`: the
        grasp (and release) turn the thumb first, then bend (config.INSPIRE_THUMB_FIRST; a bottle or a ball)."""
        obj = np.asarray(obj_xyz, dtype=float)
        deadline = time.monotonic() + config.PICK_TIME_LIMIT_S
        sides = ["right", "left"] if obj[1] <= 0 else ["left", "right"]
        if arm in config.SIDES:
            sides = [arm]                                  # the user chose the arm
        base = self.tl.emptied() if replace else self.tl
        reasons = {}
        order = tuple(approaches or APPROACH_DIRS)
        plan = [(side, approach, v) for side in sides for approach in order
                for v in self.orientation_variants(side, approach, (first_roll or {}).get(side))]
        for i, (side, approach, (tilt, roll, rot)) in enumerate(plan, 1):
            if cancel is not None and cancel.is_set():
                raise StepError("Plan pick cancelled")
            if progress is not None:
                progress(i, len(plan), f"{side}/{approach}")
            offset = self._approach_offset(side, approach, approach_dist)
            goal = obj - grasp_radius * (rot @ np.array(config.PALM_NORMAL_TCP[side], dtype=float))
            if time.monotonic() > deadline:
                why = "; ".join(list(reasons.values())[:3]) or "no candidate finished"
                raise StepError(f"no arm/approach can pick at ({obj[0]:.2f}, {obj[1]:.2f}, {obj[2]:.2f}) "
                                f"(gave up after {config.PICK_TIME_LIMIT_S:.0f} s): {why}")
            if not self._quick_reach(side, rot, goal, offset, base):
                reasons.setdefault("out of reach", f"{side}/{approach}")
                continue
            try:
                built, ids = self._pick(base, side, goal, rot, approach, approach_dist, lift, put_back, thumb_first)
            except StepError as e:
                reasons.setdefault(str(e).split(":")[0], str(e))
                continue
            self._push(built)
            extra = "".join([f", tilted {tilt} deg" if tilt else "", f", rolled {roll} deg" if roll else ""])
            return side, f"{approach}{extra}", ids
        why = "; ".join(list(reasons.values())[:3])
        raise StepError(f"no arm/approach can pick at ({obj[0]:.2f}, {obj[1]:.2f}, {obj[2]:.2f}): {why}")

    # ── editing blocks ──
    def set_times(self, block_id: str, start: float, duration: float) -> None:
        """New start and duration (both snapped to 0.1 s, halves up); no overlap inside a lane."""
        start, dur = tlm.snap(start), self._duration(duration)
        if start < 0:
            raise StepError("a block cannot start before 0 s")
        new = self.tl.copy()
        b = new.find(block_id)
        i0, i1 = _samples(start), _samples(start) + _samples(dur)
        for o in new.lanes[b.side]:
            if o.id != b.id and o.i0 < i1 and i0 < o.i1:
                raise StepError(f"'{b.name}' would overlap '{o.name}'")
        b.start, b.duration = start, dur
        self._commit(new)

    def delete(self, block_id: str) -> None:
        """Delete a block; the arm holds instead and later blocks of the lane start from there."""
        new = self.tl.copy()
        b = new.find(block_id)
        new.lanes[b.side] = [o for o in new.lanes[b.side] if o.id != block_id]
        self._commit(new)

    def set_hand_end(self, block_id: str, value: float) -> None:
        """Hand state (1 open, 0 closed) at the end of a block; the next block of the lane starts from it."""
        if not 0.0 <= float(value) <= 1.0:
            raise StepError("hand: 0 (closed) .. 1 (open)")
        new = self.tl.copy()
        new.find(block_id).hand_end = float(value)
        self._commit(new)

    @staticmethod
    def _holds_follow(tl: tlm.Timeline, b: tlm.Block, old_end: np.ndarray, q_end: np.ndarray) -> None:
        """Joint blocks right after b that only HOLD its old end (e.g. grasp after approach) hold the new one."""
        for o in sorted((o for o in tl.lanes[b.side] if o.i0 > b.i0), key=lambda o: o.i0):
            if o.kind != "joint" or np.max(np.abs(o.end_q - old_end)) > HOLD_TOL:
                break
            o.end_q = np.array(q_end)

    def move_point(self, block_id: str, target: pin.SE3) -> None:
        """Move a block's end point (hand pose) to `target`. Line block: new target. Joint block: its
        end re-solved by IK. Following hold blocks move with it. All or nothing."""
        new = self.tl.copy()
        b = new.find(block_id)
        old_end = np.array(b.traj[-1])
        if b.kind == "line":
            line = gc.line_traj(self.arms[b.side], self._q_before(new, b), target, b.k + 1)
            if line is None:
                raise StepError(f"'{b.name}': the {b.side} hand's straight line to that point cannot be "
                                "followed (out of reach or an arm flip)")
            b.target, q_end = pin.SE3(target), np.array(line[-1])
        else:
            q_end, ok = self.solve_anywhere(b.side, target, old_end)
            if not ok:
                raise StepError(f"'{b.name}': that point is out of reach with this hand orientation")
            b.end_q = np.array(q_end)
        self._holds_follow(new, b, old_end, q_end)
        self._commit(new)

    def set_block_pose(self, block_id: str, q: np.ndarray) -> None:
        """The block ends at arm angles q (e.g. the robot's pose): it becomes a joint block to q.
        Following hold blocks move with it. All or nothing."""
        new = self.tl.copy()
        b = new.find(block_id)
        old_end = np.array(b.traj[-1])
        b.kind, b.target, b.end_q = "joint", None, np.array(q, dtype=float)
        self._holds_follow(new, b, old_end, b.end_q)
        self._commit(new)

    def clear(self) -> None:
        """New sequence: no blocks (home is kept). Undoable."""
        self._commit(self.tl.emptied())

    def set_home(self, q, label: str = "editor pose") -> None:
        """New home; `label` says how it was set (shown in the GUI, follows undo/redo)."""
        new = self.tl.copy()
        new.home = _copy_q(q)
        new.home_label = label
        self._commit(new)

    # ── files ──
    def to_sequence(self) -> dict:
        if not self.tl.blocks():
            raise StepError("nothing to save: add a move first")
        problem = self.scene_problem
        if problem:
            raise StepError(f"the sequence hits the table: {problem}. Move the table or change the moves")
        seq = sq.new_sequence(self.home, tlm.compile_steps(self.tl))
        seq["timeline"] = tlm.to_json(self.tl)
        seq["scene"] = self.scene.to_json()
        return seq

    def save(self, name: str) -> str:
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        os.makedirs(config.SEQUENCE_DIR, exist_ok=True)
        path = os.path.join(config.SEQUENCE_DIR, name + ".json")
        sq.save(self.to_sequence(), path)
        self.tl.source = name                   # origin only, not an edit: no rebuild, no undo entry
        return path

    def export_grasp_result(self, obj: Optional[str], side: str, role: str, overwrite: bool = False,
                            dest_dir: Optional[str] = None) -> "gx.ExportResult":
        """Export the current sequence (what Save would write) as a grasp stage for the arm server
        (<obj>_<side>_<role>.json, a home <side>_home.json). Returns gx.ExportResult (path, end TCP, stage
        paths checked / not checked); raises gx.GraspExportError with every problem."""
        return gx.export_result(self.to_sequence(), obj, side, role, dest_dir=dest_dir, overwrite=overwrite,
                                source=self.tl.source, arms=self.arms, checker=self.cc)

    def export_grasp(self, obj: Optional[str], side: str, role: str, overwrite: bool = False,
                     dest_dir: Optional[str] = None) -> Tuple[str, np.ndarray]:
        """export_grasp_result() as (path, end TCP)."""
        r = self.export_grasp_result(obj, side, role, overwrite, dest_dir)
        return r.path, r.tcp

    @staticmethod
    def saved_names() -> List[str]:
        """Saved sequences in SEQUENCE_DIR, newest first (hidden files such as .robot_run excluded)."""
        if not os.path.isdir(config.SEQUENCE_DIR):
            return []
        files = [f for f in os.listdir(config.SEQUENCE_DIR) if f.endswith(".json") and not f.startswith(".")]
        files.sort(key=lambda f: os.path.getmtime(os.path.join(config.SEQUENCE_DIR, f)), reverse=True)
        return [f[:-5] for f in files]

    @staticmethod
    def exists(name: str) -> bool:
        return os.path.isfile(os.path.join(config.SEQUENCE_DIR, name + ".json"))

    @staticmethod
    def delete_saved(name: str) -> None:
        """Remove sequences/NAME.json (the editor's own hidden files can never be deleted)."""
        if (name or "").startswith("."):
            raise StepError("the editor's own files cannot be deleted")
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        try:
            os.remove(os.path.join(config.SEQUENCE_DIR, name + ".json"))
        except FileNotFoundError:
            raise StepError(f"no saved sequence '{name}'")

    def load(self, name: str) -> Optional[str]:
        """Open a saved sequence (its timeline, or for old files the steps back to back). Undoable;
        clears redo. On any failure nothing changes.

        The file's scene (its table) becomes the scene; a file without one has none (no table), as it
        was checked without. A file without a pick target keeps the current one (it is no obstacle). The
        scene is not undone by Undo.

        A stored timeline that cannot be read or built (a damaged file) is replaced by the file's
        steps, which is exactly what the player would play; the returned warning says so (else None)."""
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        seq = sq.validate_sequence(os.path.join(config.SEQUENCE_DIR, name + ".json"))
        old_scene = self.scene
        new_scene = scn.from_sequence(seq)
        if new_scene.target is None and old_scene.target is not None:
            new_scene = new_scene.with_object(old_scene.target)
        self._use_scene(new_scene)                         # the load is built against the file's scene
        try:
            return self._load_built(name, seq)
        except BaseException:
            self._use_scene(old_scene)
            raise

    def _load_built(self, name: str, seq: dict) -> Optional[str]:
        damaged = (KeyError, TypeError, ValueError, AttributeError)    # StepError is a ValueError
        warning = None
        built = None
        if "timeline" in seq:
            try:
                home = {s: np.array(seq["home"][s], dtype=float) for s in config.SIDES}
                built = tlm.build(tlm.from_json(seq["timeline"], home), self.arms, self.cc)
            except damaged as e:
                warning = (f"{name}: its timeline is damaged ({e}); opened its saved steps instead "
                           "(exactly what the robot would play)")
        if built is None:
            try:
                built = tlm.build(tlm.from_steps(seq), self.arms, self.cc)
            except damaged as e:
                raise StepError(f"{name}: timeline is damaged ({e})")
        built.source, built.home_label = name, f"from {name}"
        self._push(built)
        self.load_warning = warning
        return warning


# ── Robot: player.py as a separate process (here, or on the G1 through g1_agent.py) ────────────────
# robot_runner.py: LocalRunner (the default) and RemoteRunner (MOTION_STUDIO_ROBOT=remote).
RobotRunner = LocalRunner        # the local backend under its old name



# ── GUI ──────────────────────────────────────────────────────────────────────────────────────────

class EditorApp:
    BLUE, RED = (90, 160, 230), (230, 60, 60)
    STEP_NAME_DEFAULT = "move"

    def __init__(self, host: str = config.EDITOR_HOST, port: int = config.EDITOR_PORT):
        import viser
        from viser.extras import ViserUrdf
        import trimesh

        self.studio = Studio(scene=scn.Scene.default())    # the default table, on
        self.lock = threading.RLock()
        self._plan_cancel = threading.Event()        # set by Cancel planning; Plan pick checks it between candidates
        self.q = _copy_q(self.studio.home)
        self.hands = {s: 1.0 for s in config.SIDES}
        self.side = "right"
        self._syncing = False
        self._playing = False
        self.sel: Optional[str] = None           # id of the selected timeline block
        self._seen_tl = self.studio.tl           # the editor pose follows an edit when tl changes
        self._lane_sliders: Dict[str, object] = {}
        self._lane_shape = None                  # (blocks per lane, total) the sliders were built for
        self._slider_pending: Dict[str, tuple] = {}
        self._slider_timer: Optional[threading.Timer] = None
        # the draggable timeline page (iframe in the Sequence tab); edits come back through _on_timeline_edit
        self.timeline_server = TimelineServer(config.EDITOR_HOST, config.TIMELINE_PORT, self._on_timeline_edit)
        self.timeline_server.start()

        self.server = viser.ViserServer(host=host, port=port, label="G1 Motion Studio")
        # EN | JP: every label, hint, option and text made through server.gui from here on follows the switch
        self.lang = i18n.Language(self.server, os.environ.get("MOTION_STUDIO_LANG", "en"))
        # every status line also as a coloured notification (red / orange / green); MOTION_STUDIO_BANNER=0: off
        self.banner = status_banner.Banner(self.server, os.environ.get("MOTION_STUDIO_BANNER", "1") != "0")
        # origin = pelvis, with axes; the floor grid and a height dimension at config.PELVIS_HEIGHT
        self.server.scene.add_frame("/origin", axes_length=0.1, axes_radius=0.004, origin_radius=0.012)
        self.server.scene.add_label("/origin/label", "origin (0,0,0) = pelvis", position=(0.0, 0.06, 0.03),
                                    font_screen_scale=0.8)
        self._floor_drawn = None
        self._draw_floor()
        import yourdfpy
        urdf = yourdfpy.URDF.load(config.URDF_PATH, mesh_dir=config.MESH_DIR,
                                  build_collision_scene_graph=False, load_collision_meshes=False)
        # live view: this frame carries the pelvis tilt (IMU) and keeps the feet on the floor
        self.robot_frame = self.server.scene.add_frame("/robot", show_axes=False)
        # groups of the arm editor's 3D helpers, hidden while the Whole body tab shows its pose
        self.arm_groups = [self.server.scene.add_frame(n, show_axes=False) for n in ("/seq", "/com", "/hands")]
        self.urdf = ViserUrdf(self.server, urdf, root_node_name="/robot")
        self.urdf_names = list(self.urdf.get_actuated_joint_names())
        self.motor_tint = mt.TempOverlay(self.server.scene, urdf)   # motor temperatures (display only)
        self._motors: Optional[dict] = None      # last motor temperatures / voltages / errors (live data)

        # The hand: with the hand model the URDF draws it (fingers at the hand values) and a colliding hand
        # gets a red overlay of its collision hulls; the hand-less model draws the collision capsule.
        self.fingers = self.studio.cc.fingers
        self.capsules = {}
        self._hand_hit_nodes: Dict[str, object] = {}
        if not self.fingers.present:
            cap = trimesh.creation.capsule(height=max(config.HAND_CAPSULE_LENGTH - 2 * config.HAND_CAPSULE_RADIUS, 1e-3),
                                           radius=config.HAND_CAPSULE_RADIUS, count=[12, 12])
            cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            cap.apply_translation([config.HAND_CAPSULE_LENGTH / 2, 0, 0])
            for s in config.SIDES:
                self.capsules[s] = {
                    c: self.server.scene.add_mesh_simple(f"/hands/{s}_{c}", cap.vertices, cap.faces,
                                                         color=col, opacity=0.6, visible=(c == "ok"))
                    for c, col in (("ok", self.BLUE), ("hit", self.RED))}
        self.tcp_marker = self.server.scene.add_icosphere("/tcp", radius=0.012, color=(255, 200, 0))
        # Pick target (ball / bottle / chips): drag its gizmo (at the object's centre = the grasp point) to
        # where the object is, then "Plan pick" (translation only; the yaw is a slider).
        tg = self.studio.target
        self.ball = self.server.scene.add_transform_controls(
            "/pick_ball", scale=0.12, disable_rotations=True, position=tg.position)
        self.obj_marker = None
        self.carry = Carry()                       # the target carried by a hand in preview / live view (display only)
        self._target_drawn = None
        self.ball_label = None
        self._label_lock = threading.Lock()
        self._draw_target()
        self.gizmo = self.server.scene.add_transform_controls("/target", scale=0.15)
        self.balance = balance.Balance(self.studio.cc.model, self.studio.cc.geom, self.studio.cc.fingers)
        self._com_info = {}                      # "sim" / "robot" -> (com, margin) of the last drawing
        self._com_nodes = {}                     # "sim" / "robot" -> ball + shadow handles, last redraw
        self._com_md_at = 0.0
        self.server.on_client_connect(self._on_client)
        self.server.on_client_disconnect(self._on_client_gone)
        self.robot_log: List[str] = []
        self._edit = None                        # id of the block whose end point is being dragged
        self._edit_gizmo = None
        self._seq_nodes = []
        # local (player.py here) or remote (g1_agent.py on the G1): MOTION_STUDIO_ROBOT
        self.runner = make_runner(self._robot_line, on_state=self._show_robot, on_status=self._on_runner_status)
        # _show_robot runs on the runner's pump thread: own pinocchio Data, so it never races the
        # IK/FK of GUI callbacks that use arm.data
        self._view_data = {s: self.studio.arms[s].model.createData() for s in config.SIDES}
        self._sig_cache = None                   # (timeline, scene, json of its compiled sequence)
        self._scene_nodes: Dict[str, object] = {}   # scene object part name -> box handle
        self._scene_drawn = None                 # (visual boxes, parts drawn red) currently shown
        self._table_timer: Optional[threading.Timer] = None
        self._table_syncing = False
        self._robot_view = False                 # 3D model shows the real robot (run or live view)
        self.wbp = WholeBodyPanel(self)          # Whole body tab (simulation only)
        self.sgp = SlideGraspPanel(self)         # Slide grasp tab (humanoid-g1's slide grasp, simulated)
        self._build_gui()
        self._sync_table_ui()
        self._sync_target_ui()
        self._update_standing_com()
        self._changed()
        self._refresh(move_gizmo=True)

    def _draw_floor(self) -> None:
        """Floor grid and the pelvis height dimension at config.PELVIS_HEIGHT (redrawn when it changes)."""
        h = float(config.PELVIS_HEIGHT)
        if self._floor_drawn == h:
            return
        self._floor_drawn = h
        sc, dim_y = self.server.scene, 0.32
        sc.add_grid("/grid", width=2.0, height=2.0, position=(0.0, 0.0, -h))
        sc.add_line_segments(
            "/dim/pelvis_height",
            np.array([[[0.0, dim_y, -h], [0.0, dim_y, 0.0]],          # vertical: floor -> origin height
                      [[0.0, 0.0, 0.0], [0.0, dim_y, 0.0]],           # from the origin out to the line
                      [[0.0, dim_y - 0.03, -h], [0.0, dim_y + 0.03, -h]],
                      [[0.0, dim_y - 0.03, 0.0], [0.0, dim_y + 0.03, 0.0]]]),
            (230, 160, 0), thickness=0.004)
        sc.add_label("/dim/pelvis_height_label", f"{h:.3f} m above floor",
                     position=(0.0, dim_y + 0.02, -h / 2), font_screen_scale=0.8)
        if getattr(self, "info_md", None) is not None:
            self.info_md.content = self._info_text()

    @staticmethod
    def _info_text() -> str:
        h = config.PELVIS_HEIGHT
        return ("Origin **(0, 0, 0) = pelvis**; metres: **x** forward, **y** left, **z** up.\n\n"
                "| | |\n|---|---|\n"
                f"| Height (sole to head) | {config.ROBOT_HEIGHT:.2f} m |\n"
                f"| Origin above floor (standing) | {h:.3f} m |\n"
                f"| Shoulders above origin | {config.SHOULDER_HEIGHT:.2f} m |\n"
                f"| Shoulder joints apart | {config.SHOULDER_WIDTH:.2f} m |\n"
                f"| Arm reach (shoulder to palm) | {config.ARM_REACH:.2f} m |\n\n"
                f"Floor: z = {-h:+.3f}. A 0.75 m table top: z = {0.75 - h:+.3f}.")

    @staticmethod
    def _on_client(client):
        """Start each browser close to the arms, looking at the workspace in front of the chest."""
        client.camera.position = (1.1, -0.9, 0.55)
        client.camera.look_at = (0.15, -0.05, 0.05)

    def _on_client_gone(self, _client):
        """Nobody is watching any more (Wi-Fi drop, tab closed): stop a robot run, arms released."""
        if not self.server.get_clients() and self.runner.stop():
            self._robot_line("browser disconnected: stopping the robot run (arms released smoothly)")

    # ── GUI layout ──
    def _build_gui(self):
        g = self.server.gui
        # language first (top of the panel), then: what just happened, and STOP
        self.lang_grp = g.add_button_group("Language", ["EN", "JP"])
        self.lang_grp.on_click(lambda ev: self._on_language("ja" if ev.target.value == "JP" else "en"))
        self.status = g.add_markdown("**Status:** ready")             # wraps: long reasons stay readable
        self.stop_btn = g.add_button("STOP robot", color="red", hint="Releases the arms smoothly over 3 s")
        self.reset_grp = g.add_button_group("Reset", ["New sequence", "Arm to home", "View"])
        self.show_com = g.add_checkbox("Show center of mass", True,
                                       hint="Grey = standing normally (default arms); red = simulated (editor "
                                            "pose or the planned pose during a run); blue = the real robot "
                                            "(live view or run)")
        self.show_labels = g.add_checkbox("Show step labels", True,
                                          hint="The name, time and position next to each step's point in 3D "
                                               "(the points and hand paths stay)")
        self.com_md = g.add_markdown("")
        tabs = g.add_tab_group()

        # ── Build: where the hand should go ──
        with tabs.add_tab("Build"):
            tg = self.studio.target
            g.add_markdown("Choose the **target**, drag it (green) to the object, then plan the pick.")
            self.target_type = g.add_dropdown("Target", [config.TARGET_LABELS[k] for k in config.TARGET_TYPES],
                                              initial_value=tg.label,
                                              hint="The hand grasps its centre. Not checked for collision")
            self.pick_xyz = g.add_vector3("Target centre xyz (m)", tg.position, step=0.01,
                                          hint="Pelvis frame; the centre is the grasp point")
            self.target_yaw = g.add_slider("Target yaw (deg)", *config.TARGET_YAW_RANGE_DEG, 1.0, tg.yaw_deg,
                                           hint="Turn about the vertical; 0 = facing the G1")
            self.place_btn = g.add_button("Place on table", hint="Stand the target on the table top (x, y kept)")
            self.target_md = g.add_markdown("")
            with g.add_folder("Target size", expand_by_default=False):
                self.target_w = g.add_number("Width / diameter (cm)", tg.size[1] * 100, step=0.5,
                                             min=config.TARGET_SIZE_RANGE[0] * 100,
                                             max=config.TARGET_SIZE_RANGE[1] * 100)
                self.target_h = g.add_number("Height (cm)", tg.size[2] * 100, step=0.5,  # chips: lying, ~5 cm
                                             min=config.TARGET_SIZE_RANGE[0] * 100,
                                             max=config.TARGET_SIZE_RANGE[1] * 100)
                self.target_d = g.add_number("Depth (cm)", tg.size[0] * 100, step=0.5,
                                             min=config.TARGET_SIZE_RANGE[0] * 100,
                                             max=config.TARGET_SIZE_RANGE[1] * 100,
                                             hint="Chips bag only: front-back size (the bag lies flat)")
            self.pick_dist = g.add_number("Approach distance (m)", 0.10, min=0.02, max=0.3, step=0.01)
            self.pick_lift = g.add_number("Lift height (m)", 0.08, min=0.0, max=0.3, step=0.01)
            self.do_lift = g.add_checkbox("Lift after grasp", True, hint="Off: the pick ends holding at the grasp")
            self.after_grasp = g.add_dropdown("After the grasp", list(self.AFTER_GRASP), initial_value="put it back",
                                              hint="put it back: put down, open, back out the way in (safe return, "
                                                   "both hands); hold: keep holding (the return may be refused)")
            self.sag_cm = g.add_number("Sag compensation (cm)", config.PICK_SAG_COMPENSATION_CM.get(tg.kind, 0.0),
                                       min=0.0, max=10.0, step=0.5,
                                       hint="Plan pick aims this much higher: the arms hang 5-6 cm below the "
                                            "command at a reach (chips default 5, else 0)")
            self.pick_arm = g.add_dropdown("Pick with", ["auto", "right", "left"],
                                           hint="auto: the arm on the target's side first")
            self.replace_seq = g.add_checkbox("Replace sequence", True, hint="Off: add the pick at the end of the arm's lane")
            self.plan_btn = g.add_button("Plan pick at target", color="green",
                                         hint="With the table on, the hand is first raised above the table top")
            self.plan_cancel_btn = g.add_button("Cancel planning", disabled=True,
                                                hint="Stops a Plan pick that is still searching (it can take a minute)")
            with g.add_folder("Table"):
                lo_hi = {k: [v * 100 for v in r] for k, r in scn.Table.RANGES.items()}
                self.table_on = g.add_checkbox("Show table", config.TABLE_SHOWN,
                                               hint="Off: no table drawn and no table check")
                self.table_h = g.add_slider("Height (cm)", *lo_hi["height"], 0.5, config.TABLE_HEIGHT * 100,
                                            hint="Floor to the TOP surface")
                self.table_edge = g.add_slider("Near edge from waist (cm)", *lo_hi["edge_x"], 1.0,
                                               config.TABLE_EDGE_X * 100,
                                               hint="Pelvis origin to the table's near edge, forward (x)")
                self.table_shift = g.add_slider("Shift left (+) / right (-) (cm)", *lo_hi["shift_y"], 1.0,
                                                config.TABLE_SHIFT_Y * 100)
                self.table_md = g.add_markdown("")
            with g.add_folder("Move the hand"):
                self.arm_dd = g.add_dropdown("Arm", list(config.SIDES), initial_value=self.side)
                self.xyz = g.add_vector3("Hand xyz (m)", (0.3, -0.2, 0.1), step=0.01)
                self.move_btn = g.add_button("Move hand to xyz")
                self.take_pose_btn = g.add_button("Take robot's arm pose",
                                                  hint="Read the G1's real arms (read-only); then Add move")
                self.hand_sliders = {s: g.add_slider(f"{s} hand (1 open, 0 closed)", 0.0, 1.0, 0.05, 1.0)
                                     for s in config.SIDES}
            with g.add_folder("Add move"):
                self.step_name = g.add_text("Name", self.STEP_NAME_DEFAULT,
                                            hint="Left at 'move': numbered move1, move2, ...")
                self.step_arms = g.add_dropdown("Arms", ["right", "left", "both"],
                                                hint="A block at the end of the arm's lane; both: one block per "
                                                     "lane, starting together. The other arm holds.")
                self.step_kind = g.add_dropdown("Motion", ["joint (fast)", "line (precise)"])
                self.step_dur = g.add_number("Duration (s)", 1.0, min=0.2, max=30.0, step=0.1)
                self.add_btn = g.add_button("Add move")
            with g.add_folder("Advanced", expand_by_default=False):
                self.sliders = []
                for i, suffix in enumerate(config.ARM_JOINT_SUFFIXES):
                    lo, hi = self.studio.arms[self.side].lower[i], self.studio.arms[self.side].upper[i]
                    self.sliders.append(g.add_slider(suffix, float(lo), float(hi), 0.01, float(self.q[self.side][i])))
                self.pick_dir = g.add_dropdown("Manual pick: approach", list(APPROACH_DIRS))
                self.pick_btn = g.add_button("Manual pick (arm + gizmo orientation)")
                self.home_btn = g.add_button("Use editor pose as home")

        # ── Sequence: what the robot will do ──
        with tabs.add_tab("Sequence"):
            self.tl_html = g.add_html(self.timeline_server.iframe_html())
            self.lanes_box = g.add_folder("Lane sliders")
            with self.lanes_box:
                self.lanes_md = g.add_markdown("_no blocks_")
            self.play_btn = g.add_button("Play preview")
            self.undo_btn = g.add_button("Undo", hint=f"Last {config.UNDO_DEPTH} timeline edits")
            self.redo_btn = g.add_button("Redo")
            with g.add_folder("Selected block"):
                self.card_md = g.add_markdown(self.CARD_NONE)
                self.card_start = g.add_number("Start (s)", 0.0, min=0.0, max=600.0, step=0.1)
                self.card_dur = g.add_number("Duration (s)", 1.0, min=0.2, max=60.0, step=0.1)
                self.card_set = g.add_button("Set", hint="Apply Start and Duration (0.1 s grid)")
                self.card_hand = g.add_dropdown("Hand at end", ["open", "closed"])
                self.card_drag = g.add_button("Drag its point in 3D")
                self.card_take = g.add_button("Take robot's arm pose",
                                              hint="Read the G1's real arm (read-only): this block then ends there "
                                                   "(as a joint move)")
                self.card_del = g.add_button("Delete", color="red")
            with g.add_folder("Home (start pose)"):
                self.home_md = g.add_markdown("Home: **standing pose** (default)")
                self.pose_btn = g.add_button("Use robot pose")
                self.home_reset_btn = g.add_button("Reset to standing")
            with g.add_folder("File"):
                self.file_name = g.add_text("Save as", "new_sequence")
                self.save_btn = g.add_button("Save", hint="Asks before overwriting an existing file")
                self.file_pick = g.add_dropdown("Saved sequences", self._file_options())
                self.load_btn = g.add_button("Load selected")
                self.del_file_btn = g.add_button("Delete selected", hint="Asks first; removes the file")
                self.files_btn = g.add_button("Refresh list")
            with g.add_folder("Export for grasp", expand_by_default=False):
                self.gx_obj = g.add_dropdown("Object", list(gx.OBJECTS))
                self.gx_side = g.add_dropdown("Side", list(gx.SIDES),
                                              hint="Where the object is, seen from the G1: right = right arm + hand")
                self.gx_role = g.add_dropdown("Role", list(gx.ROLES),
                                              hint="approach: from idle, ends open in front of the object; "
                                                   "carry / serve: a pose (last frame); home: back to idle, "
                                                   "no object")
                self.gx_md = g.add_markdown(self._gx_target())
                self.gx_over = g.add_checkbox("Overwrite", False, hint="Replace an existing export of this name")
                self.gx_btn = g.add_button("Export for grasp", hint="Checks the current sequence, then writes it "
                                                                   "for the arm server")

        # ── Whole body: legs, waist and arms, simulation only ──
        with tabs.add_tab("Whole body"):
            self.wbp.build(g)
        with tabs.add_tab("Slide grasp"):
            self.sgp.build(g)

        # ── Robot: play it on the G1 ──
        with tabs.add_tab("Robot"):
            self.hottest_html = g.add_html(mt.hottest_html(None))
            self.backend_md = g.add_markdown(self.runner.status_text())
            g.add_markdown("Stop **g1-armserver** first. Dry run, then Play; **STOP** (top) releases the arms.")
            self.speed = g.add_slider("Speed", config.SPEED_MIN, config.SPEED_MAX, 0.05, config.SPEED_MIN)
            self.ret = g.add_checkbox("Return to start", True)
            self.hold_end = g.add_checkbox(f"Hold at end (max {config.HOLD_AT_END_MAX_S:.0f} s)", False,
                                           hint="Keep the arms at the last pose until STOP robot (or the time "
                                                "limit); replaces Return to start")
            self.dry_btn = g.add_button("Dry run")
            self.run_btn = g.add_button("Play on robot", color="orange", disabled=True)
            self.live_view = g.add_checkbox("Live robot view", False,
                                            hint="3D model follows the real robot (read-only)")
            self.show_temps = g.add_checkbox("Show temperatures", True,
                                             hint=f"Tint each motor in the 3D model while the real robot is shown: "
                                                  f"green, orange from {config.TEMP_WARN_C} °C, red from "
                                                  f"{config.TEMP_HOT_C} °C or on a motor error (display only)")
            self.robot_md = g.add_markdown("_idle_")
            with g.add_folder("Live joints", expand_by_default=False):
                self.joints_md = g.add_markdown(self.JOINTS_IDLE)
            with g.add_folder("Settings", expand_by_default=False):
                self.iface = g.add_text("DDS interface", "eth0",
                                        disabled=self.runner.kind == "remote",
                                        hint="remote: the agent's --iface on the G1 is used")
                self.use_hands = g.add_checkbox("Use hands", False)
                self.pelvis_h = g.add_number(
                    "Pelvis above floor (cm)", config.PELVIS_HEIGHT * 100,
                    min=config.PELVIS_HEIGHT_RANGE[0] * 100, max=config.PELVIS_HEIGHT_RANGE[1] * 100,
                    step=0.1, hint="The floor grid, the centre-of-mass view and the table (its height is from "
                                   "the floor). 70.8 = the G1's odometry, standing in walk mode; check once with "
                                   "a tape")
            with g.add_folder("Info", expand_by_default=False):
                self.info_md = g.add_markdown(self._info_text())

        self.arm_dd.on_update(lambda ev: self._on_arm(ev))
        self.gizmo.on_update(lambda _: self._on_gizmo())
        self.move_btn.on_click(lambda _: self._on_move_xyz())
        for i, sl in enumerate(self.sliders):
            sl.on_update(lambda ev, i=i: self._on_slider(i, ev))
        for s, sl in self.hand_sliders.items():
            sl.on_update(lambda ev, s=s: self._on_hand_slider(s, ev))
        self.add_btn.on_click(lambda _: self._guard(self._on_add, None))
        self.pick_btn.on_click(lambda _: self._guard(self._on_pick, None))
        self.plan_btn.on_click(lambda _: self._guard(self._on_plan, None))
        # Not through _guard: it must work while _on_plan holds the lock.
        self.plan_cancel_btn.on_click(lambda _: self._plan_cancel.set())
        self.ball.on_update(lambda _: self._on_ball())
        self.pick_xyz.on_update(lambda _: self._on_pick_xyz())
        self.target_type.on_update(lambda _: self._on_target_ui("type"))
        for h in (self.target_yaw, self.target_w, self.target_h, self.target_d):
            h.on_update(lambda _: self._on_target_ui("shape"))
        self.place_btn.on_click(lambda _: self._guard(self._on_place, None))
        self.play_btn.on_click(lambda _: self._on_play())
        self.undo_btn.on_click(lambda _: self._guard(self._on_undo, None))
        self.redo_btn.on_click(lambda _: self._guard(self._on_redo, None))
        # block card
        self.card_set.on_click(lambda _: self._guard(self._on_card_set, None))
        self.card_hand.on_update(lambda ev: ev.client is not None and self._guard(self._on_card_hand, None))
        self.card_drag.on_click(lambda _: self._on_card_drag())
        self.card_take.on_click(lambda _: self._on_card_take())
        self.card_del.on_click(lambda _: self._guard(self._on_card_delete, None))
        # home
        self.home_btn.on_click(lambda _: self._guard(lambda: self._set_home(self.q, "editor pose"), None))
        self.home_reset_btn.on_click(lambda _: self._guard(
            lambda: self._set_home(config.HOME, "standing pose (default)"), None))
        self.save_btn.on_click(lambda ev: self._on_save(ev.client))
        self.load_btn.on_click(lambda _: self._guard(self._on_load, None))
        self.del_file_btn.on_click(lambda ev: self._on_delete_saved(ev.client))
        self.files_btn.on_click(lambda _: self._refresh_files())
        for h in (self.gx_obj, self.gx_side, self.gx_role):
            h.on_update(lambda _: self._gx_update())
        self.gx_btn.on_click(lambda _: self._guard(self._on_export_grasp, None))
        self.pose_btn.on_click(lambda _: self._on_robot_pose())
        self.take_pose_btn.on_click(lambda _: self._on_take_robot_pose())
        self.dry_btn.on_click(lambda _: self._on_dry_run())
        self.run_btn.on_click(lambda ev: self._on_play_robot(ev.client))
        self.stop_btn.on_click(lambda _: self._on_stop())
        self.reset_grp.on_click(lambda ev: self._on_reset(ev.target.value, ev.client))
        self.show_com.on_update(lambda _: self._on_show_com())
        self.show_labels.on_update(lambda _: self._redraw_blocks())
        for h in (self.speed, self.use_hands, self.ret, self.hold_end, self.iface):
            h.on_update(lambda _: self._invalidate_dry())
        self.hold_end.on_update(lambda _: setattr(self.ret, "disabled", bool(self.hold_end.value)))
        self.live_view.on_update(lambda _: self._on_live_view())
        self.show_temps.on_update(lambda _: self._tint_motors())
        for h in (self.table_on, self.table_h, self.table_edge, self.table_shift, self.pelvis_h):
            h.on_update(lambda _: self._on_table_ui())

    def _lift(self) -> float:
        """Lift height for a pick; 0 = no lift step."""
        return float(self.pick_lift.value) if self.do_lift.value else 0.0

    # ── center of mass ──
    COM_STYLE = {"stand": ((90, 90, 90), "standing CoM", np.array([0.0, 0.04, 0.05])),
                 "sim": ((220, 40, 40), "simulated CoM", np.array([0.0, 0.04, 0.0])),
                 "robot": ((40, 110, 230), "robot CoM", np.array([0.0, 0.04, -0.05]))}

    def _update_com(self, arms, legs=None, waist=None, rpy=None, which: str = "sim",
                    result: Optional[dict] = None, pose=None, hands=None) -> None:
        """CoM ball, its floor shadow (along gravity), the support area and the margin (display only).

        which = "stand": the reference, the G1 standing normally with its default arms (config.HOME);
        "sim": the editor's model (standing legs, waist straight, upright);
        "robot": the measured arms, legs, waist and IMU tilt.
        result: evaluate_tilted() of this pose if already computed; pose: (R, t) pelvis in the scene
        (live view: tilted model), else the pelvis is the scene origin. Numbers stay in the pelvis frame.
        hands: {side: 0..1} finger pose of the hand model (None = open).
        """
        if getattr(self, "show_com", None) is None or not self.show_com.value:
            return
        if result is not None:
            r = result
        else:                                    # the upright model: shadow and outline on the floor grid
            r = self.balance.evaluate_tilted(arms, legs, waist, rpy,
                                             floor_z=-config.PELVIS_HEIGHT if pose is None else None, hands=hands)
        com, m = r["com"], r["margin"]
        rot, t = pose if pose is not None else (np.eye(3), np.zeros(3))
        com_s = rot @ com + t                    # where to draw it
        color, title, offset = self.COM_STYLE[which]
        sc, base = self.server.scene, f"/com/{which}"
        lift = np.array([0.0, 0.0, 0.003])
        shadow = rot @ r["shadow"] + t + lift
        # The robot streams at 30 Hz: re-creating nodes that fast never lets the browser draw them, so the
        # balls move in place every frame and the rest is redrawn only when it moved > 5 mm (max 2 Hz).
        n = self._com_nodes.get(which)
        if n is None:
            n = self._com_nodes[which] = {
                "ball": sc.add_icosphere(f"{base}/ball", radius=0.025, color=color, position=com_s),
                "shadow": sc.add_icosphere(f"{base}/shadow", radius=0.02, color=color, position=shadow,
                                           scale=(1.0, 1.0, 0.15)),
                "drawn": None, "at": 0.0}
        n["ball"].position, n["shadow"].position = com_s, shadow
        self._com_info[which] = (com, m)
        poly = r["poly"] @ rot.T + t + lift
        now, drawn = time.monotonic(), n["drawn"]
        if drawn is None or (now - n["at"] >= 0.5 and (
                np.linalg.norm(com_s - drawn[0]) > 0.005 or len(poly) != len(drawn[1])
                or np.max(np.abs(poly - drawn[1])) > 0.005 or (m > 0) != (drawn[2] > 0))):
            n["drawn"], n["at"] = (com_s, poly, m), now
            sc.add_line_segments(f"{base}/drop", np.array([[com_s, shadow]]), color, thickness=0.002)
            edge = color if which == "robot" else (
                (40, 160, 70) if m > 0.02 else (230, 160, 0) if m > 0 else (230, 40, 40))
            if which != "stand":                 # same feet as the simulated pose
                sc.add_line_segments(f"{base}/support", np.stack([poly, np.roll(poly, -1, axis=0)], axis=1),
                                     edge, thickness=0.004 if which == "sim" else 0.002)
            text = f"{title} ({com[0]:+.3f}, {com[1]:+.3f}, {com[2]:+.3f}) · {self._margin_words(m)}"
            if which == "robot" and "sim" in self._com_info:
                text += f" · {np.linalg.norm(com - self._com_info['sim'][0]) * 100:.1f} cm from simulated"
            sc.add_label(f"{base}/label", text, position=com_s + offset, font_screen_scale=0.8)
        self._com_summary()

    @staticmethod
    def _margin_words(m: float) -> str:
        return f"{'inside' if m > 0 else 'OUTSIDE'} feet by {abs(m) * 100:.1f} cm"

    def _com_summary(self, force: bool = False) -> None:
        """One line per CoM under the checkbox (at most 5 updates/s: the robot streams at 30 Hz)."""
        now = time.monotonic()
        if not force and now - self._com_md_at < 0.2:
            return
        self._com_md_at = now
        lines, info = [], self._com_info
        for which, dot in (("stand", "⚪"), ("sim", "🔴"), ("robot", "🔵")):
            if which not in info:
                continue
            com, m = info[which]
            line = (f"{dot} **{self.COM_STYLE[which][1]}** ({com[0]:+.3f}, {com[1]:+.3f}, {com[2]:+.3f}), "
                    f"{self._margin_words(m)}")
            if which != "stand" and "stand" in info:
                line += f" · {np.linalg.norm(com - info['stand'][0]) * 100:.1f} cm from standing"
            lines.append(line)
        if "robot" in info and "sim" in info:
            d = info["robot"][0] - info["sim"][0]
            lines.append(f"robot − simulated: {np.linalg.norm(d) * 100:.1f} cm (x {d[0] * 100:+.1f}, "
                         f"y {d[1] * 100:+.1f}, z {d[2] * 100:+.1f} cm)")
        self.com_md.content = "  \n".join(lines)

    def _update_standing_com(self) -> None:
        """Reference: the G1 standing normally, default arms; it never moves."""
        self._update_com({s: config.HOME[s] for s in config.SIDES}, which="stand")

    def _clear_com(self, which: str) -> None:
        self.server.scene.remove_by_name(f"/com/{which}")
        self._com_info.pop(which, None)
        self._com_nodes.pop(which, None)
        self._com_summary(force=True)

    def _on_show_com(self) -> None:
        if self.show_com.value:
            self._update_standing_com()
            self._refresh()
        else:
            for which in ("stand", "sim", "robot"):
                self._clear_com(which)

    # ── reset row ──
    def _on_reset(self, which: str, client):
        if which == "View":
            if client is not None:
                self._on_client(client)
            return
        if self._playing:
            self._say("preview is playing")
            return
        if which == "Arm to home":
            with self.lock:
                self._end_point_edit()
                self.q = _copy_q(self.studio.home)
                self._refresh(move_gizmo=True)
                self._say("arms back to home")
            return
        if which == "New sequence":
            n = len(self.studio.tl.blocks())
            if n == 0:
                self._say("the sequence is already empty")
                return
            with client.gui.add_modal("New sequence?") as modal:
                client.gui.add_markdown(f"Clear all **{n} blocks**? Home, target and file name stay (Undo brings "
                                        "them back). "
                                        "Not saved changes are lost.")
                yes = client.gui.add_button("Clear", color="red")
                no = client.gui.add_button("Cancel")

                @yes.on_click
                def _(_ev):
                    modal.close()
                    with self.lock:
                        if self._playing:
                            self._say("preview is playing")
                            return
                        self.studio.clear()
                        self.sel = None
                        self._changed()
                        self._say("new sequence: no blocks")

                @no.on_click
                def _(_ev):
                    modal.close()

    # ── selected block card ──
    CARD_NONE = "_No block selected: click one in the timeline above or its point in 3D._"

    def _sel_block(self) -> Optional[tlm.Block]:
        if self.sel is None:
            return None
        try:
            return self.studio.tl.find(self.sel)
        except StepError:
            return None

    def _need_sel(self) -> tlm.Block:
        b = self._sel_block()
        if b is None:
            raise StepError("select a block first (click it in the timeline or its point in 3D)")
        return b

    @staticmethod
    def _span(b: tlm.Block) -> str:
        return f"{b.start:.1f}–{b.start + b.duration:.1f} s"

    def _on_card_set(self):
        b = self._need_sel()
        self.studio.set_times(b.id, float(self.card_start.value), float(self.card_dur.value))
        b = self.studio.tl.find(b.id)
        self._say(f"'{b.name}' ({b.side}): {self._span(b)}")

    def _on_card_hand(self):
        b = self._need_sel()
        value = 1.0 if self.card_hand.value == "open" else 0.0
        self.studio.set_hand_end(b.id, value)
        self._say(f"'{b.name}' ({b.side}): hand {self.card_hand.value} at the end")

    def _on_card_delete(self):
        b = self._need_sel()
        self.studio.delete(b.id)
        self.sel = None
        self._say(f"deleted '{b.name}' ({b.side}); the arm holds there instead")

    def _on_card_drag(self):
        b = self._sel_block()
        if b is None:
            self._say("select a block first")
            return
        self._on_point_click(b.id)

    def _on_card_take(self):
        """The selected block ends at the G1's measured arm pose (its own arm; it becomes a joint move)."""
        b = self._sel_block()
        if b is None:
            self._say("select a block first")
            return
        bid = b.id

        def done(pose, out):
            if self.live_view.value:
                self._on_live_view()             # reading the pose replaced the live view
            if not pose:
                self._say("could not read the robot pose: " + (out[-1] if out else "no output"))
                return
            with self.lock:
                try:
                    blk = self.studio.tl.find(bid)
                    self.studio.set_block_pose(bid, np.array(pose[blk.side], dtype=float))
                    self.sel = bid
                    self._say(f"'{blk.name}' now ends at the G1's measured {blk.side} arm pose")
                except StepError as e:
                    self._say(f"robot pose read, but: {e}")
                self._changed()
        try:
            self.runner.read_pose(self.iface.value.strip() or "eth0", done)
            self._say("reading the robot's arm pose ...")
        except StepError as e:
            self._say(str(e))

    def _on_undo(self):
        source = self.studio.tl.source
        self._say("undone" if self.studio.undo() else "nothing to undo")
        self._show_origin(source)
        self._say_scene_problem()

    def _on_redo(self):
        source = self.studio.tl.source
        self._say("redone" if self.studio.redo() else "nothing to redo")
        self._show_origin(source)
        self._say_scene_problem()

    def _show_origin(self, old_source: Optional[str]) -> None:
        """Home label and (when the file it came from changed, e.g. a load undone) "Save as" name
        from the current state."""
        tl = self.studio.tl
        self.home_md.content = f"Home: **{tl.home_label}**"
        if tl.source != old_source:
            self.file_name.value = tl.source or "new_sequence"

    def _set_home(self, q, label: str):
        self.studio.set_home(q, label)
        self.home_md.content = f"Home: **{label}**"
        self._say(f"home = {label}")

    # ── scene: the table ──
    TABLE_COLOR, TABLE_LEG_COLOR = (176, 132, 88), (120, 90, 60)

    def _table_from_ui(self) -> scn.Table:
        return scn.Table(enabled=bool(self.table_on.value), height=float(self.table_h.value) / 100,
                         edge_x=float(self.table_edge.value) / 100, shift_y=float(self.table_shift.value) / 100,
                         pelvis_height=float(self.pelvis_h.value) / 100).clamped()

    def _sync_table_ui(self) -> None:
        """Table controls and their summary from the Studio's scene. A scene without a table (a file
        saved without one) unticks Show table and keeps the other values."""
        t = self.studio.scene.table
        self._table_syncing = True
        try:
            if t is None:
                self.table_on.value = False
            else:
                self.table_on.value = bool(t.enabled)
                self.table_h.value = round(t.height * 100, 1)
                self.table_edge.value = round(t.edge_x * 100, 1)
                self.table_shift.value = round(t.shift_y * 100, 1)
                self.pelvis_h.value = round(t.pelvis_height * 100, 1)
        finally:
            self._table_syncing = False
        if t is None or not t.enabled:
            self.table_md.content = "_no table: not drawn, not checked_"
        else:
            box = t.top_box()
            x0, y0 = t.edge_x, t.shift_y - config.TABLE_WIDTH / 2
            self.table_md.content = (
                f"Top **z = {t.top_z:+.3f} m** (pelvis frame; pelvis {t.pelvis_height * 100:.1f} cm above the "
                f"floor), x {x0:.2f} .. {x0 + config.TABLE_DEPTH:.2f} m, y {y0:+.2f} .. "
                f"{y0 + config.TABLE_WIDTH:+.2f} m. Arms and hands stay {config.SCENE_MARGIN * 100:.0f} cm "
                f"from the top ({box.size[1] * 100:.0f} x {box.size[0] * 100:.0f} x {box.size[2] * 100:.0f} cm).")

    def _on_table_ui(self) -> None:
        """Table controls stream values while dragged: apply once they rest (0.3 s)."""
        if self._table_syncing:
            return
        with self.lock:
            if self._table_timer is not None:
                self._table_timer.cancel()
            self._table_timer = threading.Timer(0.3, self._apply_table)
            self._table_timer.daemon = True
            self._table_timer.start()

    def _follow_pelvis_height(self) -> None:
        """config.PELVIS_HEIGHT = the scene table's (Settings field or a loaded file): floor grid, CoM view
        and table all use this one value."""
        t = self.studio.scene.table
        if t is None or abs(t.pelvis_height - config.PELVIS_HEIGHT) < 1e-9:
            return
        config.PELVIS_HEIGHT = float(t.pelvis_height)
        self._draw_floor()
        self._update_standing_com()

    def _apply_table(self) -> None:
        with self.lock:
            problem = self.studio.set_table(self._table_from_ui())
            self._sync_table_ui()
            self._follow_pelvis_height()
            t = self.studio.scene.table
            if problem:
                self._say(f"table changed, but the sequence hits it: {problem}. Saving and robot runs are "
                          "blocked until the table or the moves change")
            elif t.enabled:
                self._say(f"table: top {t.height * 100:.1f} cm above the floor (z = {t.top_z:+.3f} m), near edge "
                          f"{t.edge_x * 100:.0f} cm in front, shifted {t.shift_y * 100:+.0f} cm")
            else:
                self._say("table off: not drawn, not checked")
            self._changed()
            self._refresh()
            self.wbp.scene_changed()                 # the Whole body tab checks the same table

    def _say_scene_problem(self) -> None:
        problem = self.studio.scene_problem
        if problem:
            self._say(f"{self.status_text}; the sequence hits the table: {problem}")

    def _draw_scene(self, hit: Optional[str] = None) -> None:
        """Scene objects as boxes; a part a collision names (e.g. the table top) is drawn red."""
        boxes = self.studio.scene.visuals()
        red = tuple(b.name for b in boxes if hit and b.label in hit)
        if self._scene_drawn == (boxes, red):
            return
        self._scene_drawn = (boxes, red)
        for name in set(self._scene_nodes) - {b.name for b in boxes}:
            self._scene_nodes.pop(name).remove()
        for b in boxes:
            col = self.RED if b.name in red else (self.TABLE_COLOR if b.name.endswith("/top") else self.TABLE_LEG_COLOR)
            self._scene_nodes[b.name] = self.server.scene.add_box(
                f"/scene/{b.name}", color=col, dimensions=b.size, position=b.center,
                opacity=0.85 if b.name.endswith("/top") else None)

    # ── helpers ──
    def _say(self, msg: str):
        self.status_text = msg
        self.status.content = i18n.Text(f"**Status:** {msg}", f"**状態：** {i18n.ja_of(msg)}")
        banner = getattr(self, "banner", None)
        if banner is not None:
            ja = getattr(self.lang, "lang", "en") == "ja"
            banner.show(msg, i18n.ja_of(msg) if ja else msg, ja=ja)

    def _on_language(self, lang: str) -> None:
        """EN | JP: the panel switches at once (labels, hints, options, texts); generated texts are redrawn."""
        self.lang.set(lang)
        if getattr(self, "info_md", None) is not None:
            self.info_md.content = self._info_text()

    def _guard(self, fn, ok_msg: Optional[str] = "ok"):
        if self._playing:
            self._say("preview is playing")
            return
        with self.lock:
            try:
                fn()
                if ok_msg:
                    self._say(ok_msg)
            except (StepError, sq.SequenceError) as e:
                self._say(str(e))
            self._changed()

    def _legs_into(self, q_full: np.ndarray, legs: Optional[Dict[str, List[float]]] = None) -> None:
        legs = legs or config.STANDING_LEGS
        for s in config.SIDES:
            for suffix, v in zip(config.LEG_JOINT_SUFFIXES, legs[s]):
                name = f"{s}_{suffix}_joint"
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v

    def _fingers_into(self, q_full: np.ndarray, hands: Optional[Dict[str, float]]) -> None:
        """Driven finger joints of the hand model at the hand values (None = open); the 3D model (yourdfpy)
        moves the <mimic> joints itself. No-op for the hand-less model."""
        for s in config.SIDES:
            for name, v in self.fingers.driven(s, (hands or {}).get(s, 1.0)).items():
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v

    def _on_hand_slider(self, s: str, ev=None) -> None:
        with self.lock:
            if ev is not None and ev.client is not None:
                self._arm_view()                 # a user's change, not _changed() setting the slider
            self.hands[s] = float(self.hand_sliders[s].value)
            if not self._playing:
                self._refresh()                  # fingers, collision and CoM follow the hand value

    def _show_hand_hit(self, s: str, bad: bool) -> None:
        """Hand model: a red overlay of the hand's collision hulls while that hand collides (last check)."""
        node = self._hand_hit_nodes.pop(s, None)
        if node is not None:
            node.remove()
        if bad:
            mesh = self.studio.cc.hand_mesh(s)
            if mesh is not None:
                self._hand_hit_nodes[s] = self.server.scene.add_mesh_simple(
                    f"/hands/{s}_hit", mesh[0], mesh[1], color=self.RED, opacity=0.6)

    def _refresh(self, move_gizmo: bool = False):
        """Model, fingers, capsules, markers, sliders and collision tint from self.q and self.hands."""
        if self._robot_view:
            if self.runner.mode != "play":
                self._update_com(self.q, hands=self.hands)   # live view: the simulated CoM is the editor pose
            return                               # the model shows the real robot right now
        if self.wbp.view:
            return                               # the model shows the Whole body tab's pose
        q_full = np.zeros(len(self.urdf_names))
        self._legs_into(q_full)
        for s in config.SIDES:
            for name, v in zip(gc.arm_joint_names(s), self.q[s]):
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v
        self._fingers_into(q_full, self.hands)
        self.urdf.update_cfg(q_full)
        # steps were checked when built
        hit = None if self._playing else self.studio.cc.check(self.q, hands=self.hands)
        for s in config.SIDES:
            bad = bool(hit) and (f"{s}_inspire_hand" in hit or hit.startswith(f"{s} hand "))
            if not self.capsules:
                self._show_hand_hit(s, bad)
                continue
            arm = self.studio.arms[s]
            arm.fk(self.q[s])
            wrist = arm.data.oMf[arm.model.getFrameId(f"{s}_wrist_yaw_link")]
            for c in ("ok", "hit"):
                h = self.capsules[s][c]
                h.position, h.wxyz = wrist.translation, gc.wxyz_of(wrist)
                h.visible = (c == "hit") == bad
        self._draw_scene(hit)
        tcp = self.studio.arms[self.side].fk(self.q[self.side])
        self.tcp_marker.position = tcp.translation
        self._update_com(self.q, hands=self.hands)
        self._clear_robot_com_if_idle()
        if move_gizmo:
            self.gizmo.position, self.gizmo.wxyz = tcp.translation, gc.wxyz_of(tcp)
        self._syncing = True
        try:
            for i, sl in enumerate(self.sliders):
                sl.value = float(self.q[self.side][i])
        finally:
            self._syncing = False
        if hit:
            self._say(f"collision: {hit}")

    PATH_COLOR = {"right": (255, 140, 0), "left": (0, 170, 200)}
    LANE_COLOR = {"right": (217, 83, 79), "left": (59, 125, 216)}      # as in the timeline page

    # ── timeline: one refresh after every Studio change ──
    def _changed(self, keep_edit: bool = False) -> None:
        """After any Studio change (applied or refused) or a new selection: the timeline page, lane
        sliders, block card, 3D block points and the dry-run state show the Studio as it is now. When
        the timeline itself changed, the editor pose = the end of the selected block (else the end)."""
        if self._sel_block() is None:
            self.sel = None
        if not keep_edit:
            self._end_point_edit()
        self._publish()
        self._refresh_lanes()
        self._refresh_card()
        self._draw_blocks()
        self._invalidate_dry()
        if self.studio.tl is not self._seen_tl:
            self._seen_tl = self.studio.tl
            if not self._playing:
                self._arm_view()                 # the arm pose follows the edit: show it
                b = self._sel_block()
                t = b.start + b.duration if b is not None else self.studio.total_time()
                self.q, self.hands = self.studio.pose_at(t)
                for s, sl in self.hand_sliders.items():
                    sl.value = round(abs(float(self.hands[s])), 2)      # < 0 while a thumb-first block moves
                self._refresh(move_gizmo=True)

    def _tl_state(self) -> dict:
        tl = self.studio.tl
        return {"total": round(tl.total_time(), 6), "selected": self.sel, "grid": config.TIMELINE_GRID,
                "min": config.TIMELINE_MIN_DURATION,
                "lanes": {s: [{"id": b.id, "name": b.name, "kind": b.kind, "start": float(b.start),
                               "duration": float(b.duration)}
                              for b in sorted(tl.lanes[s], key=lambda b: b.i0)] for s in config.SIDES}}

    def _publish(self) -> None:
        self.timeline_server.publish(self._tl_state())

    def _on_timeline_edit(self, body: dict) -> None:
        """A request from the timeline page (worker thread). Applied and checked like any edit; the state
        is published afterwards either way, so a refused drag snaps back on the page."""
        with self.lock:
            try:
                if self._playing:
                    raise StepError("preview is playing")
                op = body.get("op")
                b = self.studio.tl.find(str(body.get("id")))
                if op == "select":
                    note = self._arm_view()
                    self.sel = b.id
                    self._say(f"{note}selected '{b.name}' ({b.side}, {self._span(b)})")
                elif op == "set_times":
                    self.studio.set_times(b.id, float(body["start"]), float(body["duration"]))
                    note = self._arm_view()
                    self.sel = b.id
                    b = self.studio.tl.find(b.id)
                    self._say(f"{note}'{b.name}' ({b.side}): {self._span(b)}")
                else:
                    raise StepError(f"unknown timeline edit {op!r}")
            except StepError as e:
                self._say(str(e))
            except (KeyError, TypeError, ValueError, ArithmeticError) as e:   # e.g. start: Infinity
                self._say(f"bad timeline edit: {e!r}")
            except Exception as e:               # never leave the page without a fresh state
                self._say(f"timeline edit failed: {e!r}")
            finally:
                self._changed()

    def _lane_values(self, side: str) -> tuple:
        return tuple(v for b in sorted(self.studio.tl.lanes[side], key=lambda b: b.i0)
                     for v in (round(b.start, 3), round(b.start + b.duration, 3)))

    def _refresh_lanes(self) -> None:
        """Per lane a multi-handle slider (each block's start and end); rebuilt when the block count or
        the total time changes, else its handles are just set (that also resets a refused slide)."""
        total = self.studio.total_time()
        shape = (tuple(len(self.studio.tl.lanes[s]) for s in config.SIDES), round(total, 6))
        if shape != self._lane_shape:
            self._lane_shape = shape
            for h in self._lane_sliders.values():
                h.remove()
            self._lane_sliders = {}
            with self.lanes_box:
                for s in ("right", "left"):      # same order as the timeline page
                    vals = self._lane_values(s)
                    if not vals:
                        continue
                    sl = self.server.gui.add_multi_slider(f"{s.capitalize()} lane", 0.0, round(total + 2.0, 3),
                                                          config.TIMELINE_GRID, vals,
                                                          min_range=LANE_SLIDER_MIN_RANGE)
                    sl.on_update(lambda ev, s=s: self._on_lane_slider(ev, s))
                    self._lane_sliders[s] = sl
        else:
            for s, sl in self._lane_sliders.items():
                vals = self._lane_values(s)
                if tuple(sl.value) != vals:
                    sl.value = vals              # callbacks see client None: ignored
        n = {s: len(self.studio.tl.lanes[s]) for s in config.SIDES}
        self.lanes_md.content = (f"Total **{total:.1f} s** · right {n['right']}, left {n['left']} blocks · "
                                 "slide a handle = move that block edge") if any(n.values()) else "_no blocks_"

    def _on_lane_slider(self, ev, side: str) -> None:
        """The slider streams values while a handle moves: apply once it rests (0.4 s)."""
        if ev.client is None:                    # our own update
            return
        with self.lock:
            self._slider_pending[side] = tuple(float(v) for v in ev.target.value)
            if self._slider_timer is not None:
                self._slider_timer.cancel()
            self._slider_timer = threading.Timer(0.4, self._apply_lane_sliders)
            self._slider_timer.daemon = True
            self._slider_timer.start()

    def _apply_lane_sliders(self) -> None:
        with self.lock:
            pending, self._slider_pending = self._slider_pending, {}
            for side, vals in pending.items():
                if self._playing:
                    self._say("preview is playing")
                    break
                lane = sorted(self.studio.tl.lanes[side], key=lambda b: b.i0)
                try:
                    for bid, start, dur in lane_slider_edits(self._lane_values(side), vals, lane):
                        self.studio.set_times(bid, start, dur)
                        self.sel = bid
                        b = self.studio.tl.find(bid)
                        self._say(f"'{b.name}' ({b.side}): {self._span(b)}")
                except StepError as e:
                    self._say(str(e))
            self._changed()

    def _refresh_card(self) -> None:
        b = self._sel_block()
        for h in (self.card_start, self.card_dur, self.card_set, self.card_hand, self.card_drag,
                  self.card_take, self.card_del):
            h.disabled = b is None
        if b is None:
            self.card_md.content = self.CARD_NONE
            return
        kind = "joint move" if b.kind == "joint" else "straight hand line"
        self.card_md.content = f"**{b.name}** · {b.side} lane · {kind} · {self._span(b)}"
        self.card_start.value = round(float(b.start), 3)
        self.card_dur.value = round(float(b.duration), 3)
        self.card_hand.value = "open" if b.hand_end >= 0.5 else "closed"   # client None: ignored

    def _redraw_blocks(self) -> None:
        with self.lock:
            self._draw_blocks()

    def _draw_blocks(self) -> None:
        """3D: each block's end point (red = right lane, blue = left; click = select and drag it) and the
        hand paths."""
        for h in self._seq_nodes:
            h.remove()
        self._seq_nodes = []
        sc = self.server.scene
        for b in self.studio.tl.blocks():
            p = np.array(self.studio.point_pose(b.id).translation)
            sel = b.id == self.sel
            marker = sc.add_icosphere(f"/seq/{b.side}/p_{b.id}", radius=0.02 if sel else 0.014,
                                      color=self.LANE_COLOR[b.side], position=p)
            marker.on_click(lambda _ev, bid=b.id: self._on_point_click(bid))
            self._seq_nodes.append(marker)
            if getattr(self, "show_labels", None) is not None and not self.show_labels.value:
                continue
            self._seq_nodes.append(sc.add_label(
                f"/seq/{b.side}/l_{b.id}", f"{'▶ ' if sel else ''}{b.name} {b.side[0].upper()} "
                f"{b.start + b.duration:.1f}s ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})",
                position=p + np.array([0, 0, 0.02]), font_screen_scale=0.7))
        for s in config.SIDES:
            if self.studio.tl.lanes[s]:
                path = self.studio.hand_path(s)
                if len(path) >= 2:
                    self._seq_nodes.append(sc.add_spline_catmull_rom(
                        f"/seq/{s}/path", path, thickness=0.004, color=self.PATH_COLOR[s]))

    # ── callbacks ──
    def _on_arm(self, ev=None):
        with self.lock:
            if ev is None or ev.client is not None:
                self._arm_view()
            self.side = self.arm_dd.value
            arm = self.studio.arms[self.side]
            self._syncing = True
            try:
                for i, sl in enumerate(self.sliders):
                    sl.min, sl.max = float(arm.lower[i]), float(arm.upper[i])
            finally:
                self._syncing = False
            self._refresh(move_gizmo=True)

    def _on_gizmo(self):
        if self._syncing or self._playing:
            return
        with self.lock:
            target = gc.se3_from(self.gizmo.position, self.gizmo.wxyz)
            q, ok = self.studio.arms[self.side].solve(target, self.q[self.side], max_iter=config.IK_LIVE_ITER)
            self.q[self.side] = q
            self._refresh()
            if not self.studio.cc.check(self.q, hands=self.hands):
                self._say("ok" if ok else "target not reached (out of reach?)")

    def _on_slider(self, i: int, ev=None):
        if self._syncing or self._playing:
            return
        with self.lock:
            if ev is None or ev.client is not None:
                self._arm_view()
            self.q[self.side][i] = float(self.sliders[i].value)
            self._refresh(move_gizmo=True)
            if not self.studio.cc.check(self.q, hands=self.hands):
                self._say("ok")

    def _on_move_xyz(self):
        with self.lock:
            self._arm_view()
            rot = gc.se3_from(self.gizmo.position, self.gizmo.wxyz).rotation
            target = pin.SE3(rot, np.asarray(self.xyz.value, dtype=float))
            q, ok = self.studio.solve_anywhere(self.side, target, self.q[self.side])
            if not ok:
                self._say("that position is out of reach with this hand orientation")
                return
            self.q[self.side] = q
            self._refresh(move_gizmo=True)
            hit = self.studio.cc.check(self.q, hands=self.hands)
            self._say(f"moved, but collision: {hit}" if hit else "moved")

    def _on_add(self):
        arm = self.step_arms.value
        sides = arms_of(arm)
        kind = "joint" if self.step_kind.value.startswith("joint") else "line"
        name = self.step_name.value.strip()
        if name in ("", self.STEP_NAME_DEFAULT):     # left at its default: move1, move2, ...
            name = self.studio.next_move_name(self.STEP_NAME_DEFAULT)
        q_end = {s: np.array(self.q[s], dtype=float) for s in sides}
        targets = {s: pin.SE3(self.studio.arms[s].fk(self.q[s])) for s in sides}
        ids = self.studio.add_move(arm, kind, name, float(self.step_dur.value), dict(self.hands),
                                   q_end=q_end, targets=targets)
        self.sel = ids[0]
        b = self.studio.tl.find(ids[0])
        self._say(f"added '{name}' ({arm}, {kind}) at {self._span(b)}")

    def _set_ball_label(self, p) -> None:
        """Target name and centre xyz next to it. Labels cannot change their text: adding one under the same
        name replaces the old node (no explicit remove; drag updates arrive on several threads)."""
        tg = self.studio.target
        name = tg.label.lower() if tg is not None else "target"
        below = (tg.size[2] / 2 if tg is not None else 0.0) + 0.02
        with self._label_lock:
            self.ball_label = self.server.scene.add_label(
                "/pick_ball/label", f"{name}  x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:+.3f} m",
                position=(0.0, 0.0, -below), anchor="top-left", font_screen_scale=0.9)

    TARGET_COLOR = (40, 200, 90)

    def _draw_target(self) -> None:
        """The target's shape under its gizmo (centre = gizmo), its label and the summary line."""
        tg = self.studio.target
        if tg is None:
            return
        key = (tg.kind, tg.size, tg.yaw_deg)
        if self._target_drawn != key:
            self._target_drawn = key
            sc, d, w, h = self.server.scene, tg.size[0], tg.size[1], tg.size[2]
            wxyz = gc.wxyz_of(pin.SE3(np.array(tg.rotation), np.zeros(3)))
            if self.obj_marker is not None:
                self.obj_marker.remove()
            if tg.kind == "ball":
                self.obj_marker = sc.add_icosphere("/pick_ball/object", radius=w / 2, color=self.TARGET_COLOR)
            elif target_models.fitted(tg.kind, tuple(tg.size)) is not None:     # textured model (display only)
                self.obj_marker = sc.add_mesh_trimesh("/pick_ball/object", target_models.fitted(tg.kind, tuple(tg.size)),
                                                      wxyz=wxyz)
            elif tg.kind == "bottle":
                import trimesh
                cyl = trimesh.creation.cylinder(radius=w / 2, height=h, sections=24)
                self.obj_marker = sc.add_mesh_simple("/pick_ball/object", cyl.vertices, cyl.faces,
                                                     color=self.TARGET_COLOR, opacity=0.8, wxyz=wxyz)
            else:
                self.obj_marker = sc.add_box("/pick_ball/object", color=self.TARGET_COLOR, dimensions=(d, w, h),
                                             opacity=0.8, wxyz=wxyz)
        self.ball.position = tg.position
        self._set_ball_label(tg.position)
        self.target_md_text()

    def target_md_text(self) -> None:
        """Target summary: size and where its bottom is relative to the table top."""
        tg, t = self.studio.target, self.studio.scene.table
        if tg is None or getattr(self, "target_md", None) is None:
            return
        d, w, h = (v * 100 for v in tg.size)
        size = {"ball": f"{w:.1f} cm ball", "bottle": f"{w:.1f} x {h:.1f} cm (diameter x height)",
                "chips": f"{w:.1f} x {h:.1f} x {d:.1f} cm (width x height x thickness)"}[tg.kind]
        where = ""
        if t is not None and t.enabled:
            gap = tg.bottom_z - t.top_z
            where = ("; standing on the table" if abs(gap) < 0.0005 else
                     f"; bottom {gap * 100:.1f} cm above the table top" if gap > 0 else
                     f"; bottom {-gap * 100:.1f} cm BELOW the table top")
        self.target_md.content = f"{tg.label}: {size}, centre z = {tg.position[2]:+.3f} m{where}"

    def _sync_target_ui(self) -> None:
        """Target controls and drawing from the Studio's target."""
        tg = self.studio.target
        if tg is None:
            return
        self._syncing = True
        try:
            self.target_type.value = tg.label
            self.pick_xyz.value = tuple(round(float(v), 3) for v in tg.position)
            self.target_yaw.value = round(tg.yaw_deg, 1)
            self.target_w.value = round(tg.size[1] * 100, 1)
            self.target_h.value = round(tg.size[2] * 100, 1)
            self.target_d.value = round(tg.size[0] * 100, 1)
            self.target_h.disabled = tg.kind == "ball"
            self.target_d.disabled = tg.kind != "chips"
            self._draw_target()
        finally:
            self._syncing = False

    def _on_target_ui(self, what: str) -> None:
        """Target type, yaw or size changed in the panel (a new type: its default size, same bottom)."""
        if self._syncing:
            return
        with self.lock:
            tg = self.studio.target
            if what == "type":
                kind = {v: k for k, v in config.TARGET_LABELS.items()}[self.target_type.value]
                new = tg.with_kind(kind)
                self.sag_cm.value = config.PICK_SAG_COMPENSATION_CM.get(kind, 0.0)
            else:
                size = (float(self.target_d.value) / 100, float(self.target_w.value) / 100,
                        float(self.target_h.value) / 100)
                new = scn.Target(tg.kind, size, tg.position, float(self.target_yaw.value))
                x, y, _ = tg.position
                new = scn.Target(tg.kind, new.size, (x, y, tg.bottom_z + new.size[2] / 2), new.yaw_deg)
            self.studio.set_target(new)
            self._sync_target_ui()

    def _on_place(self):
        tg = self.studio.place_target_on_table()
        self._sync_target_ui()
        self._say(f"{tg.label.lower()} stands on the table: centre ({tg.position[0]:.2f}, {tg.position[1]:.2f}, "
                  f"{tg.position[2]:.3f})")

    # ── drag a block's end point ──
    def _on_point_click(self, block_id: str):
        if self._playing or self._robot_view:
            return
        with self.lock:
            self._end_point_edit()
            try:
                b = self.studio.tl.find(block_id)
            except StepError:
                return                           # the block is gone (stale click)
            self._arm_view()
            pose = self.studio.point_pose(block_id)
            self._edit = block_id
            self._edit_gizmo = self.server.scene.add_transform_controls(
                "/edit_point", scale=0.1, position=pose.translation, wxyz=gc.wxyz_of(pose))
            self._edit_gizmo.on_drag_end(lambda _: self._on_point_dragged())
            self.sel = block_id
            self._changed(keep_edit=True)
            self._say(f"editing '{b.name}' ({b.side}, {self._span(b)}): drag the point, release to re-plan")

    def _on_point_dragged(self):
        with self.lock:
            if self._edit is None:               # edit ended (timeline changed) meanwhile
                return
            bid = self._edit
            target = gc.se3_from(self._edit_gizmo.position, self._edit_gizmo.wxyz)
            try:
                self.studio.move_point(bid, target)
                p = target.translation
                name = self.studio.tl.find(bid).name
                self._say(f"'{name}' moved to ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}); later blocks re-planned")
            except StepError as e:
                try:
                    old = self.studio.point_pose(bid)
                    self._edit_gizmo.position, self._edit_gizmo.wxyz = old.translation, gc.wxyz_of(old)
                except StepError:
                    pass
                self._say(f"not moved: {e}")
            self._changed(keep_edit=True)

    def _end_point_edit(self):
        if self._edit_gizmo is not None:
            self._edit_gizmo.remove()
        self._edit_gizmo, self._edit = None, None

    def _move_target(self, xyz) -> None:
        """New target centre (gizmo drag or typed xyz); size, type and yaw stay."""
        tg = self.studio.target
        if tg is not None:
            self.studio.set_target(dataclasses.replace(tg, position=tuple(float(v) for v in xyz)))
        self._set_ball_label(xyz)
        self.target_md_text()

    def _on_ball(self):
        if self._syncing:
            self._set_ball_label(self.ball.position)
            return
        self._syncing = True
        try:
            self._move_target(self.ball.position)
            self.pick_xyz.value = tuple(round(float(v), 3) for v in self.ball.position)
        finally:
            self._syncing = False

    def _on_pick_xyz(self):
        if self._syncing:
            return
        self._syncing = True
        try:
            self.ball.position = np.asarray(self.pick_xyz.value, dtype=float)
            self._move_target(self.ball.position)
        finally:
            self._syncing = False

    AFTER_GRASP = ("put it back", "hold")

    def _on_plan(self):
        tg = self.studio.target
        sag = float(self.sag_cm.value) / 100
        obj = self.studio.grasp_point() + [0.0, 0.0, sag]
        put_back = self.after_grasp.value == "put it back"
        self._say("planning ...")
        self._plan_cancel.clear()
        self.plan_btn.disabled, self.plan_cancel_btn.disabled = True, False
        try:
            side, approach, ids = self.studio.plan_pick(
                obj, float(self.pick_dist.value), self._lift(), replace=bool(self.replace_seq.value),
                arm=self.pick_arm.value, approaches=config.PICK_APPROACH_ORDER.get(tg.kind),
                progress=lambda i, n, what: self._say(f"planning: trying {what} ({i} of {n}) — "
                                                      "Cancel planning stops it"),
                cancel=self._plan_cancel, grasp_radius=self.studio.grasp_radius(), put_back=put_back,
                first_roll=config.PICK_FIRST_ROLL.get(tg.kind), thumb_first=tg.kind in config.PICK_THUMB_FIRST)
        finally:
            self.plan_btn.disabled, self.plan_cancel_btn.disabled = False, True
        self.sel = ids[0]
        self.side = side
        self.arm_dd.value = side
        over = ", first raised above the table" if self.studio.tl.find(ids[0]).name == "above table" else ""
        grasp = next((i for i in ids if self.studio.tl.find(i).name == "grasp"), None)
        at = ""
        if grasp is not None and self.studio.grasp_radius() > 0:
            p = self.studio.point_pose(grasp).translation
            at = f", palm on its surface ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
        extra = (f", aimed {sag * 100:.1f} cm higher (sag)" if sag > 0 else "") + (", then put back" if put_back else "")
        self._say(f"planned: {side} arm from the {approach}{over}, {tg.label.lower()} centre ({obj[0]:.2f}, "
                  f"{obj[1]:.2f}, {obj[2] - sag:.2f}){at}{extra}; Play preview to check")

    def _on_pick(self):
        rot = gc.se3_from(self.gizmo.position, self.gizmo.wxyz).rotation
        obj = np.asarray(self.pick_xyz.value, dtype=float)
        self.ball.position = obj
        self._move_target(obj)
        ids = self.studio.add_pick(self.side, obj, rot, self.pick_dir.value,
                                   float(self.pick_dist.value), self._lift())
        self.sel = ids[0]
        self._say(f"pick added: {len(ids)} blocks in the {self.side} lane" +
                  ("" if self._lift() > 0 else " (no lift)"))

    def _file_options(self) -> List[str]:
        return self.studio.saved_names() or ["(no saved sequences)"]

    def _refresh_files(self, select: Optional[str] = None) -> None:
        opts = self._file_options()
        self.file_pick.options = opts
        self.file_pick.value = select if select in opts else opts[0]

    def _on_save(self, client):
        name = self.file_name.value.strip()
        if not SAFE_NAME.match(name):
            self._say("file name: letters, digits, - and _ only")
            return

        def do_save():
            self._guard(lambda: self._say(f"saved {self.studio.save(name)}"), None)
            self._refresh_files(select=name)

        if not self.studio.exists(name):
            do_save()
            return
        with client.gui.add_modal(f"Overwrite '{name}'?") as modal:
            client.gui.add_markdown(f"**{name}.json** already exists. Overwrite it with the current sequence "
                                    f"({len(self.studio.tl.blocks())} blocks, {self.studio.total_time():.1f} s)?")
            yes = client.gui.add_button("Overwrite", color="red")
            no = client.gui.add_button("Cancel")

            @yes.on_click
            def _(_ev):
                modal.close()
                do_save()

            @no.on_click
            def _(_ev):
                modal.close()
                self._say("not saved")

    def _gx_target(self) -> str:
        role = self.gx_role.value
        name = gx.file_name(self.gx_obj.value, self.gx_side.value, role)
        kind = "pose: only the last frame counts" if role in gx.POSE_ROLES else "sequence"
        note = "; no object" if role == "home" else ""
        try:
            where = f"`{gx.grasp_dir()}`"
        except gx.GraspExportError as e:
            where = f"(nowhere yet: {e})"
        return f"File: **{name}.json** ({kind}{note}) in {where}"

    def _gx_update(self):
        """A home has no object: the Object dropdown is greyed out for it."""
        self.gx_obj.disabled = self.gx_role.value == "home"
        self.gx_md.content = self._gx_target()

    def _on_export_grasp(self):
        """File → Export for grasp: the current sequence, all problems in the status line if refused."""
        obj, side, role = self.gx_obj.value, self.gx_side.value, self.gx_role.value
        name = gx.file_name(obj, side, role)
        try:
            r = self.studio.export_grasp_result(obj, side, role, overwrite=bool(self.gx_over.value))
        except gx.GraspExportError as e:
            where = f" (end of the {side} hand: {gx.describe_tcp(e.end_tcp)})" if e.end_tcp is not None else ""
            skipped = f"; not checked: {', '.join(e.not_checked)}" if e.not_checked else ""
            self._say(f"{name} not exported{where}: " + "; ".join(e.problems) + skipped)
            return
        except OSError as e:
            self._say(f"{name} not exported: {e.strerror or e}")
            return
        self.gx_over.value = False                   # each overwrite is ticked on purpose
        paths = f"; stage paths clear: {', '.join(r.checked)}" if r.checked else ""
        skipped = f"; not checked: {', '.join(r.not_checked)}" if r.not_checked else ""
        self._say(f"exported {r.path} (end of the {side} hand: {gx.describe_tcp(r.tcp)}){paths}{skipped}")

    def _on_load(self):
        name = self.file_pick.value
        if not name or name.startswith("("):
            raise StepError("no saved sequence to load")
        warning = self.studio.load(name)
        blocks = self.studio.tl.blocks()
        self.sel = blocks[0].id if blocks else None
        self.file_name.value = name                  # Save then writes back to the same file (asks first)
        self.home_md.content = f"Home: **{self.studio.tl.home_label}**"
        self._sync_table_ui()
        self._follow_pelvis_height()
        self._sync_target_ui()
        self._draw_scene()
        self.wbp.scene_changed()
        msg = f"loaded {name} ({len(blocks)} blocks, {self.studio.total_time():.1f} s)"
        if self.studio.scene.table is None:
            msg += "; no table in this file: table off"
        self._say(f"{msg}. Warning: {warning}" if warning else msg)

    def _on_delete_saved(self, client):
        """File → Delete selected: asks, then removes sequences/NAME.json (what is open stays open)."""
        name = self.file_pick.value
        if not name or name.startswith("("):
            self._say("no saved sequence to delete")
            return
        with client.gui.add_modal(f"Delete '{name}'?") as modal:
            client.gui.add_markdown(f"Delete '{name}'? This removes **sequences/{name}.json**.")
            yes = client.gui.add_button("Delete", color="red")
            no = client.gui.add_button("Cancel")

            @yes.on_click
            def _(_ev):
                modal.close()
                with self.lock:
                    try:
                        self.studio.delete_saved(name)
                        self._say(f"deleted {name}")
                    except StepError as e:
                        self._say(str(e))
                    except OSError as e:
                        self._say(f"could not delete {name}: {e.strerror or e}")
                    self._refresh_files()

            @no.on_click
            def _(_ev):
                modal.close()
                self._say("not deleted")

    def _on_play(self):
        if self._playing:
            return
        if not self.studio.tl.blocks():
            self._say("no blocks to preview")
            return
        with self.lock:
            note = self._arm_view()
        threading.Thread(target=self._play, args=(note,), daemon=True).start()

    def _arm_view(self) -> str:
        """The 3D model back to the arm editor (whole-body view off) before an arm-editor action that moves
        the arm pose (preview, a timeline block, Build-tab edits): with the whole-body view on, the model
        would not move. Returns a note for the status line ("" if it was off already). The live robot view
        keeps priority: the model goes on showing the robot until it ends."""
        if not self.wbp.view:
            return ""
        self.wbp._set_view(False)
        note = "whole-body view off (the 3D model shows the arm editor again)"
        self._say(note)
        return note + "; "

    # ── the target carried by a hand (display only) ──
    def _carry_start(self) -> None:
        tg = self.studio.target
        if tg is not None:
            self.carry.reset(pin.SE3(np.array(tg.rotation), np.array(tg.position, dtype=float)))

    def _carry_step(self, arms, hands) -> None:
        """Move the drawn object with the hand that holds it (Carry), relative to its gizmo."""
        tg = self.studio.target
        if tg is None or self.obj_marker is None or self.carry.pose is None:
            return
        palms = {s: self.studio.arms[s].fk(np.asarray(arms[s], dtype=float)) for s in config.SIDES}
        pose = self.carry.update(palms, hands)
        if pose is not None and self.carry.moved:
            self.obj_marker.position = tuple(pose.translation - np.array(tg.position, dtype=float))
            self.obj_marker.wxyz = gc.wxyz_of(pin.SE3(pose.rotation, np.zeros(3)))

    def _carry_end(self) -> None:
        """The drawn object back on its target pose."""
        moved = self.carry.moved
        self.carry.pose = None
        tg = self.studio.target
        if moved and tg is not None and self.obj_marker is not None:
            self.obj_marker.position = (0.0, 0.0, 0.0)
            self.obj_marker.wxyz = gc.wxyz_of(pin.SE3(np.array(tg.rotation), np.zeros(3)))

    def _animate(self, frames, duration: float, on_time=None, hands=None):
        """Show frames ({side: (n, 7)}) evenly over `duration` seconds in real time (frame k at k*dt);
        on_time(t) is called about 20 times a second (and on the last frame). hands: {side: (n,)} hand
        values per frame (the fingers follow), None = keep self.hands."""
        n = len(frames["left"])
        dt = duration / max(n - 1, 1)
        t0 = time.perf_counter()
        last = -1.0
        for k in range(n):
            delay = t0 + k * dt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            self.q = {s: frames[s][k] for s in config.SIDES}
            if hands is not None:
                self.hands = {s: float(hands[s][k]) for s in config.SIDES}
            self._refresh(move_gizmo=True)
            if self._playing:
                self._carry_step(self.q, self.hands)
            now = time.perf_counter()
            if on_time is not None and (now - last >= 0.05 or k == n - 1):
                last = now
                on_time(k * dt)

    def _play(self, note: str = ""):
        """Preview what the robot will do: start at home, play the timeline in real time (the playhead
        moves on the timeline page), hold the end, and (Return to start ticked) glide back to home like
        the player; then back to the edit pose."""
        self._playing = True
        saved, saved_hands = _copy_q(self.q), dict(self.hands)
        tl = self.studio.tl
        home = _copy_q(tl.home)
        self._carry_start()
        try:
            self._say(note + "preview: home")
            self.hands = {s: 1.0 for s in config.SIDES}          # a timeline starts with open hands
            self._animate({s: np.tile(home[s], (2, 1)) for s in config.SIDES}, 1.0)
            arms, hands = tlm.sample(tl)
            self._say(f"preview: timeline ({tl.total_time():.1f} s)")
            self._animate(arms, tl.total_time(), on_time=self.timeline_server.playhead, hands=hands)
            end = _copy_q(self.q)
            self._say("preview: hold")
            self._animate({s: np.tile(end[s], (2, 1)) for s in config.SIDES}, 1.0)
            warn = None
            if self.ret.value and not self.hold_end.value:
                self._say("preview: back to home")
                n = gc.n_samples(config.MOVE_TO_START_S)
                back = {s: gc.joint_traj(end[s], home[s], n) for s in config.SIDES}
                hit, frac = self.studio.cc.check_traj(back, hands=self.hands)
                if hit:
                    warn = f"return to start collides at {frac:.0%}: {hit} (add a move back toward home)"
                self._animate(back, config.MOVE_TO_START_S)
            self._say(warn or "preview done")
        finally:
            self.timeline_server.playhead(None)
            self.q, self.hands = saved, saved_hands
            self._carry_end()
            self._refresh(move_gizmo=True)
            self._playing = False

    # ── robot ──
    def _show_robot(self, state: dict):
        """Draw the measured pose (arms + waist) from the player's STATE lines. The hands are not measured:
        the fingers show the hand values the player sends ("hand", only while a run drives the hands),
        else open."""
        if not self._robot_view:
            return
        hands = state.get("hand")
        q_full = np.zeros(len(self.urdf_names))
        for s in config.SIDES:
            for name, v in zip(gc.arm_joint_names(s), state[s]):
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v
        self._legs_into(q_full, state.get("legs"))
        for name, v in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), state.get("waist", [])):
            if name in self.urdf_names:
                q_full[self.urdf_names.index(name)] = v
        self._fingers_into(q_full, hands)
        self.urdf.update_cfg(q_full)
        self._show_motors(state)
        for s in list(self._hand_hit_nodes):
            self._show_hand_hit(s, False)        # the overlay belongs to the edit pose
        arms = {s: state[s] for s in config.SIDES}
        legs, waist, rpy = state.get("legs"), state.get("waist"), state.get("rpy")
        r = self.balance.evaluate_tilted(arms, legs, waist, rpy, hands=hands)
        # pelvis tilted by the IMU (yaw ignored: the model stays facing +x), lowest sole point on the floor
        rot, t = r["rot"], np.array([0.0, 0.0, -config.PELVIS_HEIGHT - r["soles_z"]])
        self.robot_frame.wxyz, self.robot_frame.position = gc.wxyz_of(pin.SE3(rot, t)), t
        if "cmd" in state:                       # playing: the simulated CoM is the planned pose right now
            self._update_com(state["cmd"], hands=hands)
        self._update_com(arms, legs, waist, rpy, which="robot", result=r, pose=(rot, t))
        self._carry_step(arms, hands)            # the object in the hand that holds it (hands None: unknown)
        parts = self.balance.parts(arms, legs, waist, self.PART_FRAMES, hands=hands)
        for s in config.SIDES:                   # whole-body FK: the hands follow the waist too
            if not self.capsules:
                break
            wrist = parts[f"{s}_wrist_yaw_link"]
            for c in ("ok", "hit"):
                h = self.capsules[s][c]
                h.position, h.wxyz = rot @ wrist.translation + t, gc.wxyz_of(pin.SE3(rot @ wrist.rotation, t))
                h.visible = c == "ok"
        self._joints_table(state, parts, t)

    # the hand's link: the Inspire hand base (hand model) or the rubber-hand stub (hand-less model); both
    # sit 4.15 cm in front of the wrist yaw link
    HAND_FRAMES = ({"left": "L_hand_base_link", "right": "R_hand_base_link"} if config.HANDS_MODEL
                   else {"left": "left_rubber_hand", "right": "right_rubber_hand"})
    PART_FRAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link", HAND_FRAMES["left"], HAND_FRAMES["right"],
                   "left_ankle_roll_link", "right_ankle_roll_link", "torso_link", "head_link")
    JOINTS_IDLE = "_Turn on **Live robot view** to see every joint of the G1 here._"

    def _joints_table(self, state: dict, parts: Dict[str, "pin.SE3"], t: np.ndarray, force: bool = False) -> None:
        """Robot tab → Live joints: all 29 measured joints (deg), IMU, and where the main parts are."""
        now = time.monotonic()
        if not force and now - getattr(self, "_joints_md_at", 0.0) < 0.25:      # 4 updates/s is readable
            return
        self._joints_md_at = now
        deg = lambda v: f"{np.degrees(v):+6.1f}"
        tc = lambda i: mt.temp_cell(getattr(self, "_motors", None), i)    # motor °C, both values
        rows = ["| joint (deg) | left | right | left °C | right °C |", "|---|---:|---:|---:|---:|"]
        for i, sfx in enumerate(config.ARM_JOINT_SUFFIXES):
            rows.append(f"| {sfx.replace('_', ' ')} | {deg(state['left'][i])} | {deg(state['right'][i])} "
                        f"| {tc(mt.ARM_MOTORS['left'][i])} | {tc(mt.ARM_MOTORS['right'][i])} |")
        legs = state.get("legs")
        if legs:
            for i, sfx in enumerate(config.LEG_JOINT_SUFFIXES):
                rows.append(f"| {sfx.replace('_', ' ')} | {deg(legs['left'][i])} | {deg(legs['right'][i])} "
                            f"| {tc(mt.LEG_MOTORS['left'][i])} | {tc(mt.LEG_MOTORS['right'][i])} |")
        if state.get("waist"):                   # one waist: its angle and °C in the left columns
            for k, name in enumerate(("yaw", "roll", "pitch")):
                rows.append(f"| waist {name} | {deg(state['waist'][k])} | | {tc(mt.WAIST_MOTORS[k])} | |")
        lines = ["\n".join(rows)]
        if state.get("rpy"):
            r = state["rpy"]
            lines.append(f"**Pelvis (IMU)** roll {deg(r[0])}, pitch {deg(r[1])}, yaw {deg(r[2])} deg")
        prow = ["| part (m, pelvis frame) | x | y | z |", "|---|---:|---:|---:|"]
        for label, name in (("left hand", self.HAND_FRAMES["left"]), ("right hand", self.HAND_FRAMES["right"]),
                            ("left foot", "left_ankle_roll_link"), ("right foot", "right_ankle_roll_link"),
                            ("torso", "torso_link"), ("head", "head_link")):
            p = parts[name].translation
            prow.append(f"| {label} | {p[0]:+.3f} | {p[1]:+.3f} | {p[2]:+.3f} |")
        lines.append("\n".join(prow))
        lines.append(f"Pelvis {t[2] + config.PELVIS_HEIGHT:.3f} m above the soles (leg angles; the floor grid "
                     f"uses {config.PELVIS_HEIGHT:.3f} m)")
        self.joints_md.content = "\n\n".join(lines)

    def _show_motors(self, state: dict) -> None:
        """Motor temperatures / voltage / errors from a STATE line (only every player.MOTOR_PERIOD carries
        them): the hottest-motor line and the 3D tint. Display only."""
        data = mt.parse(state)
        if data is None or not self._robot_view:
            return
        self._motors = data
        self.hottest_html.content = mt.hottest_html(data)
        self._tint_motors()

    def _tint_motors(self) -> None:
        on = self._robot_view and self._motors is not None and self.show_temps.value
        self.motor_tint.show(mt.bands(self._motors) if on else None)

    def _set_robot_view(self, on: bool):
        if on and not self._robot_view:
            self._carry_start()
        elif not on:
            self._carry_end()
        self._robot_view = on
        self.wbp._place_gizmos()                  # the whole-body hand gizmos and points: not on the real robot
        self.wbp._draw_points()
        if not on:
            self._motors = None
            self.hottest_html.content = mt.hottest_html(None)
            self.motor_tint.hide()
            self.robot_frame.wxyz, self.robot_frame.position = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            self.joints_md.content = self.JOINTS_IDLE
            self._refresh(move_gizmo=True)        # back to the edit pose
            self.wbp.redraw()                     # or the Whole body tab's pose

    def _clear_robot_com_if_idle(self) -> None:
        """The robot's CoM is only shown while its pose streams in (live view or a run)."""
        if not self._robot_view and "robot" in self._com_info:
            self._clear_com("robot")

    def _on_live_view(self):
        if self.live_view.value:
            if self.runner.busy:
                self._say("the player is busy; live view starts with the next run")
                return
            self._set_robot_view(True)
            try:
                self.runner.monitor(self.iface.value.strip() or "eth0",
                                    lambda code, out: self._live_ended())
            except (StepError, OSError) as e:
                self._set_robot_view(False)
                self._say(f"live view not started: {e}")
                return
            self._say("live robot view: the model follows the G1 (read-only)")
        else:
            self.runner.stop_monitor()

    def _live_ended(self):
        if self.runner.mode != "play":
            self._set_robot_view(False)

    def _on_runner_status(self, text: str):
        """Remote backend: the connection and the G1's state changed (called from the runner's threads)."""
        md = getattr(self, "backend_md", None)
        if md is not None and md.content != text:
            md.content = text

    def _robot_line(self, line: str):
        self.robot_log = (self.robot_log + [line])[-12:]
        self.robot_md.content = "```\n" + "\n".join(self.robot_log) + "\n```"
        if line.startswith("holding the end pose"):
            self._say(f"holding the end pose: press **STOP robot** to release "
                      f"(released anyway after {config.HOLD_AT_END_MAX_S:.0f} s)")

    def _invalidate_dry(self):
        if getattr(self, "runner", None) is not None and self.runner.dry_ok_for is not None:
            if self.runner.dry_ok_for != self._run_signature():
                self.runner.dry_ok_for = None
        if hasattr(self, "run_btn"):
            self.run_btn.disabled = self.runner.dry_ok_for is None or self.runner.busy

    def _run_args(self, run=None) -> List[str]:
        path, sha = run or getattr(self, "_run", None) or ("", "")
        args = [path, "--expect-sha256", sha, "--iface", self.iface.value.strip() or "eth0", "--speed", f"{float(self.speed.value):.2f}"]
        if not self.use_hands.value:
            args.append("--no-hands")
        if self.hold_end.value:
            args += ["--hold-at-end", f"{config.HOLD_AT_END_MAX_S:.0f}"]
        elif not self.ret.value:
            args.append("--no-return")
        return args

    def _end_words(self) -> str:
        if self.hold_end.value:
            return f"holds the end pose up to {config.HOLD_AT_END_MAX_S:.0f} s (STOP robot releases)"
        return "returns to start" if self.ret.value else "stays at the end"

    def _run_signature(self, run=None) -> str:
        # Studio replaces (never mutates) its timeline on every change (home included), so the compiled
        # dense-trajectory JSON is rebuilt only when it changes, not on every keystroke/refresh.
        tl, scene = self.studio.tl, self.studio.scene
        c = self._sig_cache
        if c is None or c[0] is not tl or c[1] is not scene:
            try:
                seq = self.studio.to_sequence()
            except StepError:
                return ""
            c = self._sig_cache = (tl, scene, json.dumps([seq["home"], seq["steps"], seq["scene"]],
                                                         sort_keys=True))
        return c[2] + json.dumps(self._run_args(run))

    def _robot_busy(self) -> bool:
        """A dry run, robot run or pose read is running (the read-only live view gives way, so not it)."""
        return self.runner.busy and self.runner.mode != "monitor"

    def _on_dry_run(self):
        if self._robot_busy():
            self._say("the player is running: wait for it (or STOP robot) before a new dry run")
            return
        import hashlib
        import tempfile
        path = None
        try:
            with self.lock:                               # file and signature from the same timeline
                seq = sq.validate_sequence(self.studio.to_sequence())
                data = json.dumps(seq, indent=1).encode()
                fd, path = tempfile.mkstemp(prefix=RUN_PREFIX, suffix=".json", dir=config.SEQUENCE_DIR)
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                run = (path, hashlib.sha256(data).hexdigest())
                sig = self._run_signature(run)
            self.robot_log = []
            self._robot_line("dry run ...")
            self.run_btn.disabled = True
            old, self._run = getattr(self, "_run", None), run
            try:
                self.runner.dry_run(sig, self._run_args(run), lambda code, out: self._after_dry(code))
            except StepError:
                self._run = old
                raise
            path = None                                   # in use: kept until the next dry run
            if old and os.path.exists(old[0]):
                os.remove(old[0])
            for f in os.listdir(config.SEQUENCE_DIR):      # left over by an earlier editor session
                p = os.path.join(config.SEQUENCE_DIR, f)
                if f.startswith(RUN_PREFIX) and p != run[0] and time.time() - os.path.getmtime(p) > 86400:
                    os.remove(p)
        except (StepError, sq.SequenceError, OSError) as e:
            self._say(str(e))
        finally:
            if path is not None and os.path.exists(path):
                os.remove(path)

    def _after_dry(self, code: int):
        if self.live_view.value:
            self._on_live_view()
        ok = self.runner.dry_ok_for is not None
        self.run_btn.disabled = not ok
        self._say("dry run OK: Play on robot is enabled" if ok else "dry run refused: see the Robot log")

    def _on_play_robot(self, client):
        if self._robot_busy():
            self._say("the player is running: wait for it (or STOP robot)")
            return
        if self.runner.dry_ok_for != self._run_signature():
            self._say("run the dry run first (the sequence or options changed since)")
            self.run_btn.disabled = True
            return
        with client.gui.add_modal("Play on the real robot?") as modal:
            client.gui.add_markdown(
                f"Speed **{float(self.speed.value):.2f}**, hands **{'on' if self.use_hands.value else 'off'}**, "
                f"{self._end_words()}. After that the arms are handed back to the G1's controller, which "
                "brings them to the default pose.\n\n"
                "- Unitree **remote in hand**\n- **1 m clear** around the arms\n"
                "- **g1-armserver stopped**, no WebApp arm actions\n\nType **PLAY** to start.")
            word = client.gui.add_text("Type PLAY", "")
            go = client.gui.add_button("Start", color="orange")
            cancel = client.gui.add_button("Cancel")

            @go.on_click
            def _(_ev):
                if word.value.strip() != "PLAY":
                    word.value = ""
                    return
                modal.close()
                if self._robot_busy():
                    self._say("the player is running: wait for it (or STOP robot)")
                    return
                try:
                    self.robot_log = []
                    self.run_btn.disabled = True
                    self._set_robot_view(True)
                    self.runner.play(self._run_signature(), self._run_args(), lambda code, out: self._after_run(code))
                    self._say("playing on the robot: STOP releases the arms")
                except StepError as e:
                    self._set_robot_view(False)  # refused (e.g. by the G1 agent): back to the edit pose
                    self._say(str(e))

            @cancel.on_click
            def _(_ev):
                modal.close()

    def _after_run(self, code: int):
        self.run_btn.disabled = True
        self._set_robot_view(False)
        if self.live_view.value:
            self._on_live_view()
        self._say("robot run finished" if code == 0 else f"robot run ended with code {code}: see the Robot log")

    def _on_stop(self):
        if self.runner.stop():
            self._say("STOP sent: releasing the arms over 3 s")
        else:
            self._say("nothing is running")

    def _on_robot_pose(self):
        def done(pose, out):
            if self.live_view.value:
                self._on_live_view()             # reading the pose replaced the live view
            if not pose:
                self._say("could not read the robot pose: " + (out[-1] if out else "no output"))
                return
            with self.lock:
                try:
                    self._set_home({s: np.array(pose[s]) for s in config.SIDES},
                                   "robot pose (" + time.strftime("%H:%M") + ")")
                    self._changed()
                    self.q = _copy_q(self.studio.home)
                    self._refresh(move_gizmo=True)
                    self._say("home = robot's current arm pose")
                except StepError as e:
                    self._say(f"robot pose read, but: {e}")
                    self._changed()
        try:
            self.runner.read_pose(self.iface.value.strip() or "eth0", done)
            self._say("reading the robot's arm pose ...")
        except StepError as e:
            self._say(str(e))

    def _on_take_robot_pose(self):
        """Teach by showing: the editor's arms go to the G1's measured pose, ready for Add step."""
        def done(pose, out):
            if self.live_view.value:
                self._on_live_view()
            if not pose:
                self._say("could not read the robot pose: " + (out[-1] if out else "no output"))
                return
            with self.lock:
                self._end_point_edit()
                self.q = {s: np.array(pose[s], dtype=float) for s in config.SIDES}
                self._refresh(move_gizmo=True)
                hit = self.studio.cc.check(self.q, hands=self.hands)
                if hit:
                    self._say(f"robot pose taken, but it is within {config.COLLISION_MARGIN * 100:.0f} cm of the "
                              f"body ({hit}): a move to it will be refused")
                else:
                    self._say("robot pose taken: press Add move (Arms: both, or one arm)")
        try:
            self.runner.read_pose(self.iface.value.strip() or "eth0", done)
            self._say("reading the robot's arm pose ...")
        except StepError as e:
            self._say(str(e))

    def run(self):
        print(f"editor on http://{config.EDITOR_HOST}:{config.EDITOR_PORT}  (Ctrl+C to stop); "
              f"robot backend: {self.runner.kind}"
              + (f" ({self.runner.url})" if self.runner.kind == "remote" else ""))
        try:
            while True:
                time.sleep(1.0)
        finally:
            if self.runner.stop():          # nobody can watch a run once the editor is gone
                print("editor exiting: stopped the robot run (arms released smoothly)")
            self.runner.close()
            self.timeline_server.stop()
            self.sgp.close()                # the simulator's worker process


# ── Whole body tab (simulation only) ─────────────────────────────────────────────────────────────

class WholeBodyPanel:
    """The Whole body tab: make whole-body poses (legs, waist, arms, hands), list them as keyframes, preview
    them in 3D with the soles on the floor grid, save/load wholebody/*.json. Simulation only: nothing here
    talks to the robot, and the files cannot be played (wholebody.py).

    The 3D model is shared with the arm editor: "Show whole body in 3D" (ticked by any edit here) makes it
    show this tab's pose; the arm editor's helpers (block points, its CoM, gizmo) are hidden meanwhile. The
    live robot view always wins. The table is the one of the Build tab, fixed on the floor."""

    ARM_SOURCES = ("Home (arm sequence start)", "End of the arm sequence", "Editor arm pose")
    MARKER_START = (0.35, -0.20, 0.75)            # m, floor frame: in front of the right hand
    POINT_COLOR, POINT_SEL_COLOR = (255, 170, 0), (255, 230, 0)
    MOVE_DIRS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1),
                 "-z": (0, 0, -1)}
    OK_COLOR, BAD_COLOR, COM_COLOR = (40, 160, 70), (230, 40, 40), (150, 60, 200)
    NO_SEL = "(none)"
    TL_CHANNEL = "wb"
    TL_LANES = ("legs", "left", "right", "hands")  # legs + waist, left arm, right arm, both hands
    TL_HEIGHT = 170                                # px: toolbar + ruler + 4 lanes

    def __init__(self, app: "EditorApp"):
        self.app = app
        self.wb = wbm.WholeBodyStudio(scene=app.studio.scene)
        self.checker = self.wb.checker
        self.stance = self.checker.stance
        self.hand_ik = self.wb.hand_ik
        self.pose = wbm.Pose.standing()
        self.gizmos: Dict[str, object] = {}          # side -> transform controls on that hand (whole-body view)
        self._dragging: Optional[str] = None         # the side whose hand gizmo is being dragged
        self.pt_sel: Optional[str] = None            # name of the selected point
        self.marker = None                           # the point marker (transform controls), whole-body view
        self._pt_nodes: list = []
        self.sel: Optional[str] = None               # id of the selected keyframe
        self.view = False
        self._syncing = False
        self._playing = False
        self._stop = threading.Event()
        self._nodes: Dict[str, object] = {}
        self._labels: Dict[str, str] = {}            # dropdown label -> keyframe id
        self._last: Optional[wbm.FrameCheck] = None
        # the keyframe timeline: the arm editor's timeline page and server, channel "wb"
        app.timeline_server.add_channel(self.TL_CHANNEL, self._on_timeline_edit)

    # ── layout ──
    def build(self, g) -> None:
        g.add_markdown("**Simulation only.** Whole-body poses (legs, waist, arms) checked on every frame; "
                       "nothing here is ever played on the G1.")
        self.view_cb = g.add_checkbox("Show whole body in 3D", False,
                                      hint="The model shows this tab's pose, soles on the floor grid; off = the "
                                           "arm editor again. Any edit here ticks it")
        self.md = g.add_markdown("")
        with g.add_folder("Pose"):
            self.preset = g.add_button_group("Preset", list(config.WB_PRESETS))
            self.down = g.add_slider("Body down (cm)", 0.0, config.WB_DROP_MAX * 100, 0.5, 0.0,
                                     hint="Pelvis lowered from standing; the legs are solved with the soles flat")
            self.flat = g.add_checkbox("Keep feet flat", True,
                                       hint="A leg slider re-solves that leg's other joints and the other leg: soles "
                                            "flat, feet on their spots, pelvis tilt kept")
            self.leg_sl: Dict[str, list] = {}
            for s in config.SIDES:
                lo, hi = self.stance.limits(s)
                with g.add_folder(f"{s.capitalize()} leg", expand_by_default=False):
                    self.leg_sl[s] = [g.add_slider(sfx.replace("_", " "), float(lo[i]), float(hi[i]), 0.01,
                                                   float(self.pose.legs[s][i]))
                                      for i, sfx in enumerate(config.LEG_JOINT_SUFFIXES)]
            with g.add_folder("Waist", expand_by_default=False):
                lo, hi = self.checker.lower[wbm.GROUPS["waist"]], self.checker.upper[wbm.GROUPS["waist"]]
                self.waist_sl = [g.add_slider(w, float(lo[i]), float(hi[i]), 0.01, 0.0)
                                 for i, w in enumerate(wbm.WAIST_SUFFIXES)]
            self.arm_src = g.add_dropdown("Arms from", list(self.ARM_SOURCES))
            self.arm_btn = g.add_button("Set arms", hint="Both arms (and their hand values) from the choice above")
            self.hand_sl = {s: g.add_slider(f"{s} hand (1 open, 0 closed)", 0.0, 1.0, 0.05, 1.0) for s in config.SIDES}
        with g.add_folder("Arms"):
            g.add_markdown("Floor frame: **x** forward, **y** left, **z** up from the floor. Drag the gizmo on a "
                           "hand in 3D (whole-body view) to move it; legs and waist stay.")
            self.arm_sl: Dict[str, list] = {}
            for s in config.SIDES:
                lo, hi = self.hand_ik.arms[s].lower, self.hand_ik.arms[s].upper
                with g.add_folder(f"{s.capitalize()} arm", expand_by_default=False):
                    self.arm_sl[s] = [g.add_slider(sfx.replace("_", " "), float(lo[i]), float(hi[i]), 0.01,
                                                   float(self.pose.arms[s][i]))
                                      for i, sfx in enumerate(config.ARM_JOINT_SUFFIXES)]
            self.mv_side = g.add_dropdown("Move hand", list(config.SIDES), initial_value="right")
            self.mv_step = g.add_number("Step (cm)", 2.0, min=0.1, max=20.0, step=0.1)
            self.mv_btns = g.add_button_group("Move", list(self.MOVE_DIRS))
            self.hands_md = g.add_markdown("")
        with g.add_folder("Points"):
            g.add_markdown("Hand points in the floor frame (x forward, y left, z up from the floor). Drag the "
                           "marker (whole-body view) or type x, y, z, then Add point.")
            self.pt_side = g.add_dropdown("Hand", list(config.SIDES), initial_value="right",
                                          hint="The hand that Go to point / Points → keyframes moves")
            self.pt_xyz = g.add_vector3("Marker xyz (m)", tuple(self.MARKER_START), step=0.01,
                                        hint="Floor frame; follows the 3D marker, typing moves it")
            self.pt_name = g.add_text("New point name", "", hint="Empty: point1, point2, ...")
            self.pt_add = g.add_button("Add point", hint="A point at the marker, at the end of the list")
            self.pt_hand = g.add_button("Marker to hand", hint="The marker onto the chosen hand")
            self.pt_md = g.add_markdown("")
            self.pt_pick = g.add_dropdown("Selected point", [self.NO_SEL],
                                          hint="Selecting a point puts the marker on it")
            self.pt_rename = g.add_text("Rename to", "")
            self.pt_rename_btn = g.add_button("Rename")
            self.pt_order = g.add_button_group("Point", ["Up", "Down", "Delete"])
            self.pt_go = g.add_button("Go to point", hint="The chosen hand to the selected point (IK in the current "
                                                          "pose, hand orientation kept); then Add keyframe")
            self.pt_dur = g.add_number("Duration per point (s)", 2.0, min=config.WB_MIN_DURATION,
                                       max=config.WB_MAX_DURATION, step=0.1)
            self.pt_kf = g.add_button("Points → keyframes", hint="One keyframe per point, in order, at the end of the "
                                                                "list: this pose with the hand at the point")
        with g.add_folder("Keyframes"):
            self.tl_html = g.add_html(self.app.timeline_server.iframe_html(self.TL_HEIGHT, mode=self.TL_CHANNEL))
            self.list_md = g.add_markdown("")
            self.kf_pick = g.add_dropdown("Selected", [self.NO_SEL],
                                          hint="Selecting a keyframe puts its pose into the controls above")
            self.kf_name = g.add_text("Name", "", hint="Empty: pose1, pose2, ...")
            self.kf_dur = g.add_number("Duration (s)", 2.0, min=config.WB_MIN_DURATION, max=config.WB_MAX_DURATION,
                                       step=0.1, hint="Time to move into this pose from the previous keyframe "
                                                      "(the first: from standing)")
            self.add_btn = g.add_button("Add keyframe", hint="This pose at the end of the list (refused if a frame fails)")
            self.upd_btn = g.add_button("Update selected", hint="The selected keyframe takes this pose, name and duration")
            self.order = g.add_button_group("Selected", ["Up", "Down", "Delete"])
            self.edit_grp = g.add_button_group("Edit", ["Undo", "Redo", "Clear"])
            self.play_btn = g.add_button("Preview", color="green", hint="Plays the list in 3D from standing")
            self.stop_btn = g.add_button("Stop preview")
            self.worst_btn = g.add_button("Show worst frame", hint="The frame with the smallest CoM margin (display only)")
        with g.add_folder("File", expand_by_default=False):
            self.f_name = g.add_text("Save as", "new_wholebody")
            self.save_btn = g.add_button("Save", hint="wholebody/<name>.json; asks before overwriting")
            self.f_pick = g.add_dropdown("Saved", self._file_options())
            self.load_btn = g.add_button("Load selected")
            self.del_btn = g.add_button("Delete selected", hint="Asks first")
            self.files_btn = g.add_button("Refresh list")

        self.view_cb.on_update(lambda _: self._on_view())
        self.preset.on_click(lambda ev: self._do(lambda: self._on_preset(ev.target.value)))
        self.down.on_update(lambda _: self._synced() or self._do(self._on_down))
        for s in config.SIDES:
            for i, sl in enumerate(self.leg_sl[s]):
                sl.on_update(lambda _, s=s, i=i: self._synced() or self._do(lambda: self._on_leg(s, i)))
            self.hand_sl[s].on_update(lambda _, s=s: self._synced() or self._do(lambda: self._on_hand(s)))
        for i, sl in enumerate(self.waist_sl):
            sl.on_update(lambda _, i=i: self._synced() or self._do(lambda: self._on_waist(i)))
        self.arm_btn.on_click(lambda _: self._do(self._on_arms))
        for s in config.SIDES:
            for i, sl in enumerate(self.arm_sl[s]):
                sl.on_update(lambda _, s=s, i=i: self._synced() or self._do(lambda: self._on_arm_joint(s, i)))
        self.mv_btns.on_click(lambda ev: self._do(lambda: self._on_move_hand(ev.target.value)))
        self._make_gizmos()
        self._make_marker()
        self.pt_xyz.on_update(lambda _: self._synced() or self._on_marker_typed())
        self.pt_add.on_click(lambda _: self._do(self._on_add_point))
        self.pt_hand.on_click(lambda _: self._do(self._on_marker_to_hand))
        self.pt_pick.on_update(lambda _: self._synced() or self._do(self._on_pick_point))
        self.pt_rename_btn.on_click(lambda _: self._do(self._on_rename_point))
        self.pt_order.on_click(lambda ev: self._do(lambda: self._on_point_order(ev.target.value)))
        self.pt_go.on_click(lambda _: self._do(self._on_go_point))
        self.pt_kf.on_click(lambda _: self._do(self._on_points_kf))
        self.kf_pick.on_update(lambda _: self._synced() or self._do(self._on_pick))
        self.add_btn.on_click(lambda _: self._do(self._on_add))
        self.upd_btn.on_click(lambda _: self._do(self._on_update))
        self.order.on_click(lambda ev: self._do(lambda: self._on_order(ev.target.value)))
        self.edit_grp.on_click(lambda ev: self._do(lambda: self._on_edit(ev.target.value)))
        self.play_btn.on_click(lambda _: self._on_play())
        self.stop_btn.on_click(lambda _: self._stop.set())
        self.worst_btn.on_click(lambda _: self._do(self._on_worst))
        self.save_btn.on_click(lambda ev: self._on_save(ev.client))
        self.load_btn.on_click(lambda _: self._do(self._on_load))
        self.del_btn.on_click(lambda ev: self._on_delete(ev.client))
        self.files_btn.on_click(lambda _: self._refresh_files())
        self._changed()
        self._show_pose()

    # ── helpers ──
    def _synced(self) -> bool:
        """True while the panel sets its own controls (their callbacks then do nothing)."""
        return self._syncing

    def _say(self, msg: str) -> None:
        self.app._say(msg)

    def _do(self, fn) -> None:
        """Run an edit under the editor lock; a refusal (WholeBodyError) goes to the status line."""
        if self._playing:
            self._say("whole-body preview is playing (Stop preview)")
            return
        with self.app.lock:
            try:
                fn()
            except StepError as e:
                self._say(str(e))
                self._sync_controls()
            self._changed()

    def _set_view(self, on: bool, draw: bool = True) -> None:
        if on == self.view:
            return
        self.view = on
        app = self.app
        if on and getattr(app, "sgp", None) is not None and app.sgp.view:
            app.sgp.set_view(False)              # one 3D view at a time
        self._syncing = True
        try:
            self.view_cb.value = on
        finally:
            self._syncing = False
        for h in app.arm_groups + [app.gizmo, app.tcp_marker]:
            h.visible = not on
        if on:
            if draw:
                self.redraw()
        else:
            for n in self._nodes.values():
                n.remove()
            self._nodes.clear()
            self._place_gizmos()
            self._draw_points()
            if not app._robot_view:              # the live robot view keeps its frame (IMU tilt)
                app.robot_frame.wxyz, app.robot_frame.position = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            app._draw_scene()
            app._refresh(move_gizmo=True)

    def _on_view(self) -> None:
        if self._syncing:
            return
        with self.app.lock:
            self._set_view(bool(self.view_cb.value))

    def redraw(self) -> None:
        """Show the current pose again (e.g. after the live robot view ends)."""
        if self.view and not self._playing:
            self._show_pose()

    def scene_changed(self) -> None:
        """The Build tab's table changed (or a file brought another): re-check the keyframes."""
        problem = self.wb.set_scene(self.app.studio.scene)
        if problem and self.wb.keyframes:
            self._say(f"{self.app.status_text}; whole body: {problem}")
        self._changed()
        self.redraw()

    # ── pose controls ──
    def _sync_controls(self) -> None:
        """Every control of the Pose folder from self.pose."""
        self._syncing = True
        try:
            for s in config.SIDES:
                for i, sl in enumerate(self.leg_sl[s]):
                    sl.value = float(self.pose.legs[s][i])
                self.hand_sl[s].value = round(float(self.pose.hands[s]), 2)
                for i, sl in enumerate(self.arm_sl[s]):
                    sl.value = float(self.pose.arms[s][i])
            for i, sl in enumerate(self.waist_sl):
                sl.value = float(self.pose.waist[i])
            d = self.stance.drop(self.pose.legs) * 100
            self.down.value = float(min(max(round(d * 2) / 2, 0.0), config.WB_DROP_MAX * 100))
        finally:
            self._syncing = False

    def _set_pose(self, pose: wbm.Pose) -> None:
        self.pose = pose.copy()
        self._sync_controls()
        self._set_view(True, draw=False)
        self._show_pose()

    def _on_preset(self, name: str) -> None:
        legs, ok = lg.preset_legs(self.stance, name)
        if not ok:
            raise wbm.WholeBodyError(f"{name}: the legs cannot reach it")
        p = self.pose.copy()
        p.legs = legs
        self._set_pose(p)
        self._say(f"preset {name}: pelvis {config.WB_PRESETS[name] * 100:.0f} cm down")

    def _on_down(self) -> None:
        d = float(self.down.value) / 100
        legs, ok = self.stance.at_drop(self.pose.legs, d)
        if not ok:
            raise wbm.WholeBodyError(f"body down {d * 100:.1f} cm: out of reach with the soles flat and the "
                                     "pelvis tilt kept (the ankle pitch is at its limit)")
        p = self.pose.copy()
        p.legs = legs
        self._set_pose(p)
        self._say(f"body {d * 100:.1f} cm down")

    def _on_leg(self, s: str, i: int) -> None:
        v = float(self.leg_sl[s][i].value)
        name = f"{s} {config.LEG_JOINT_SUFFIXES[i].replace('_', ' ')}"
        if self.flat.value:
            legs, ok = self.stance.keep_flat(self.pose.legs, s, i, v)
            if not ok:
                raise wbm.WholeBodyError(f"{name} {v:+.2f} rad: the feet cannot stay flat on their spots "
                                         "(a joint limit or out of reach)")
        else:
            legs = lg.copy_legs(self.pose.legs)
            legs[s][i] = v
        p = self.pose.copy()
        p.legs = legs
        self._set_pose(p)
        self._say(f"{name} {v:+.2f} rad" + ("" if self.flat.value else " (feet not kept flat)"))

    def _on_waist(self, i: int) -> None:
        p = self.pose.copy()
        p.waist[i] = float(self.waist_sl[i].value)
        self._set_pose(p)

    def _on_hand(self, s: str) -> None:
        p = self.pose.copy()
        p.hands[s] = float(self.hand_sl[s].value)
        self._set_pose(p)

    def _on_arms(self) -> None:
        app, p = self.app, self.pose.copy()
        src = self.arm_src.value
        if src == self.ARM_SOURCES[0]:
            p.arms = {s: np.array(app.studio.home[s], dtype=float) for s in config.SIDES}
            p.hands = {s: 1.0 for s in config.SIDES}
        elif src == self.ARM_SOURCES[1]:
            for s in config.SIDES:
                q, h = app.studio.lane_end_pose(s)
                p.arms[s], p.hands[s] = np.array(q, dtype=float), float(h)
        else:
            p.arms = {s: np.array(app.q[s], dtype=float) for s in config.SIDES}
            p.hands = {s: float(app.hands[s]) for s in config.SIDES}
        self._set_pose(p)
        self._say(f"arms: {src.lower()}")

    # ── arms ──
    def _on_arm_joint(self, s: str, i: int) -> None:
        p = self.pose.copy()
        p.arms[s][i] = float(self.arm_sl[s][i].value)
        self._set_pose(p)

    def _on_move_hand(self, d: str) -> None:
        side = self.mv_side.value
        step = float(self.mv_step.value) / 100
        delta = np.array(self.MOVE_DIRS[d], dtype=float) * step
        self._set_pose(self.hand_ik.move(self.pose, side, delta, self.wb.scene))
        self._say(f"{side} hand {d} {step * 100:.1f} cm (floor frame; legs and waist kept)")

    def _make_gizmos(self) -> None:
        """A transform gizmo on each hand (shown with the whole-body view): drag -> that arm's IK."""
        sc = self.app.server.scene
        for s in config.SIDES:
            g = sc.add_transform_controls(f"/wb/hand_gizmo/{s}", scale=0.12, visible=False)
            g.on_update(lambda ev, s=s: self._on_gizmo_event(s, getattr(ev, "phase", "update")))
            self.gizmos[s] = g

    def _on_gizmo_event(self, side: str, phase: str) -> None:
        """viser: one callback per drag phase (start / update / end)."""
        if phase == "start":
            self._dragging = side
            return
        self._on_gizmo(side)
        if phase == "end":
            self._on_gizmo_end(side)

    def _place_gizmos(self) -> None:
        """Each hand gizmo on its hand (not the one being dragged); hidden off the whole-body view."""
        show = self.view and not self._playing and not self.app._robot_view
        hands = self.hand_ik.hands(self.pose) if show else {}
        for s, g in self.gizmos.items():
            g.visible = show
            if show and s != self._dragging:
                g.position, g.wxyz = wbm.scene_of(hands[s].translation), gc.wxyz_of(hands[s])

    def _on_gizmo(self, side: str) -> None:
        """A hand gizmo moved: that arm's IK to it (floor frame) with the current legs and waist. A target the
        hand cannot reach, or a pose that fails a check, is refused (the pose stays; the gizmo snaps back
        when let go)."""
        if self._synced() or self._playing or not self.view:
            return
        with self.app.lock:
            g = self.gizmos[side]
            target = pin.SE3(gc.se3_from(g.position, g.wxyz).rotation, wbm.floor_of(g.position))
            new, ok = self.hand_ik.solve(self.pose, side, target, max_iter=2 * config.IK_LIVE_ITER, spread=False)
            if not ok:
                self._say(f"{side} hand: target not reached (out of reach in this pose?); pose kept")
                return
            problem = self.checker.frame(new, self.wb.scene).problem
            if problem:
                self._say(f"{side} hand there: {problem}; pose kept")
                return
            self.pose = new
            self._sync_controls()
            self._show_pose()
            self._say(f"{side} hand at {self._xyz(target.translation)}")

    def _on_gizmo_end(self, side: str) -> None:
        self._dragging = None
        with self.app.lock:
            self._place_gizmos()                         # back on the hand (also after a refused drag)

    @staticmethod
    def _xyz(p) -> str:
        return f"({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m"

    def _hands_text(self) -> str:
        h = self.hand_ik.hands(self.pose)
        return "  \n".join(f"{s} hand (floor frame): {self._xyz(h[s].translation)}" for s in config.SIDES)

    # ── points ──
    def _make_marker(self) -> None:
        sc = self.app.server.scene
        self.marker = sc.add_transform_controls("/wb/point_marker", scale=0.1, disable_rotations=True,
                                                position=wbm.scene_of(self.MARKER_START), visible=False)
        sc.add_icosphere("/wb/point_marker/ball", radius=0.015, color=self.POINT_SEL_COLOR)
        self.marker.on_update(lambda _: self._on_marker_dragged())

    def _marker_xyz(self) -> np.ndarray:
        """The marker in the floor frame (the typed / dragged value)."""
        return wbm.point_xyz(self.pt_xyz.value, "marker")

    def _set_marker(self, xyz) -> None:
        xyz = np.asarray(xyz, dtype=float)
        self._syncing = True
        try:
            self.pt_xyz.value = tuple(round(float(v), 4) for v in xyz)
        finally:
            self._syncing = False
        if self.marker is not None:
            self.marker.position = wbm.scene_of(xyz)

    def _on_marker_dragged(self) -> None:
        if self.marker is None or not self.view:
            return
        with self.app.lock:
            xyz = wbm.floor_of(self.marker.position)
            self._syncing = True
            try:
                self.pt_xyz.value = tuple(round(float(v), 4) for v in xyz)
            finally:
                self._syncing = False

    def _on_marker_typed(self) -> None:
        with self.app.lock:
            if self.marker is not None:
                self.marker.position = wbm.scene_of(np.asarray(self.pt_xyz.value, dtype=float))

    def _on_add_point(self) -> None:
        p = self.wb.add_point(self._marker_xyz(), self.pt_name.value)
        self.pt_sel = p.name
        self.pt_name.value = ""
        self._say(f"added {p.name} at {self._xyz(p.xyz)} (floor frame)")

    def _on_marker_to_hand(self) -> None:
        side = self.pt_side.value
        self._set_view(True)
        self._set_marker(self.hand_ik.hand(self.pose, side).translation)
        self._say(f"marker on the {side} hand")

    def _need_point(self) -> wbm.Point:
        if not self.pt_sel:
            raise wbm.WholeBodyError("select a point first")
        return self.wb.point(self.pt_sel)

    def _on_pick_point(self) -> None:
        v = self.pt_pick.value
        self.pt_sel = None if v == self.NO_SEL else v
        if self.pt_sel:
            p = self.wb.point(self.pt_sel)
            self._set_marker(p.xyz)
            self._syncing = True
            try:
                self.pt_rename.value = p.name
            finally:
                self._syncing = False
            self._say(f"{p.name} at {self._xyz(p.xyz)}")

    def _on_rename_point(self) -> None:
        p = self._need_point()
        old = p.name
        self.wb.rename_point(old, self.pt_rename.value)
        self.pt_sel = p.name
        self._say(f"renamed {old} to {p.name}")

    def _on_point_order(self, what: str) -> None:
        p = self._need_point()
        if what == "Delete":
            self.wb.delete_point(p.name)
            self.pt_sel = None
            self._say(f"deleted {p.name}")
        else:
            self.wb.move_point(p.name, -1 if what == "Up" else 1)
            self._say(f"moved {p.name} {what.lower()}")

    def _on_go_point(self) -> None:
        p = self._need_point()
        side = self.pt_side.value
        self._set_pose(self.wb.go_to_point(self.pose, side, p.name))
        self._say(f"{side} hand at {p.name} (Add keyframe keeps this pose)")

    def _on_points_kf(self) -> None:
        side = self.pt_side.value
        kfs = self.wb.points_to_keyframes(self.pose, side, float(self.pt_dur.value))
        self.sel = kfs[-1].id
        self._set_pose(kfs[-1].pose)
        self._say(f"added {len(kfs)} keyframes ({', '.join(k.name for k in kfs)}) with the {side} hand; "
                  f"the sequence is {self.wb.total_time():.1f} s")

    def _points_list(self) -> None:
        """The Points folder (list, dropdown) and the points in 3D, from the studio."""
        if self.pt_sel is not None and not any(p.name == self.pt_sel for p in self.wb.points):
            self.pt_sel = None
        rows = [f"| {i} | {'▶ ' if p.name == self.pt_sel else ''}{p.name} | {p.xyz[0]:+.3f} | {p.xyz[1]:+.3f} | "
                f"{p.xyz[2]:+.3f} |" for i, p in enumerate(self.wb.points, start=1)]
        self.pt_md.content = ("| # | point | x | y | z |\n|---|---|---|---|---|\n" + "\n".join(rows)
                              if rows else "_no points_")
        self._syncing = True
        try:
            self.pt_pick.options = [self.NO_SEL] + [p.name for p in self.wb.points]
            self.pt_pick.value = self.pt_sel or self.NO_SEL
        finally:
            self._syncing = False
        self._draw_points()

    def _draw_points(self) -> None:
        """Each point a small sphere with its name (whole-body view only); the marker with them."""
        for n in self._pt_nodes:
            n.remove()
        self._pt_nodes = []
        show = self.view and not self.app._robot_view
        if self.marker is not None:
            self.marker.visible = show
        if not show:
            return
        sc = self.app.server.scene
        for i, p in enumerate(self.wb.points):
            sel = p.name == self.pt_sel
            at = wbm.scene_of(p.xyz)
            self._pt_nodes.append(sc.add_icosphere(f"/wb/points/p{i}", radius=0.018 if sel else 0.012,
                                                   color=self.POINT_SEL_COLOR if sel else self.POINT_COLOR,
                                                   position=at))
            self._pt_nodes.append(sc.add_label(f"/wb/points/l{i}", ("▶ " if sel else "") + p.name,
                                               position=at + np.array([0.0, 0.0, 0.03]), font_screen_scale=0.7))

    # ── keyframes ──
    def _sel_kf(self) -> Optional[wbm.Keyframe]:
        try:
            return self.wb.find(self.sel) if self.sel else None
        except StepError:
            return None

    def _need_sel(self) -> wbm.Keyframe:
        kf = self._sel_kf()
        if kf is None:
            raise wbm.WholeBodyError("select a keyframe first")
        return kf

    def _on_pick(self) -> None:
        self._select(self._labels.get(self.kf_pick.value))

    def _select(self, kf_id: Optional[str]) -> None:
        """The keyframe becomes the selected one; its pose, name and duration go into the controls."""
        self.sel = kf_id
        kf = self._sel_kf()
        if kf is not None:
            self._syncing = True
            try:
                self.kf_name.value, self.kf_dur.value = kf.name, float(kf.duration)
            finally:
                self._syncing = False
            self._set_pose(kf.pose)
            self._say(f"keyframe '{kf.name}': its pose is in the controls (Update selected writes changes back)")

    def _on_add(self) -> None:
        kf = self.wb.add(self.kf_name.value, float(self.kf_dur.value), self.pose)
        self.sel = kf.id
        self.kf_name.value = ""                          # the next one: its own name or pose<n>
        self._say(f"added '{kf.name}' ({kf.duration:.1f} s); the sequence is {self.wb.total_time():.1f} s")

    def _on_update(self) -> None:
        kf = self._need_sel()
        self.wb.update(kf.id, name=self.kf_name.value, duration=float(self.kf_dur.value), pose=self.pose)
        self._say(f"updated '{self.wb.find(kf.id).name}'")

    def _on_order(self, what: str) -> None:
        kf = self._need_sel()
        if what == "Delete":
            self.wb.delete(kf.id)
            self.sel = None
            self._say(f"deleted '{kf.name}' (Undo brings it back)")
        else:
            self.wb.move(kf.id, -1 if what == "Up" else 1)
            self._say(f"moved '{kf.name}' {what.lower()}")

    def _on_edit(self, what: str) -> None:
        if what == "Clear":
            self.wb.clear()
            self.sel = None
            self._say("whole-body keyframes cleared (Undo brings them back)")
            return
        done = self.wb.undo() if what == "Undo" else self.wb.redo()
        msg = f"{what.lower()}: {len(self.wb.keyframes)} keyframes" if done else f"nothing to {what.lower()}"
        self._say(msg + (f"; {self.wb.problem}" if done and self.wb.problem else ""))

    def _on_worst(self) -> None:
        c = self.wb.compiled
        if not self.wb.keyframes:
            raise wbm.WholeBodyError("no keyframes yet")
        i = c.worst()
        self._set_view(True)
        p = c.pose(i)
        chk = self.checker.frame(p, self.wb.scene, keep=True)
        self._draw(p, chk)
        self._say(f"worst frame {i} at {i / wbm.RATE:.2f} s ({self._kf_at(i)}): CoM inside by "
                  f"{chk.margin * 100:.1f} cm (display only; the controls keep your pose)")

    def _kf_at(self, i: int) -> str:
        for kf, (a, b) in zip(self.wb.keyframes, self.wb.compiled.bounds):
            if a < i <= b:
                return f"moving into '{kf.name}'"
        return "start"

    # ── readout and list ──
    def _changed(self) -> None:
        if self._sel_kf() is None:
            self.sel = None
        rows, self._labels = [], {}
        for n, (kf, (a, b)) in enumerate(zip(self.wb.keyframes, self.wb.compiled.bounds), start=1):
            label = f"{n}. {kf.name} ({kf.duration:.1f} s)"
            self._labels[label] = kf.id
            mark = "▶ " if kf.id == self.sel else ""
            rows.append(f"| {n} | {mark}{kf.name} | {kf.duration:.1f} | {b / wbm.RATE:.1f} |")
        self.list_md.content = ("| # | keyframe | s | at s |\n|---|---|---|---|\n" + "\n".join(rows)
                                if rows else "_no keyframes: make a pose, then Add keyframe_")
        opts = [self.NO_SEL] + list(self._labels)
        sel_label = next((k for k, v in self._labels.items() if v == self.sel), self.NO_SEL)
        self._syncing = True
        try:
            self.kf_pick.options = opts
            self.kf_pick.value = sel_label
        finally:
            self._syncing = False
        self._points_list()
        self._readout()
        self._publish()

    # ── timeline (the arm editor's page, channel "wb") ──
    @staticmethod
    def _parts(p: wbm.Pose) -> Dict[str, np.ndarray]:
        """The pose split by timeline lane."""
        return {"legs": np.concatenate([p.legs["left"], p.legs["right"], p.waist]), "left": p.arms["left"],
                "right": p.arms["right"], "hands": p.hand_vector()}

    def _tl_state(self) -> dict:
        """Every keyframe a block in each lane, one after the other (start = end of the previous one);
        `hold`: that part does not change from the previous keyframe (the first: from standing)."""
        lanes: Dict[str, list] = {k: [] for k in self.TL_LANES}
        prev, t = self._parts(wbm.Pose.standing()), 0.0
        for i, kf in enumerate(self.wb.keyframes):
            cur = self._parts(kf.pose)
            for k in self.TL_LANES:
                lanes[k].append({"id": kf.id, "name": kf.name, "index": i, "start": round(t, 6),
                                 "duration": float(kf.duration), "hold": bool(np.allclose(cur[k], prev[k], atol=1e-4))})
            prev, t = cur, t + float(kf.duration)
        return {"total": round(t, 6), "selected": self.sel, "grid": config.TIMELINE_GRID,
                "min": config.WB_MIN_DURATION, "lanes": lanes}

    def _publish(self) -> None:
        self.app.timeline_server.publish(self._tl_state(), channel=self.TL_CHANNEL)

    def _on_timeline_edit(self, body: dict) -> None:
        """A request from the keyframe timeline (worker thread): select, set_duration, move (to a position),
        delete, undo, redo. Applied and checked like the panel's buttons; the state is published afterwards
        either way, so a refused drag snaps back on the page."""
        with self.app.lock:
            try:
                if self._playing:
                    raise StepError("whole-body preview is playing (Stop preview)")
                op = body.get("op")
                if op in ("undo", "redo"):
                    self._on_edit(op.capitalize())
                    return
                kf = self.wb.find(str(body.get("id")))
                if op == "select":
                    self._select(kf.id)
                elif op == "set_duration":
                    self.wb.update(kf.id, duration=float(body["duration"]))
                    self.sel = kf.id
                    self._say(f"'{kf.name}': {self.wb.find(kf.id).duration:.1f} s; the sequence is "
                              f"{self.wb.total_time():.1f} s")
                elif op == "move":
                    self.wb.move_to(kf.id, int(body["index"]))
                    self.sel = kf.id
                    self._say(f"moved '{kf.name}' to position {self.wb.index(kf.id) + 1}")
                elif op == "delete":
                    self.sel = kf.id
                    self._on_order("Delete")
                else:
                    raise StepError(f"unknown timeline edit {op!r}")
            except StepError as e:
                self._say(str(e))
            except (KeyError, TypeError, ValueError, ArithmeticError) as e:   # e.g. duration: Infinity
                self._say(f"bad timeline edit: {e!r}")
            except Exception as e:                   # never leave the page without a fresh state
                self._say(f"timeline edit failed: {e!r}")
            finally:
                self._changed()

    def _readout(self) -> None:
        lines = []
        c = self._last
        if c is not None:
            h = c.height
            lines.append(f"**Pose:** pelvis {h * 100:.1f} cm above the floor ({(self.stance.stand_height - h) * 100:.1f} cm "
                         f"down) · CoM {'inside' if c.margin > 0 else 'OUTSIDE'} the feet by {abs(c.margin) * 100:.1f} cm · "
                         + ("**clear**" if c.problem is None else f"**{c.problem}**"))
        kfs = self.wb.keyframes
        if kfs:
            s = self.wb.compiled.summary() if not self.wb.problem else None
            if s is not None:
                w = s["worst_frame"]
                lines.append(f"**Sequence:** {len(kfs)} keyframes, {self.wb.total_time():.1f} s · min CoM margin "
                             f"{s['min_com_margin_m'] * 100:.1f} cm at {s['worst_time_s']:.2f} s (frame {w}, "
                             f"{self._kf_at(w)}) · lowest pelvis {s['min_pelvis_height_m'] * 100:.1f} cm · peak speed "
                             f"legs {s['max_leg_speed']:.2f}, waist {s['max_waist_speed']:.2f}, arms "
                             f"{s['max_arm_speed']:.2f} rad/s")
            else:
                lines.append(f"**Sequence:** {len(kfs)} keyframes · **fails: {self.wb.problem}** (saving refused)")
        self.md.content = "  \n".join(lines)

    def _show_pose(self) -> None:
        self._last = self.checker.frame(self.pose, self.wb.scene, keep=True)
        self._draw(self.pose, self._last)
        self._place_gizmos()
        if self.marker is not None and self.marker.visible != (self.view and not self.app._robot_view):
            self._draw_points()
        self.hands_md.content = self._hands_text()
        self._readout()

    # ── 3D ──
    def _draw(self, pose: wbm.Pose, chk: wbm.FrameCheck) -> None:
        """The model at `pose`, pelvis where the feet put it, soles on the floor grid; the CoM, its floor
        shadow and the support area (green; red when the margin is below WB_MIN_COM_MARGIN)."""
        app = self.app
        if not self.view or app._robot_view:
            return
        names = app.urdf_names
        q_full = np.zeros(len(names))
        app._legs_into(q_full, pose.legs)
        for n, v in zip(wbm.WAIST_NAMES, pose.waist):
            if n in names:
                q_full[names.index(n)] = v
        for s in config.SIDES:
            for n, v in zip(gc.arm_joint_names(s), pose.arms[s]):
                if n in names:
                    q_full[names.index(n)] = v
        app._fingers_into(q_full, pose.hands)
        app.urdf.update_cfg(q_full)
        P, r = chk.fit.pelvis, chk.result
        floor = -config.PELVIS_HEIGHT                       # the grid
        t = P.translation + np.array([0.0, 0.0, floor])
        app.robot_frame.wxyz, app.robot_frame.position = gc.wxyz_of(P), t
        com = P.rotation @ r["com"] + t
        lift = floor + 0.003
        shadow = np.array([com[0], com[1], lift])
        poly = r["poly"] @ P.rotation.T + t
        poly[:, 2] = lift
        ok = chk.margin >= config.WB_MIN_COM_MARGIN
        sc, nodes = app.server.scene, self._nodes
        if "ball" not in nodes:
            nodes["ball"] = sc.add_icosphere("/wb/com/ball", radius=0.025, color=self.COM_COLOR, position=com)
            nodes["shadow"] = sc.add_icosphere("/wb/com/shadow", radius=0.02, color=self.COM_COLOR,
                                               position=shadow, scale=(1.0, 1.0, 0.15))
        nodes["ball"].position, nodes["shadow"].position = com, shadow
        nodes["drop"] = sc.add_line_segments("/wb/com/drop", np.array([[com, shadow]]), self.COM_COLOR, thickness=0.002)
        nodes["support"] = sc.add_line_segments("/wb/com/support", np.stack([poly, np.roll(poly, -1, axis=0)], axis=1),
                                                self.OK_COLOR if ok else self.BAD_COLOR, thickness=0.005)
        nodes["label"] = sc.add_label("/wb/com/label", f"whole-body CoM · {app._margin_words(chk.margin)}",
                                      position=com + np.array([0.0, 0.04, 0.0]), font_screen_scale=0.8)
        app._draw_scene(chk.problem)

    # ── preview ──
    def _on_play(self) -> None:
        if self._playing:
            return
        if not self.wb.keyframes:
            self._say("no keyframes to preview")
            return
        self._stop.clear()
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self) -> None:
        """The compiled frames in real time (50 Hz) from standing, then back to the edited pose."""
        self._playing = True
        with self.app.lock:
            self._set_view(True)
            self._place_gizmos()                         # hidden while playing
            c = self.wb.compiled
        try:
            self._say(f"whole-body preview ({c.total_time:.1f} s, simulation only)")
            t0 = time.perf_counter()
            for i in range(c.n):
                if self._stop.is_set():
                    break
                delay = t0 + i / wbm.RATE - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.1 and i < c.n - 1:
                    continue                                 # behind: skip frames, keep the timing
                p = c.pose(i)
                if i % 5 == 0 or i == c.n - 1:               # 10 Hz is plenty for the page
                    self.app.timeline_server.playhead(i / wbm.RATE, channel=self.TL_CHANNEL)
                fit = self.stance.fit(p.legs)
                r = self.checker.balance.evaluate_tilted(p.arms, p.legs, p.waist, rpy=fit.rpy[:2], hands=p.hands)
                self._draw(p, wbm.FrameCheck(float(r["margin"]), fit.height, None, fit, r))
            self._say("whole-body preview stopped" if self._stop.is_set() else "whole-body preview done")
        finally:
            self._playing = False
            self.app.timeline_server.playhead(None, channel=self.TL_CHANNEL)
            with self.app.lock:
                self._show_pose()

    # ── file ──
    def _file_options(self) -> List[str]:
        return self.wb.saved_names() or ["(no saved whole-body files)"]

    def _refresh_files(self, select: Optional[str] = None) -> None:
        opts = self._file_options()
        self.f_pick.options = opts
        self.f_pick.value = select if select in opts else opts[0]

    def _on_save(self, client) -> None:
        name = self.f_name.value.strip()

        def do_save():
            def save():
                self._say(f"saved {self.wb.save(name)} (simulation only: it cannot be played)")
            self._do(save)
            self._refresh_files(select=name)
        try:
            exists = self.wb.exists(name)
        except StepError as e:
            self._say(str(e))
            return
        if not exists:
            do_save()
            return
        with client.gui.add_modal(f"Overwrite '{name}'?") as modal:
            client.gui.add_markdown(f"**wholebody/{name}.json** already exists. Overwrite it ({len(self.wb.keyframes)} "
                                    f"keyframes, {self.wb.total_time():.1f} s)?")
            yes = client.gui.add_button("Overwrite", color="red")
            no = client.gui.add_button("Cancel")

            @yes.on_click
            def _(_ev):
                modal.close()
                do_save()

            @no.on_click
            def _(_ev):
                modal.close()
                self._say("not saved")

    def _on_load(self) -> None:
        name = self.f_pick.value
        if not name or name.startswith("("):
            raise wbm.WholeBodyError("no saved whole-body file to load")
        warning = self.wb.load(name)
        app = self.app
        # the file's table becomes the editor's (as loading an arm sequence does); the target stays
        scene = self.wb.scene
        if scene.target is None and app.studio.scene.target is not None:
            scene = scene.with_object(app.studio.scene.target)
        app.studio.set_scene(scene)
        app._sync_table_ui()
        app._follow_pelvis_height()
        app._draw_scene()
        app._changed()
        self.wb.set_scene(app.studio.scene)
        self.f_name.value = name
        self.sel = self.wb.keyframes[-1].id if self.wb.keyframes else None
        self._set_pose(self.wb.keyframes[-1].pose)
        msg = f"loaded {name} ({len(self.wb.keyframes)} keyframes, {self.wb.total_time():.1f} s)"
        if self.wb.scene.table is None:
            msg += "; no table in this file: table off"
        self._say(f"{msg}. Warning: {warning}" if warning else msg)

    def _on_delete(self, client) -> None:
        name = self.f_pick.value
        if not name or name.startswith("("):
            self._say("no saved whole-body file to delete")
            return
        with client.gui.add_modal(f"Delete '{name}'?") as modal:
            client.gui.add_markdown(f"Delete **wholebody/{name}.json**?")
            yes = client.gui.add_button("Delete", color="red")
            no = client.gui.add_button("Cancel")

            @yes.on_click
            def _(_ev):
                modal.close()
                with self.app.lock:
                    try:
                        self.wb.delete_saved(name)
                        self._say(f"deleted {name}")
                    except StepError as e:
                        self._say(str(e))
                    except OSError as e:
                        self._say(f"could not delete {name}: {e.strerror or e}")
                    self._refresh_files()

            @no.on_click
            def _(_ev):
                modal.close()
                self._say("not deleted")


if __name__ == "__main__":
    EditorApp().run()
