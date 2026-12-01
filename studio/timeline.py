"""Two-lane timeline (right arm, left arm) of the Motion Studio, without a GUI.

Each lane is a time-ordered list of blocks. A block moves its arm from where the lane left it (the end
of the previous block, or home) to its target: `joint` = min-jerk in joint space to `end_q`, `line` =
straight hand path to `target`. Between blocks the arm holds. The hand ramps linearly from its previous
value to `hand_end` during the block. Blocks of different lanes that overlap run at the same time.

`compile_steps` cuts the time axis at every block start/end of both lanes and turns each slice into a
`sequence.make_step` step, so a timeline plays through the unchanged player (sequence version 1).
Internally every time is an integer sample index at TRAJ_RATE.
"""
import copy
import math
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin

from core import config
from core import g1_core as gc
from core import sequence as sq
from core.errors import StepError  # noqa: F401 (defined there so the robot runner needs no pinocchio)

RATE = config.TRAJ_RATE
MOVE_TOL = 1e-6                     # rad / hand units: below this an old step "does not move"


@dataclass
class Block:
    id: str
    side: str
    name: str
    kind: str                       # "joint" or "line"
    start: float                    # s
    duration: float                 # s
    hand_end: float                 # 0 closed .. 1 open
    end_q: np.ndarray               # (7,) joint target; for a line block, the end of its built path
    target: Optional[pin.SE3] = None
    traj: Optional[np.ndarray] = None   # (n, 7) after build
    thumb_first: bool = False           # the hand turns its thumb first, then bends (core.hands.angles_for)

    @property
    def i0(self) -> int:
        return _idx(self.start)

    @property
    def k(self) -> int:
        """Sample intervals of the block (its trajectory has k + 1 samples)."""
        return _idx(self.duration)

    @property
    def i1(self) -> int:
        return self.i0 + self.k


def _idx(t: float) -> int:
    return int(round(float(t) * RATE))


def _whole_samples(t: float) -> bool:
    x = float(t) * RATE
    return math.isfinite(x) and abs(x - round(x)) <= 1e-6


HOME_DEFAULT_LABEL = "standing pose (default)"


class Timeline:
    def __init__(self, home: Dict[str, np.ndarray], lanes: Optional[Dict[str, List[Block]]] = None):
        self.home = {s: np.array(home[s], dtype=float) for s in config.SIDES}
        self.lanes: Dict[str, List[Block]] = {s: list((lanes or {}).get(s, [])) for s in config.SIDES}
        # where this state came from, for the GUI after undo/redo (carried along by copy/emptied)
        self.source: Optional[str] = None           # sequence file it was loaded from / saved to
        self.home_label: str = HOME_DEFAULT_LABEL   # how home was set
        # set by the editor's Studio: the scene (scene.Scene.key()) this built state was checked against,
        # and the collision found then (None = clear); not carried by copy/emptied (those need a build)
        self.scene_key: Optional[tuple] = None
        self.scene_problem: Optional[str] = None

    def blocks(self) -> List[Block]:
        """All blocks, by start then side."""
        return sorted((b for s in config.SIDES for b in self.lanes[s]), key=lambda b: (b.start, b.side))

    def find(self, block_id: str) -> Block:
        for b in self.blocks():
            if b.id == block_id:
                return b
        raise StepError("no such block")

    def lane_end(self, side: str) -> float:
        return max((b.start + b.duration for b in self.lanes[side]), default=0.0)

    def total_time(self) -> float:
        return max(self.lane_end(s) for s in config.SIDES)

    def copy(self) -> "Timeline":
        """Deep copy; built `traj` arrays are shared (they are never modified in place)."""
        out = self.emptied()
        for s in config.SIDES:
            for b in self.lanes[s]:
                nb = copy.copy(b)
                nb.end_q = np.array(b.end_q, dtype=float)
                nb.target = None if b.target is None else pin.SE3(b.target)
                out.lanes[s].append(nb)
        return out


    def emptied(self) -> "Timeline":
        """Same home and origin, no blocks."""
        out = Timeline(self.home)
        out.source, out.home_label = self.source, self.home_label
        return out


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def snap(t: float) -> float:
    """Onto the TIMELINE_GRID (0.1 s), halves rounded up (0.25 -> 0.3)."""
    g = config.TIMELINE_GRID
    return round(math.floor(float(t) / g + 0.5 + 1e-9) * g, 6)


# ── building ──────────────────────────────────────────────────────────────────────────────────

def build(tl: Timeline, arms, checker) -> Timeline:
    """A built copy of `tl` (every block's `traj` filled, line blocks' `end_q` set), or StepError."""
    out = tl.copy()
    for s in config.SIDES:
        for b in out.lanes[s]:
            for what, t in (("start", b.start), ("duration", b.duration)):
                if not _whole_samples(t):
                    raise StepError(f"'{b.name}': {what} {t:g} s is not a whole sample (1/{RATE} s); "
                                    "the timeline is damaged")
        lane = sorted(out.lanes[s], key=lambda b: b.i0)
        out.lanes[s] = lane
        prev_q, prev_b = out.home[s], None
        for b in lane:
            if b.i0 < 0:
                raise StepError(f"'{b.name}' starts before 0 s")
            if b.k < 1:
                raise StepError(f"'{b.name}': too short ({b.duration:.2f} s)")
            if prev_b is not None and b.i0 < prev_b.i1:
                raise StepError(f"'{prev_b.name}' and '{b.name}' overlap in the {s} lane")
            n = b.k + 1
            if b.kind == "joint":
                traj = gc.joint_traj(prev_q, b.end_q, n)
            elif b.kind == "line":
                if b.target is None:
                    raise StepError(f"'{b.name}': a line block needs a hand target")
                traj = gc.line_traj(arms[s], prev_q, b.target, n)
                if traj is None:
                    raise StepError(f"'{b.name}': the {s} hand's straight line cannot be followed "
                                    "(out of reach or an arm flip); add an intermediate step")
                b.end_q = np.array(traj[-1])
            else:
                raise StepError(f"'{b.name}': unknown kind {b.kind!r}")
            v = gc.max_speed(traj, b.k / RATE)
            if v > config.MAX_JOINT_SPEED:
                raise StepError(f"'{b.name}': too fast ({v:.1f} rad/s, limit {config.MAX_JOINT_SPEED}); "
                                "make it longer")
            b.traj = traj
            prev_q, prev_b = traj[-1], b
    q, h = sample(out)
    hit, frac = checker.check_traj(q, hands=h)            # fingers at each sample's hand value
    if hit:
        n = len(q[config.SIDES[0]])
        i = int(round(frac * (n - 1)))
        active = [f"'{b.name}' {b.side[0].upper()}" for b in out.blocks() if b.i0 <= i <= b.i1]
        where = f" (blocks {', '.join(active)})" if active else ""
        raise StepError(f"collision at {i / RATE:.1f} s: {hit}{where}")
    return out


def sample(tl: Timeline) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Built timeline -> arms {side: (N, 7)} and hands {side: (N,)} at TRAJ_RATE over [0, total_time]."""
    n_all = _idx(tl.total_time()) + 1
    arms, hands = {}, {}
    for s in config.SIDES:
        q = np.empty((n_all, 7))
        h = np.empty(n_all)
        cur_q, cur_h, at = tl.home[s], 1.0, 0
        for b in sorted(tl.lanes[s], key=lambda b: b.i0):
            if b.traj is None:
                raise StepError("the timeline is not built")
            q[at:b.i0] = cur_q
            h[at:b.i0] = cur_h
            q[b.i0:b.i1 + 1] = b.traj
            seg = np.linspace(cur_h, b.hand_end, b.k + 1)
            h[b.i0:b.i1 + 1] = -seg if b.thumb_first else seg       # negative: thumb first (hands.angles_for)
            cur_q, cur_h, at = b.traj[-1], float(b.hand_end), b.i1 + 1
        q[at:] = cur_q
        h[at:] = cur_h
        arms[s], hands[s] = q, h
    return arms, hands


def pose_at(tl: Timeline, t: float) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Arms and hands of a built timeline at time t (clamped to [0, total_time])."""
    q, h = sample(tl)
    i = min(max(_idx(t), 0), len(h[config.SIDES[0]]) - 1)
    return {s: np.array(q[s][i]) for s in config.SIDES}, {s: float(h[s][i]) for s in config.SIDES}


# ── compiling to sequence steps ───────────────────────────────────────────────────────────────

def compile_steps(tl: Timeline) -> List[dict]:
    """Built timeline -> sequence steps, cut at every block start/end of both lanes."""
    q, h = sample(tl)
    blocks = tl.blocks()
    cuts = sorted({0, _idx(tl.total_time())} | {b.i0 for b in blocks} | {b.i1 for b in blocks})
    steps = []
    for a, b in zip(cuts, cuts[1:]):
        active = [blk for blk in blocks if blk.i0 < b and blk.i1 > a]
        sides = {blk.side for blk in active}
        arm = "both" if len(sides) == 2 else (next(iter(sides)) if sides else None)
        what = " + ".join(f"{blk.name} ({blk.side[0].upper()})" for blk in active) or "hold"
        name = f"{a / RATE:.1f}–{b / RATE:.1f} s: {what}"
        steps.append(sq.make_step(name, "joint", (b - a) / RATE,
                                  {s: q[s][a:b + 1] for s in config.SIDES},
                                  {s: abs(float(h[s][a])) for s in config.SIDES},
                                  {s: abs(float(h[s][b])) for s in config.SIDES}, arm=arm,
                                  thumb_first=sorted({blk.side for blk in active if blk.thumb_first})))
    return steps


# ── JSON (the editable source stored in the file) ─────────────────────────────────────────────

def _se3_json(M: pin.SE3) -> dict:
    return {"pos": [float(v) for v in M.translation], "wxyz": [float(v) for v in gc.wxyz_of(M)]}


def to_json(tl: Timeline) -> dict:
    lanes = {}
    for s in config.SIDES:
        lanes[s] = [{"id": b.id, "name": b.name, "kind": b.kind, "start": float(b.start),
                     "duration": float(b.duration), "hand_end": float(b.hand_end),
                     "end_q": [float(v) for v in b.end_q],
                     "target": None if b.target is None else _se3_json(b.target),
                     **({"thumb_first": True} if b.thumb_first else {})}
                    for b in sorted(tl.lanes[s], key=lambda b: b.start)]
    return {"lanes": lanes}


def from_json(d: dict, home) -> Timeline:
    """Unbuilt timeline from `to_json` output."""
    tl = Timeline(home)
    for s in config.SIDES:
        for e in d.get("lanes", {}).get(s, []):
            tg = e.get("target")
            tl.lanes[s].append(Block(
                str(e.get("id") or new_id()), s, e["name"], e["kind"], float(e["start"]),
                float(e["duration"]), float(e["hand_end"]), np.array(e["end_q"], dtype=float),
                None if tg is None else gc.se3_from(tg["pos"], tg["wxyz"]), thumb_first=bool(e.get("thumb_first"))))
    return tl


# ── old files (no timeline) ───────────────────────────────────────────────────────────────────

def from_steps(seq: dict) -> Timeline:
    """Unbuilt timeline from an old sequence's steps, back to back exactly as they played.

    A block for every arm named in the step's `arm` (unset = both) and for any arm whose hand changes;
    a step where nothing moves becomes a still block in both lanes (pauses and trailing holds survive)."""
    tl = Timeline({s: np.array(seq["home"][s], dtype=float) for s in config.SIDES})
    i0 = 0
    for st in seq["steps"]:
        tr = sq.step_arrays(st)
        k = len(tr[config.SIDES[0]]) - 1
        arm = st.get("arm") or "both"
        named = list(config.SIDES) if arm == "both" else [arm]
        hand_moves = [s for s in config.SIDES if abs(st["hand_end"][s] - st["hand_start"][s]) > MOVE_TOL]
        sides = [s for s in config.SIDES if s in named or s in hand_moves]
        still = (not hand_moves and
                 all(np.max(np.abs(tr[s] - tr[s][0])) <= MOVE_TOL for s in config.SIDES))
        if still:
            sides = list(config.SIDES)
        for s in sides:
            target = None
            if st["type"] == "line" and s in named:
                tg = st["target"][s] if arm == "both" else st["target"]
                target = gc.se3_from(tg["pos"], tg["wxyz"])
            kind = "line" if target is not None else "joint"
            tl.lanes[s].append(Block(new_id(), s, st["name"], kind, i0 / RATE, k / RATE,
                                     float(st["hand_end"][s]), np.array(tr[s][-1]), target,
                                     thumb_first=s in st.get("thumb_first", [])))
        i0 += k
    return tl
