"""Sequence files: dense joint trajectories, the only link between the editor and the player.

One JSON file per sequence in sequences/. Radians, seconds, metres (pelvis frame). Each step's first
sample equals the previous step's last (1e-4 rad); both arms have the same sample count per step.
Optional top-level keys: `timeline` (the editor's editable source) and `scene` (objects around the G1,
e.g. the table; scene.py). Files without them still load. A file with a `kind` (the Whole body tab's
wholebody/*.json has kind "wholebody") is refused: those are never played.
"""
import datetime
import functools
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np

from core import config
from core import scene as scn

VERSION = 1
CONTINUITY_TOL = 1e-4
DECIMALS = 5


class SequenceError(ValueError):
    """A sequence file is malformed; the message says where and why, in plain words."""


def _r(x):
    return [round(float(v), DECIMALS) for v in x]


def make_step(name: str, kind: str, duration: float, traj: Dict[str, np.ndarray],
              hand_start: Dict[str, float], hand_end: Dict[str, float],
              arm: Optional[str] = None, target: Optional[dict] = None, thumb_first=None) -> dict:
    step = {
        "name": name,
        "type": kind,
        "duration": round(float(duration), 3),
        "hand_start": {s: float(hand_start[s]) for s in config.SIDES},
        "hand_end": {s: float(hand_end[s]) for s in config.SIDES},
        "traj": {s: [_r(q) for q in np.asarray(traj[s])] for s in config.SIDES},
    }
    if arm is not None:
        step["arm"] = arm                       # "left", "right" or "both" (arms that move)
    if thumb_first:
        step["thumb_first"] = [s for s in config.SIDES if s in thumb_first]   # these hands: thumb first, then bend
    if kind == "line":
        if arm == "both":
            step["target"] = {s: {"pos": _r(target[s]["pos"]), "wxyz": _r(target[s]["wxyz"])} for s in config.SIDES}
        else:
            step["target"] = {"pos": _r(target["pos"]), "wxyz": _r(target["wxyz"])}
    return step


def new_sequence(home: Dict[str, List[float]], steps: List[dict]) -> dict:
    return {
        "version": VERSION,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "rate": config.TRAJ_RATE,
        "tcp_offset": list(config.TCP_OFFSET),
        "home": {s: _r(home[s]) for s in config.SIDES},
        "steps": steps,
    }


def save(seq: dict, path: str) -> None:
    validate_sequence(seq)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(seq, f, indent=1)
    os.replace(tmp, path)


def load(path: str) -> dict:
    return validate_sequence(path)


def _vec7(v, where: str) -> np.ndarray:
    if not isinstance(v, (list, tuple)) or len(v) != 7:
        raise SequenceError(f"{where}: expected 7 joint values, got {v!r:.60}")
    a = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(a)):
        raise SequenceError(f"{where}: contains a non-finite value")
    return a


def _check_timeline_shape(tl) -> None:
    """The editable source (editor timeline): only its shape is checked; the steps are what plays."""
    lanes = tl.get("lanes") if isinstance(tl, dict) else None
    if not isinstance(lanes, dict) or not all(isinstance(lanes.get(s), list) for s in config.SIDES):
        raise SequenceError("timeline must be {lanes: {right: [...], left: [...]}}")
    for s in config.SIDES:
        if not all(isinstance(b, dict) for b in lanes[s]):
            raise SequenceError(f"timeline.lanes.{s}: every block must be an object")


def validate_sequence(src) -> dict:
    """Validate a sequence (path or dict) and return it as a dict. Raises SequenceError."""
    if isinstance(src, str):
        try:
            with open(src) as f:
                seq = json.load(f)
        except FileNotFoundError:
            raise SequenceError(f"file not found: {src}")
        except json.JSONDecodeError as e:
            raise SequenceError(f"{os.path.basename(src)} is not valid JSON ({e})")
    else:
        seq = src
    if not isinstance(seq, dict):
        raise SequenceError("a sequence must be a JSON object")
    if "kind" in seq:                     # arm sequences have no kind; whole-body files are never played
        raise SequenceError(f"not an arm sequence (kind {seq.get('kind')!r}): a whole-body file is simulation "
                            "only and cannot be played" if seq.get("kind") == "wholebody"
                            else f"not an arm sequence (kind {seq.get('kind')!r})")
    if seq.get("version") != VERSION:
        raise SequenceError(f"unsupported version {seq.get('version')!r} (expected {VERSION})")
    rate = seq.get("rate")
    if not isinstance(rate, (int, float)) or rate <= 0:
        raise SequenceError(f"rate must be a positive number, got {rate!r}")
    tcp = seq.get("tcp_offset")
    if not isinstance(tcp, list) or len(tcp) != 3:
        raise SequenceError("tcp_offset must be [x, y, z]")
    home = seq.get("home")
    if not isinstance(home, dict):
        raise SequenceError("home must have left and right")
    for s in config.SIDES:
        _vec7(home.get(s), f"home.{s}")
    if "timeline" in seq:
        _check_timeline_shape(seq["timeline"])
    if "scene" in seq:
        try:
            scn.Scene.validate_json(seq["scene"])
        except ValueError as e:
            raise SequenceError(str(e))
    steps = seq.get("steps")
    if not isinstance(steps, list) or not steps:
        raise SequenceError("the sequence has no steps")

    prev_last = None
    for i, st in enumerate(steps, start=1):
        where = f"step {i} ({st.get('name', '?') if isinstance(st, dict) else '?'})"
        if not isinstance(st, dict):
            raise SequenceError(f"{where}: must be an object")
        if not isinstance(st.get("name"), str) or not st["name"].strip():
            raise SequenceError(f"{where}: missing name")
        if st.get("type") not in ("joint", "line"):
            raise SequenceError(f"{where}: type must be 'joint' or 'line', got {st.get('type')!r}")
        dur = st.get("duration")
        if not isinstance(dur, (int, float)) or not math.isfinite(dur) or dur <= 0:
            raise SequenceError(f"{where}: duration must be > 0 s, got {dur!r}")
        if st.get("arm") is not None and st["arm"] not in config.SIDES + ("both",):
            raise SequenceError(f"{where}: arm must be 'left', 'right' or 'both'")
        if st["type"] == "line":
            if st.get("arm") not in config.SIDES + ("both",):
                raise SequenceError(f"{where}: a line step needs arm 'left', 'right' or 'both'")

            def _ok(t):
                return isinstance(t, dict) and len(t.get("pos", [])) == 3 and len(t.get("wxyz", [])) == 4
            tg = st.get("target")
            good = (all(_ok(tg.get(s)) for s in config.SIDES) if st["arm"] == "both" and isinstance(tg, dict)
                    else _ok(tg))
            if not good:
                raise SequenceError(f"{where}: a line step needs target {{pos: [x,y,z], wxyz: [w,x,y,z]}}"
                                    + (" for each hand" if st["arm"] == "both" else ""))
        for key in ("hand_start", "hand_end"):
            h = st.get(key)
            if not isinstance(h, dict):
                raise SequenceError(f"{where}: missing {key}")
            for s in config.SIDES:
                v = h.get(s)
                if not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                    raise SequenceError(f"{where}: {key}.{s} must be between 0 (closed) and 1 (open)")
        tf = st.get("thumb_first", [])
        if not isinstance(tf, list) or any(s not in config.SIDES for s in tf):
            raise SequenceError(f"{where}: thumb_first must be a list of 'left' / 'right'")
        traj = st.get("traj")
        if not isinstance(traj, dict):
            raise SequenceError(f"{where}: missing traj")
        lens = set()
        for s in config.SIDES:
            t = traj.get(s)
            if not isinstance(t, list) or len(t) < 2:
                raise SequenceError(f"{where}: traj.{s} needs at least 2 samples")
            for k, q in enumerate(t):
                _vec7(q, f"{where} traj.{s}[{k}]")
            lens.add(len(t))
        if len(lens) != 1:
            raise SequenceError(f"{where}: left and right have different sample counts {sorted(lens)}")
        first = np.array([traj[s][0] for s in config.SIDES])
        if prev_last is not None and np.max(np.abs(first - prev_last)) > CONTINUITY_TOL:
            raise SequenceError(f"{where}: does not start where the previous step ended "
                                f"(off by {np.degrees(np.max(np.abs(first - prev_last))):.2f} deg)")
        prev_last = np.array([traj[s][-1] for s in config.SIDES])
    return seq


def step_arrays(step: dict) -> Dict[str, np.ndarray]:
    return {s: np.asarray(step["traj"][s], dtype=float) for s in config.SIDES}


@functools.lru_cache(maxsize=1)
def arm_limits() -> Dict[str, tuple]:
    """{side: (lower (7,), upper (7,))} joint limits from the URDF (G1Arms' lower/upper), loaded once."""
    from core import g1_core as gc
    arms = gc.G1Arms()
    return {s: (arms[s].lower.copy(), arms[s].upper.copy()) for s in config.SIDES}


def limit_problems(seq: dict, tol: float = config.JOINT_LIMIT_TOL) -> List[str]:
    """Samples outside the URDF joint limits (more than `tol` rad), one line per step, arm and joint."""
    limits = arm_limits()
    problems = []
    for i, st in enumerate(seq["steps"], start=1):
        arrs = step_arrays(st)
        for s in config.SIDES:
            lo, hi = limits[s]
            bad = (arrs[s] < lo - tol) | (arrs[s] > hi + tol)
            for j in np.flatnonzero(bad.any(axis=0)):
                k = int(np.flatnonzero(bad[:, j])[0])
                problems.append(
                    f"step {i} ({st['name']}): {s} {config.ARM_JOINT_SUFFIXES[j]} at "
                    f"{np.degrees(arrs[s][k, j]):.1f} deg (sample {k}) is outside its joint limits "
                    f"[{np.degrees(lo[j]):.1f}, {np.degrees(hi[j]):.1f}] deg")
    return problems


def safety_problems(seq: dict, checker=None, max_speed: float = config.MAX_JOINT_SPEED) -> List[str]:
    """Joint limits (URDF), speed (and, with a CollisionChecker, self-collision and the sequence's own scene, e.g. its table)
    problems of every step, in plain words. The checker's scene is restored afterwards."""
    from core.g1_core import max_speed as peak
    if checker is not None:
        try:
            scene = scn.from_sequence(seq)
        except ValueError as e:
            return [str(e)]
        with checker.using_scene(scene):
            return _step_problems(seq, checker, max_speed, peak)
    return _step_problems(seq, None, max_speed, peak)


def step_hands(st: dict, n: int) -> Dict[str, np.ndarray]:
    """The hand values over a step's n samples, as the player sends them: linear from hand_start to hand_end, negative
    for the hands in the step's thumb_first (core.hands.angles_for: thumb first, then bend)."""
    out = {}
    for s in config.SIDES:
        h = np.linspace(st.get("hand_start", {}).get(s, 1.0), st.get("hand_end", {}).get(s, 1.0), n)
        out[s] = -h if s in st.get("thumb_first", []) else h
    return out


def _step_problems(seq, checker, max_speed, peak) -> List[str]:
    problems = limit_problems(seq)
    for i, st in enumerate(seq["steps"], start=1):
        arrs = step_arrays(st)
        v = max(peak(arrs[s], st["duration"]) for s in config.SIDES)
        if v > max_speed:
            problems.append(f"step {i} ({st['name']}): too fast, {v:.2f} rad/s (limit {max_speed})")
        if checker is not None:
            n = len(arrs[config.SIDES[0]])               # the hand moves linearly over the step (as the player)
            hands = step_hands(st, n)
            hit, frac = checker.check_traj(arrs, hands=hands)
            if hit:
                problems.append(f"step {i} ({st['name']}): collision at {frac:.0%} of step: {hit}")
    return problems
