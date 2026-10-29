"""Export for grasp: write the current sequence as a recorded approach / carry for the arm server.

The arm server's sequence grasp (humanoid-g1 upper_body/grasp_sequence.py) plays
`<object>_<side>_<role>.json` from `$G1_STACK/assets/grasp_sequences/` (GRASP_SEQUENCE_DIR overrides):
approach -> its own grasp from the approach's end pose -> lift -> carry. side = where the object is,
seen from G1: right = right arm + right hand.

The file is an ordinary sequence (sequence.py) plus `object`, `side`, `role`, `source` (the saved
sequence it came from, null if never saved) and `exported` (ISO time). Nothing is written unless every
check passes; the error lists every problem at once:

- the arm server's run-time check(), same thresholds: version 1, rate > 0, N x 7 trajectories, joint
  limits, speed <= 3 rad/s (frame to frame at `rate`), steps join (<= 0.05 rad), only the side's arm
  moves (other arm <= 0.02 rad from its first frame), an approach ends with that hand >= 0.9 (open),
  metadata matches;
- Motion Studio's own checks: a valid sequence file, speed per step, self-collision of both arms and,
  when the sequence has a table (its "scene"), arms and hands >= SCENE_MARGIN (1 cm) from the table top;
- approach end pose (forward kinematics, pelvis frame, TCP = palm centre): the hand ends in front of
  G1 (x >= APPROACH_MIN_X) and on its side (right: y <= +SIDE_MARGIN, left: y >= -SIDE_MARGIN), so a
  right approach never reaches across to an object on the left and the other way round.
"""
import copy
import datetime
import json
import os
from typing import List, Optional, Tuple

import numpy as np

import config
import sequence as sq

OBJECTS = ("bottle", "chips")
SIDES = ("right", "left")                 # UI order; right = object on G1's right, right arm + hand
ROLES = ("approach", "carry")

# Same values as the arm server's grasp_sequence.py (keep in sync)
MAX_JOINT_SPEED = config.MAX_JOINT_SPEED  # rad/s, 3.0
STILL_ARM_TOL = 0.02                      # rad: the other arm must not move
STEP_JOIN_TOL = 0.05                      # rad: a step starts where the previous one ended
HAND_OPEN_MIN = 0.9                       # an approach ends with the hand at least this open (1 = open)
LIMIT_TOL = 1e-6                          # rad

# Approach end pose (pelvis frame: x forward, y left)
APPROACH_MIN_X = 0.10                     # m: palm centre at least this far in front of the pelvis origin
SIDE_MARGIN = 0.05                        # m: right hand y <= +this, left hand y >= -this


class GraspExportError(ValueError):
    """The sequence cannot be exported; `.problems` lists every reason, `.end_tcp` the hand's end
    position (or None when it could not be computed)."""

    def __init__(self, problems: List[str], end_tcp: Optional[np.ndarray] = None):
        super().__init__("; ".join(problems))
        self.problems = list(problems)
        self.end_tcp = end_tcp


def grasp_dir() -> str:
    """GRASP_SEQUENCE_DIR, else $G1_STACK/assets/grasp_sequences (G1_STACK unset: this app's g1_stack)."""
    env = os.environ.get("GRASP_SEQUENCE_DIR")
    if env:
        return os.path.expanduser(env)
    stack = os.environ.get("G1_STACK") or os.path.normpath(os.path.join(config.HERE, "..", ".."))
    return os.path.join(stack, "assets", "grasp_sequences")


def file_name(obj: str, side: str, role: str) -> str:
    """bottle_right_approach etc. (no extension); ValueError for an unknown object, side or role."""
    if obj not in OBJECTS or side not in SIDES or role not in ROLES:
        raise ValueError(f"unknown grasp sequence {obj}/{side}/{role} "
                         f"(object {'/'.join(OBJECTS)}, side {'/'.join(SIDES)}, role {'/'.join(ROLES)})")
    return f"{obj}_{side}_{role}"


# ── checks ────────────────────────────────────────────────────────────────────────────────────

_ARMS = None
_CHECKER = None


def _default_arms():
    global _ARMS
    if _ARMS is None:
        import g1_core as gc
        _ARMS = gc.G1Arms()
    return _ARMS


def _default_checker():
    global _CHECKER
    if _CHECKER is None:
        import collision
        _CHECKER = collision.CollisionChecker()
    return _CHECKER


def _frames(seq: dict) -> np.ndarray:
    """All frames as (N, 14): left arm 7, then right arm 7 (the arm server's order)."""
    return np.vstack([np.hstack([np.asarray(st["traj"]["left"], float), np.asarray(st["traj"]["right"], float)])
                      for st in seq["steps"]])


def server_problems(seq: dict, obj: str, side: str, role: str, arms=None) -> List[str]:
    """The arm server's check() (grasp_sequence.py), same rules and thresholds. Joint limits come from
    the URDF (the arm server's table holds the same values)."""
    p: List[str] = []
    if seq.get("version") != 1:
        p.append(f"unknown version {seq.get('version')!r} (expected 1)")
    rate = seq.get("rate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or rate <= 0:
        p.append(f"bad rate {rate!r}")
    steps = seq.get("steps")
    if not isinstance(steps, list) or not steps:
        return p + ["no steps"]
    for key, want in (("object", obj), ("side", side), ("role", role)):
        if seq.get(key) not in (None, want):
            p.append(f"exported as {key}={seq.get(key)!r}, needed {want!r}")
    shape = []
    for k, st in enumerate(steps, start=1):
        t = st.get("traj") if isinstance(st, dict) else None
        t = t if isinstance(t, dict) else {}
        for s in config.SIDES:
            try:
                a = np.asarray(t.get(s, []), float)
            except (TypeError, ValueError):
                a = np.zeros(0)
            if a.ndim != 2 or a.shape[1] != 7 or len(a) < 2:
                shape.append(f"step {k}: {s} trajectory is not N x 7")
        if not shape and len(t["left"]) != len(t["right"]):
            shape.append(f"step {k}: left and right trajectories differ in length")
        if shape:
            return p + shape
    if p and any(x.startswith("bad rate") for x in p):
        return p
    q = _frames(seq)
    arms = arms or _default_arms()
    lo = np.hstack([arms["left"].lower, arms["right"].lower])
    hi = np.hstack([arms["left"].upper, arms["right"].upper])
    bad = np.where((q < lo - LIMIT_TOL) | (q > hi + LIMIT_TOL))
    if len(bad[0]):
        p.append(f"{len(set(bad[1]))} joint(s) outside their limits")
    speed = float(np.max(np.abs(np.diff(q, axis=0)))) * float(rate) if len(q) > 1 else 0.0
    if speed > MAX_JOINT_SPEED:
        p.append(f"too fast: {speed:.2f} rad/s > {MAX_JOINT_SPEED} rad/s")
    for a, b in zip(steps, steps[1:]):
        gap = np.max(np.abs(np.hstack([np.asarray(a["traj"][s][-1], float) for s in config.SIDES])
                            - np.hstack([np.asarray(b["traj"][s][0], float) for s in config.SIDES])))
        if gap > STEP_JOIN_TOL:
            p.append(f"steps '{a.get('name')}' and '{b.get('name')}' do not join ({gap:.2f} rad)")
    other_side = "left" if side == "right" else "right"
    other = slice(0, 7) if side == "right" else slice(7, 14)
    drift = float(np.max(np.abs(q[:, other] - q[0, other])))
    if drift > STILL_ARM_TOL:
        p.append(f"the {other_side} arm moves ({drift:.2f} rad): a {side} sequence must move only the {side} arm")
    if role == "approach":
        last = steps[-1].get("hand_end")
        hand = last.get(side, 0.0) if isinstance(last, dict) else 0.0
        hand = float(hand) if isinstance(hand, (int, float)) else 0.0
        if hand < HAND_OPEN_MIN:
            p.append(f"the {side} hand must be open at the end of the approach (is {hand:.2f})")
    return p


def end_tcp(seq: dict, side: str, arms=None) -> np.ndarray:
    """Palm centre (TCP) of the `side` hand at the last frame, metres, pelvis frame."""
    arms = arms or _default_arms()
    return np.asarray(arms[side].fk(seq["steps"][-1]["traj"][side][-1]).translation, dtype=float)


def end_pose_problems(tcp, side: str) -> List[str]:
    """Approach end pose rule: in front of G1 and on the object's side (see module docstring)."""
    x, y, _ = (float(v) for v in tcp)
    p = []
    if x < APPROACH_MIN_X:
        p.append(f"the {side} hand ends {x:.2f} m forward of the pelvis: an approach must end in front of "
                 f"G1 (x >= {APPROACH_MIN_X:.2f} m)")
    if side == "right" and y > SIDE_MARGIN:
        p.append(f"the right hand ends on G1's left (y = {y:+.2f} m): a right approach must end at "
                 f"y <= {SIDE_MARGIN:+.2f} m")
    if side == "left" and y < -SIDE_MARGIN:
        p.append(f"the left hand ends on G1's right (y = {y:+.2f} m): a left approach must end at "
                 f"y >= {-SIDE_MARGIN:+.2f} m")
    return p


def check(seq: dict, obj: str, side: str, role: str, arms=None,
          checker=None) -> Tuple[List[str], Optional[np.ndarray]]:
    """Every reason `seq` cannot be exported as <obj>/<side>/<role> (empty = fine), and the end TCP of
    the `side` hand (None if the sequence is too broken to compute it). `checker`: a
    collision.CollisionChecker (None = a shared default one)."""
    file_name(obj, side, role)
    problems: List[str] = []
    valid = True
    try:
        sq.validate_sequence(seq)
    except sq.SequenceError as e:
        problems.append(f"not a valid sequence: {e}")
        valid = False
    try:
        server = server_problems(seq, obj, side, role, arms)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
        server, valid = [f"malformed sequence ({e})"], False
    problems += [x for x in server if x not in problems]
    if not valid:
        return problems, None
    arms = arms or _default_arms()
    # Motion Studio's checks (per-step speed, both arms' self-collision, the sequence's own scene such as
    # its table); a speed already reported by the server rule is not repeated
    for x in sq.safety_problems(seq, checker if checker is not None else _default_checker()):
        if not ("too fast" in x and any(y.startswith("too fast") for y in server)):
            problems.append(x)
    tcp = end_tcp(seq, side, arms)
    if role == "approach":
        problems += end_pose_problems(tcp, side)
    return problems, tcp


# ── export ────────────────────────────────────────────────────────────────────────────────────

def export_details(seq: dict, obj: str, side: str, role: str, dest_dir: Optional[str] = None,
                   overwrite: bool = False, source: Optional[str] = None, arms=None,
                   checker=None) -> Tuple[str, np.ndarray]:
    """export(), returning (path, end TCP of the side's hand)."""
    name = file_name(obj, side, role)
    out = copy.deepcopy(seq)                                 # the caller's sequence stays as it was
    out.update(object=obj, side=side, role=role, source=source,
               exported=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    directory = dest_dir or grasp_dir()
    path = os.path.join(directory, name + ".json")
    problems, tcp = check(out, obj, side, role, arms, checker)
    if not overwrite and os.path.exists(path):
        problems.append(f"{name}.json already exists in {directory} (tick Overwrite to replace it)")
    if problems:
        raise GraspExportError(problems, tcp)
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, f".{name}.json.tmp")       # same directory: the rename is atomic
    try:
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path, tcp


def export(seq: dict, obj: str, side: str, role: str, dest_dir: Optional[str] = None,
           overwrite: bool = False, source: Optional[str] = None, arms=None, checker=None) -> str:
    """Check `seq` and write it as `<dest_dir>/<obj>_<side>_<role>.json` (default grasp_dir()):
    temporary file, then rename. Raises GraspExportError with every problem (nothing written), also
    when the file exists and `overwrite` is False. `seq` is not changed. Returns the path."""
    return export_details(seq, obj, side, role, dest_dir, overwrite, source, arms, checker)[0]


def describe_tcp(tcp) -> str:
    x, y, z = (float(v) for v in tcp)
    return f"x {x:+.3f}, y {y:+.3f}, z {z:+.3f} m"
