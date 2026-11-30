"""Export for grasp: write the current sequence as a grasp stage for the arm server.

The arm server's sequence grasp (humanoid-g1 upper_body/grasp_sequence.py) reads its stages from
`$G1_STACK/assets/grasp_sequences/` (GRASP_SEQUENCE_DIR overrides). side = where the object is, seen from
the G1: right = right arm + right hand. Roles:

- approach `<object>_<side>_approach` (sequence): from idle to the object, hand open; the arm server then
  grasps on its own from the approach's end pose and lifts;
- carry `<object>_<side>_carry` (POSE, only the last frame counts): where the arm holds the object;
- serve `<object>_<side>_serve` (POSE): where the arm hands the object over;
- home `<side>_home` (sequence, no object): back to the arm server's idle pose from any stage (the arm
  server blends into its first frame).

The file is an ordinary sequence (sequence.py) plus `object` (null for home), `side`, `role`, `source`
(the saved sequence it came from, null if never saved) and `exported` (ISO time). Nothing is written
unless every check passes; the error lists every problem at once:

- the arm server's run-time check(), same thresholds: version 1, rate > 0, N x 7 trajectories, joint
  limits, speed <= 3 rad/s (frame to frame at `rate`), steps join (<= 0.05 rad), only the side's arm
  moves (other arm <= 0.02 rad from its first frame), an approach ends with that hand >= 0.9 (open),
  metadata matches;
- Motion Studio's own checks: a valid sequence file, speed per step, self-collision of both arms and,
  when the sequence has a table (its "scene"), arms and hands >= SCENE_MARGIN (1 cm) from the table top;
- per role: an approach starts within START_TOL of the arm server's idle pose (config.ARM_SERVER_IDLE;
  the arm server refuses farther); a home ends at idle (the side's arm within HOME_END_TOL); approach,
  carry and serve END in front of the G1 (palm centre x >= APPROACH_MIN_X, pelvis frame, forward
  kinematics) and on its side (right: y <= +SIDE_MARGIN, left: y >= -SIDE_MARGIN), so a right arm never
  reaches across to the left and the other way round;
- stage paths: the arm server has no collision model and moves between stages with a joint-space move,
  so the moves this file takes part in are checked here (body, and each file's table): carry end ->
  serve end (same object), serve / carry / approach end -> home start (any object), all on the same side.
  The other end is read from the export folder; a stage not exported yet is reported "not checked".
"""
import copy
import datetime
import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from core import config
from core import sequence as sq

OBJECTS = ("bottle", "chips")
SIDES = ("right", "left")                 # UI order; right = object on the G1's right, right arm + hand
ROLES = ("approach", "carry", "serve", "home")
POSE_ROLES = ("carry", "serve")           # only the last frame counts
END_RULE_ROLES = ("approach", "carry", "serve")   # end in front of the G1, on the object's side

# Same values as the arm server's grasp_sequence.py (keep in sync)
MAX_JOINT_SPEED = config.MAX_JOINT_SPEED  # rad/s, 3.0
STILL_ARM_TOL = 0.02                      # rad: the other arm must not move
STEP_JOIN_TOL = 0.05                      # rad: a step starts where the previous one ended
HAND_OPEN_MIN = 0.9                       # an approach ends with the hand at least this open (1 = open)
LIMIT_TOL = 1e-6                          # rad
START_TOL = 0.35                          # rad: the arm server refuses a sequence that starts farther
                                          # than this from the arms (an approach is played from idle)
HOME_END_TOL = 0.05                       # rad: a home ends at the arm server's idle pose (the side's arm)

# Stage paths: the arm server's moves between stages (from the end of the first to the end of a pose /
# the start of home), checked as a straight line in joint space (its easing changes timing, not the path)
STAGE_PATHS = (("carry", "serve"), ("serve", "home"), ("carry", "home"), ("approach", "home"))
PATH_STEP = 0.02                          # rad, largest joint change between checked samples

# Approach end pose (pelvis frame: x forward, y left)
APPROACH_MIN_X = 0.10                     # m: palm centre at least this far in front of the pelvis origin
SIDE_MARGIN = 0.05                        # m: right hand y <= +this, left hand y >= -this


class GraspExportError(ValueError):
    """The sequence cannot be exported; `.problems` lists every reason, `.end_tcp` the hand's end
    position (or None when it could not be computed), `.not_checked` the stage paths that could not be
    checked (other end not exported yet)."""

    def __init__(self, problems: List[str], end_tcp: Optional[np.ndarray] = None,
                 not_checked: Optional[List[str]] = None):
        super().__init__("; ".join(problems))
        self.problems = list(problems)
        self.end_tcp = end_tcp
        self.not_checked = list(not_checked or [])


@dataclass
class ExportResult:
    """A written export: its path, the side's hand at the end (TCP, pelvis frame), the stage paths
    checked and clear (e.g. "bottle carry -> serve") and those not checked, with the reason."""
    path: str
    tcp: np.ndarray
    checked: List[str] = field(default_factory=list)
    not_checked: List[str] = field(default_factory=list)


def grasp_dir() -> str:
    """GRASP_SEQUENCE_DIR, else $G1_STACK/assets/grasp_sequences. GraspExportError when neither is set."""
    env = os.environ.get("GRASP_SEQUENCE_DIR", "").strip()
    if env:
        return os.path.expanduser(env)
    stack = os.environ.get("G1_STACK", "").strip()
    if not stack:
        raise GraspExportError(["no grasp folder: set G1_STACK (source g1_stack/env.sh) or GRASP_SEQUENCE_DIR"])
    return os.path.join(stack, "assets", "grasp_sequences")


def file_name(obj: Optional[str], side: str, role: str) -> str:
    """bottle_right_approach, right_home etc. (no extension); ValueError for an unknown object, side or
    role. A home has no object: `obj` is ignored."""
    if role == "home" and side in SIDES:
        return f"{side}_home"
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
        from core import g1_core as gc
        _ARMS = gc.G1Arms()
    return _ARMS


def _default_checker():
    global _CHECKER
    if _CHECKER is None:
        from core import collision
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


def end_pose_problems(tcp, side: str, role: str = "approach") -> List[str]:
    """End pose rule of an approach, carry or serve: in front of the G1 and on the object's side (see
    module docstring)."""
    x, y, _ = (float(v) for v in tcp)
    a = "an" if role[0] in "aeiou" else "a"
    p = []
    if x < APPROACH_MIN_X:
        p.append(f"the {side} hand ends {x:.2f} m forward of the pelvis: {a} {role} must end in front of "
                 f"the G1 (x >= {APPROACH_MIN_X:.2f} m)")
    if side == "right" and y > SIDE_MARGIN:
        p.append(f"the right hand ends on the G1's left (y = {y:+.2f} m): a right {role} must end at "
                 f"y <= {SIDE_MARGIN:+.2f} m")
    if side == "left" and y < -SIDE_MARGIN:
        p.append(f"the left hand ends on the G1's right (y = {y:+.2f} m): a left {role} must end at "
                 f"y >= {-SIDE_MARGIN:+.2f} m")
    return p


def _idle14() -> np.ndarray:
    return np.hstack([config.ARM_SERVER_IDLE[s] for s in config.SIDES])


def role_problems(seq: dict, side: str, role: str) -> List[str]:
    """Where an approach starts and a home ends, relative to the arm server's idle pose."""
    q = _frames(seq)
    p = []
    if role == "approach":
        off = float(np.max(np.abs(q[0] - _idle14())))
        if off > START_TOL:
            p.append(f"the approach starts {off:.2f} rad from the arm server's idle pose: an approach must "
                     f"start near idle (max {START_TOL} rad, the arm server refuses farther)")
    if role == "home":
        arm = slice(0, 7) if side == "left" else slice(7, 14)
        off = float(np.max(np.abs(q[-1, arm] - np.asarray(config.ARM_SERVER_IDLE[side], float))))
        if off > HOME_END_TOL:
            p.append(f"the {side} arm ends {off:.2f} rad from the arm server's idle pose: a home must end "
                     f"at idle (max {HOME_END_TOL} rad)")
    return p


def check(seq: dict, obj: Optional[str], side: str, role: str, arms=None,
          checker=None) -> Tuple[List[str], Optional[np.ndarray]]:
    """Every reason `seq` cannot be exported as <obj>/<side>/<role> (empty = fine), and the end TCP of
    the `side` hand (None if the sequence is too broken to compute it). `checker`: a
    collision.CollisionChecker (None = a shared default one)."""
    file_name(obj, side, role)
    obj = None if role == "home" else obj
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
    problems += role_problems(seq, side, role)
    tcp = end_tcp(seq, side, arms)
    if role in END_RULE_ROLES:
        problems += end_pose_problems(tcp, side, role)
    return problems, tcp


# ── stage paths ───────────────────────────────────────────────────────────────────────────────

def _stage(obj: Optional[str], role: str) -> Tuple[Optional[str], str]:
    return (None, role) if role == "home" else (obj, role)


def _stage_pose(seq: dict, role: str) -> np.ndarray:
    """Where a move from or to this stage starts or ends (14 joints): a home's first frame, else the
    last frame (the end of an approach, the carry or serve pose)."""
    q = _frames(seq)
    return q[0] if role == "home" else q[-1]


def joint_path(qa, qb, step: float = PATH_STEP) -> dict:
    """Straight joint-space move from qa to qb (14 joints, left then right) as {side: (n, 7)}, sampled
    so no joint changes more than `step` between samples (ends included)."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / step)) + 1)
    q = np.linspace(qa, qb, n)
    return {"left": q[:, :7], "right": q[:, 7:]}


def _scenes(*seqs) -> list:
    """The scenes to check a move against: each file's own table (once if equal); none = body only."""
    from core import scene as scn
    out, keys = [], set()
    for s in seqs:
        sc = scn.from_sequence(s)
        if sc.obstacles() and sc.key() not in keys:
            keys.add(sc.key())
            out.append(sc)
    return out or [scn.Scene()]


def path_problems(seq: dict, obj: Optional[str], side: str, role: str, directory: str,
                  checker=None) -> Tuple[List[str], List[str], List[str]]:
    """Check the arm server's stage-to-stage moves that `seq` (exported as obj/side/role) takes part in,
    with the other end read from `directory`. Returns (problems, checked and clear, not checked), each
    line starting with the move, e.g. "bottle carry -> serve: right hand 0.6 cm from the table top
    (min 1 cm) at 40%"."""
    checker = checker if checker is not None else _default_checker()
    mine = _stage(obj, role)
    problems, clear, unchecked = [], [], []
    for o in OBJECTS:
        for a, b in STAGE_PATHS:
            ends = (_stage(o, a), _stage(o, b))
            if mine not in ends:
                continue
            label = f"{o} {a} -> {b}"
            seqs = []
            for st_obj, st_role in ends:
                if (st_obj, st_role) == mine:
                    seqs.append(seq)
                    continue
                name = file_name(st_obj, side, st_role) + ".json"
                path = os.path.join(directory, name)
                if not os.path.exists(path):
                    unchecked.append(f"{label} ({name} not exported yet)")
                    break
                try:
                    other = sq.load(path)
                    _stage_pose(other, st_role)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
                    unchecked.append(f"{label} ({name} unreadable: {e})")
                    break
                seqs.append(other)
            if len(seqs) < 2:
                continue
            traj = joint_path(_stage_pose(seqs[0], a), _stage_pose(seqs[1], b))
            try:
                scenes = _scenes(*seqs)
            except ValueError as e:
                unchecked.append(f"{label} (bad scene: {e})")
                continue
            for sc in scenes:
                with checker.using_scene(sc):
                    hit, frac = checker.check_traj(traj)
                if hit:
                    problems.append(f"{label}: {hit} at {frac:.0%}")
                    break
            else:
                clear.append(label)
    return problems, clear, unchecked


# ── export ────────────────────────────────────────────────────────────────────────────────────

def export_result(seq: dict, obj: Optional[str], side: str, role: str, dest_dir: Optional[str] = None,
                  overwrite: bool = False, source: Optional[str] = None, arms=None,
                  checker=None) -> ExportResult:
    """export(), returning the path, the side's hand at the end and the stage paths checked / not
    checked (ExportResult)."""
    name = file_name(obj, side, role)
    obj = None if role == "home" else obj
    out = copy.deepcopy(seq)                                 # the caller's sequence stays as it was
    out.update(object=obj, side=side, role=role, source=source,
               exported=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    directory = dest_dir or grasp_dir()
    path = os.path.join(directory, name + ".json")
    problems, tcp = check(out, obj, side, role, arms, checker)
    clear: List[str] = []
    unchecked: List[str] = []
    if tcp is not None:                                      # frames readable: check the stage paths
        pp, clear, unchecked = path_problems(out, obj, side, role, directory, checker)
        problems += pp
    if not overwrite and os.path.exists(path):
        problems.append(f"{name}.json already exists in {directory} (tick Overwrite to replace it)")
    if problems:
        raise GraspExportError(problems, tcp, unchecked)
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, f".{name}.json.tmp")       # same directory: the rename is atomic
    try:
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return ExportResult(path, tcp, clear, unchecked)


def export_details(seq: dict, obj: Optional[str], side: str, role: str, dest_dir: Optional[str] = None,
                   overwrite: bool = False, source: Optional[str] = None, arms=None,
                   checker=None) -> Tuple[str, np.ndarray]:
    """export(), returning (path, end TCP of the side's hand)."""
    r = export_result(seq, obj, side, role, dest_dir, overwrite, source, arms, checker)
    return r.path, r.tcp


def export(seq: dict, obj: Optional[str], side: str, role: str, dest_dir: Optional[str] = None,
           overwrite: bool = False, source: Optional[str] = None, arms=None, checker=None) -> str:
    """Check `seq` and write it as `<dest_dir>/<file_name()>.json` (default grasp_dir()):
    temporary file, then rename. Raises GraspExportError with every problem (nothing written), also
    when the file exists and `overwrite` is False. `seq` is not changed. Returns the path."""
    return export_details(seq, obj, side, role, dest_dir, overwrite, source, arms, checker)[0]


def describe_tcp(tcp) -> str:
    x, y, z = (float(v) for v in tcp)
    return f"x {x:+.3f}, y {y:+.3f}, z {z:+.3f} m"
