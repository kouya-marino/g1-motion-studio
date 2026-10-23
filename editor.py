"""G1 Upper-Body Motion Studio — editor (viser web GUI on :8080).

Design, preview and save upper-body sequences. It never imports the Unitree SDK and never moves the
robot: it only writes sequences/*.json, which player.py replays.

    python editor.py            # then open http://<robot>:8080

`Studio` holds the sequence logic (no GUI, unit-tested); `EditorApp` is the viser front end.
Each step keeps its *intent* (end pose, or arm + target for a line step, duration, hands) and the
dense trajectories are rebuilt from the intents, so reordering or editing never breaks continuity.
"""
import copy
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin

import balance
import collision
import config
import g1_core as gc
import sequence as sq

SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
APPROACH_DIRS = ("front", "above", "side")


class StepError(ValueError):
    """A step cannot be built; the message is shown to the user as is."""


@dataclass
class Intent:
    name: str
    kind: str                                   # "joint" or "line"
    duration: float
    end: Dict[str, np.ndarray]                  # joint step: end pose (used for the arms that move)
    hand_end: Dict[str, float]
    arm: Optional[str] = None                   # arms that move: "left", "right" or "both" (None = both)
    target: Optional[object] = None             # line step: pin.SE3 (one arm) or {side: pin.SE3} (both)
    built: dict = field(default_factory=dict)   # sequence.make_step() output


ARM_CHOICES = ("both", "right", "left")


def arms_of(arm: Optional[str]) -> List[str]:
    """Sides that move for an arm choice ("both"/None = both)."""
    return list(config.SIDES) if arm in (None, "both") else [arm]


def targets_of(it: "Intent") -> Dict[str, pin.SE3]:
    """Line-step targets as {side: SE3}."""
    return dict(it.target) if isinstance(it.target, dict) else {it.arm: it.target}


def _copy_q(q):
    return {s: np.array(q[s], dtype=float) for s in config.SIDES}


class Studio:
    """Sequence building without a GUI: steps, checks, pick helper, load/save."""

    def __init__(self, arms: Optional[gc.G1Arms] = None, checker=None):
        self.arms = arms or gc.G1Arms()
        self.cc = checker or collision.CollisionChecker()
        self.home = {s: np.array(config.HOME[s], dtype=float) for s in config.SIDES}
        self.intents: List[Intent] = []

    # ── poses ──
    def end_pose(self, upto: Optional[int] = None):
        steps = self.intents if upto is None else self.intents[:upto]
        if not steps:
            return _copy_q(self.home), {s: 1.0 for s in config.SIDES}
        last = steps[-1].built
        return ({s: np.array(last["traj"][s][-1]) for s in config.SIDES}, dict(last["hand_end"]))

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

    # ── building ──
    def _build(self, it: Intent, start: Dict[str, np.ndarray], hand_start: Dict[str, float]) -> dict:
        n = gc.n_samples(it.duration)
        moving = arms_of(it.arm)
        if it.kind == "joint":
            # arms that do not move in this step hold wherever the previous step left them
            traj = {s: gc.joint_traj(start[s], it.end[s] if s in moving else start[s], n) for s in config.SIDES}
        else:
            traj = {s: np.tile(start[s], (n, 1)) for s in config.SIDES}
            for s, tg in targets_of(it).items():
                line = gc.line_traj(self.arms[s], start[s], tg, n)
                if line is None:
                    raise StepError(f"'{it.name}': the {s} hand's straight line cannot be followed "
                                    "(out of reach or an arm flip); add an intermediate step")
                traj[s] = line
        v = max(gc.max_speed(traj[s], it.duration) for s in config.SIDES)
        if v > config.MAX_JOINT_SPEED:
            raise StepError(f"'{it.name}': too fast ({v:.1f} rad/s, limit {config.MAX_JOINT_SPEED}); "
                            "make it longer")
        hit, frac = self.cc.check_traj(traj)
        if hit:
            raise StepError(f"'{it.name}': collision at {frac:.0%} of step: {hit}")
        target = None
        if it.kind == "line":
            tg = {s: {"pos": t.translation.tolist(), "wxyz": gc.wxyz_of(t)} for s, t in targets_of(it).items()}
            target = tg if it.arm == "both" else tg[it.arm]
        step = sq.make_step(it.name, it.kind, it.duration, traj, hand_start, it.hand_end,
                            arm=it.arm, target=target)
        if it.kind == "line":
            it.end = {s: np.array(traj[s][-1]) for s in config.SIDES}
        return step

    def rebuild(self, intents: List[Intent]) -> List[Intent]:
        """Build every step from home; raises StepError (nothing changed) on the first failure."""
        out = []
        q, hands = _copy_q(self.home), {s: 1.0 for s in config.SIDES}
        for it in intents:
            it = copy.copy(it)
            it.built = self._build(it, q, hands)
            q = {s: np.array(it.built["traj"][s][-1]) for s in config.SIDES}
            hands = dict(it.hand_end)
            out.append(it)
        return out

    def _commit(self, intents: List[Intent]) -> None:
        self.intents = self.rebuild(intents)

    def add_joint_step(self, name: str, q_end, hands_end, duration: float, arm: str = "both") -> None:
        """Joint step to q_end for the chosen arm(s); the other arm holds."""
        self._commit(self.intents + [Intent(name, "joint", duration, _copy_q(q_end), dict(hands_end), arm)])

    def add_line_step(self, name: str, arm: str, target, hands_end, duration: float) -> None:
        """Straight hand path(s): arm "left"/"right" with an SE3, or "both" with {side: SE3}."""
        if arm == "both" and not (isinstance(target, dict) and set(target) == set(config.SIDES)):
            raise StepError("a two-hand line step needs a target for each hand")
        q_prev, _ = self.end_pose()
        self._commit(self.intents + [Intent(name, "line", duration, q_prev, dict(hands_end), arm, target)])

    def merge_with_next(self, index: int) -> None:
        """Join step `index` and the next one into ONE step where both arms move at once.

        Only for two steps of the same kind that move different arms (e.g. right, then left).
        Duration = the longer one; each hand's end state comes from the step that moved that arm.
        All or nothing (the merged motion is rebuilt and re-checked)."""
        if not 0 <= index < len(self.intents) - 1:
            raise StepError("select a step that has a next step to merge with")
        a, b = self.intents[index], self.intents[index + 1]
        if a.kind != b.kind:
            raise StepError(f"cannot merge a {a.kind} step with a {b.kind} step")
        arms_a, arms_b = set(arms_of(a.arm)), set(arms_of(b.arm))
        if arms_a & arms_b:
            raise StepError(f"'{a.name}' and '{b.name}' both move the {'/'.join(sorted(arms_a & arms_b))} "
                            "arm; only steps of different arms can be merged")
        hand_end = {s: (a if s in arms_a else b).hand_end[s] for s in config.SIDES}
        name = f"{a.name} + {b.name}"
        dur = max(a.duration, b.duration)
        if a.kind == "joint":
            end = {s: np.array((a if s in arms_a else b).end[s]) for s in config.SIDES}
            merged = Intent(name, "joint", dur, end, hand_end, "both")
        else:
            targets = dict(targets_of(a), **targets_of(b))
            merged = Intent(name, "line", dur, _copy_q(a.end), hand_end, "both", targets)
        self._commit(self.intents[:index] + [merged] + self.intents[index + 2:])

    def set_arm(self, index: int, arm: str) -> None:
        """Which arm(s) a JOINT step moves (the others hold); line steps keep their arms."""
        if not 0 <= index < len(self.intents):
            raise StepError("no such step")
        if arm not in ARM_CHOICES:
            raise StepError(f"arm must be one of {ARM_CHOICES}")
        if self.intents[index].kind != "joint":
            raise StepError("a line step's arms are fixed by its targets; re-add it to change them")
        new = list(self.intents)
        new[index] = copy.copy(new[index])
        new[index].arm = arm
        self._commit(new)

    PICK_TIME_SCALES = (1.0, 1.5, 2.0)

    @staticmethod
    def _approach_offset(arm: str, approach: str, dist: float) -> np.ndarray:
        """Pre-grasp position relative to the object: the hand comes in along the approach."""
        if approach == "front":
            return np.array([-dist, 0.0, 0.0])
        if approach == "above":
            return np.array([0.0, 0.0, dist])
        return np.array([0.0, -dist if arm == "right" else dist, 0.0])

    def add_pick(self, arm: str, obj_xyz, rotation: np.ndarray, approach: str = "front",
                 approach_dist: float = 0.10, lift: float = 0.08) -> None:
        """Pre-grasp (joint 1.5 s, hand opens), approach (line 2.0 s), grasp (1.0 s, hand closes),
        lift (line 1.0 s; left out when lift <= 0). Hand orientation = `rotation`. All or nothing."""
        if approach not in APPROACH_DIRS:
            raise StepError(f"approach must be one of {APPROACH_DIRS}")
        obj = np.asarray(obj_xyz, dtype=float)
        offset = self._approach_offset(arm, approach, approach_dist)
        q_prev, hands_prev = self.end_pose()
        pre = pin.SE3(rotation, obj + offset)
        q_pre_arm, ok = self.solve_anywhere(arm, pre, q_prev[arm])
        if not ok:
            raise StepError("pick: the pre-grasp pose is out of reach")
        q_pre = _copy_q(q_prev)
        q_pre[arm] = q_pre_arm
        opened = dict(hands_prev, **{arm: 1.0})
        closed = dict(hands_prev, **{arm: 0.0})
        # Near the edge of the workspace the default timing can exceed MAX_JOINT_SPEED: take more time
        # (1.5x, then 2x) before refusing. Only the timing changes, never the path.
        for k, scale in enumerate(self.PICK_TIME_SCALES):
            new = [
                Intent("pre-grasp", "joint", 1.5 * scale, q_pre, opened, arm),
                Intent("approach", "line", 2.0 * scale, q_pre, opened, arm, pin.SE3(rotation, obj)),
                Intent("grasp", "joint", 1.0, None, closed, arm),       # end filled after approach
            ]
            if lift > 0:
                new.append(Intent("lift", "line", 1.0 * scale, None, closed, arm,
                                  pin.SE3(rotation, obj + [0.0, 0.0, lift])))
            try:
                # grasp holds the approach's end pose: build in two passes
                built = self.rebuild(self.intents + new[:2])
                new[2].end = {s: np.array(built[-1].built["traj"][s][-1]) for s in config.SIDES}
                if len(new) > 3:
                    new[3].end = _copy_q(new[2].end)
                self._commit(self.intents + new)
                return
            except StepError as e:
                if "too fast" not in str(e) or k == len(self.PICK_TIME_SCALES) - 1:
                    raise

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

    def orientation_variants(self, side: str, approach: str):
        """Hand orientations for an approach, most natural first: the base orientation, then rolled
        about the pointing axis and (front) tilted down. The pointing direction is what matters for a
        grasp; a 7-DoF arm often reaches a spot only with some roll or tilt."""
        base = self.hand_rotation(side, approach)
        tilts = self.FRONT_TILTS_DEG if approach == "front" else (0,)
        out = []
        for tilt in tilts:
            tilted = pin.utils.rotate("y", np.radians(tilt)) @ base       # world y: tip goes down
            for roll in self.ROLLS_DEG:
                out.append((tilt, roll, tilted @ pin.utils.rotate("x", np.radians(roll))))
        return out

    def _quick_reach(self, side: str, rotation: np.ndarray, obj: np.ndarray, offset: np.ndarray) -> bool:
        """Cheap pre-check: pre-grasp and grasp poses solvable from the last pose or the rest pose."""
        arm = self.arms[side]
        q_prev, _ = self.end_pose()
        for start in (q_prev[side], arm.q_rest):
            q_pre, ok = arm.solve(pin.SE3(rotation, obj + offset), start)
            if ok and arm.solve(pin.SE3(rotation, obj), q_pre)[1]:
                return True
        return False

    def plan_pick(self, obj_xyz, approach_dist: float = 0.10, lift: float = 0.08,
                  replace: bool = False, arm: str = "auto") -> Tuple[str, str]:
        """Pick the object at obj_xyz automatically: the arm on the object's side first, then the
        other; approaches front, above, side; for each, hand orientations from orientation_variants().
        The first candidate that is reachable, collision-free and within the speed limit wins.
        Returns (arm, description); nothing changes if none works."""
        obj = np.asarray(obj_xyz, dtype=float)
        sides = ["right", "left"] if obj[1] <= 0 else ["left", "right"]
        if arm in config.SIDES:
            sides = [arm]                                  # the user chose the arm
        saved_intents = list(self.intents)
        if replace:
            self.intents = []
        reasons = {}
        for side in sides:
            for approach in APPROACH_DIRS:
                offset = self._approach_offset(side, approach, approach_dist)
                for tilt, roll, rot in self.orientation_variants(side, approach):
                    if not self._quick_reach(side, rot, obj, offset):
                        reasons.setdefault("out of reach", f"{side}/{approach}")
                        continue
                    try:
                        self.add_pick(side, obj, rot, approach, approach_dist, lift)
                        extra = "".join([f", tilted {tilt} deg" if tilt else "", f", rolled {roll} deg" if roll else ""])
                        return side, f"{approach}{extra}"
                    except StepError as e:
                        reasons.setdefault(str(e).split(":")[0], str(e))
        self.intents = saved_intents
        why = "; ".join(list(reasons.values())[:3])
        raise StepError(f"no arm/approach can pick at ({obj[0]:.2f}, {obj[1]:.2f}, {obj[2]:.2f}): {why}")

    def point_pose(self, index: int, side: str) -> pin.SE3:
        """Hand (TCP) pose at the end of step `index` for one arm."""
        return self.arms[side].fk(np.array(self.intents[index].built["traj"][side][-1]))

    def move_point(self, index: int, side: str, target: pin.SE3) -> None:
        """Move the end point of step `index` (one arm) to `target` and rebuild everything.

        Line step of that arm: new target. Joint step: that arm's end pose re-solved by IK. Following
        joint steps that only HOLD the old pose (e.g. grasp after approach) move with it. All or
        nothing: on any failure nothing changes and StepError says why."""
        if not 0 <= index < len(self.intents):
            raise StepError("no such step")
        new = [copy.copy(it) for it in self.intents]
        it = new[index]
        old_end = np.array(it.built["traj"][side][-1])
        if side not in arms_of(it.arm):
            raise StepError(f"'{it.name}' does not move the {side} arm")
        if it.kind == "line":
            if it.arm == "both":
                it.target = dict(targets_of(it), **{side: target})
            else:
                it.target = target
        else:
            q, ok = self.solve_anywhere(side, target, old_end)
            if not ok:
                raise StepError(f"'{it.name}': that point is out of reach with this hand orientation")
            it.end = _copy_q(it.end)
            it.end[side] = q
            # hold steps right after it keep holding the moved pose
            for nxt in new[index + 1:]:
                if nxt.kind != "joint" or np.max(np.abs(np.asarray(nxt.end[side]) - old_end)) > 1e-4:
                    break
                nxt.end = _copy_q(nxt.end)
                nxt.end[side] = q
        if it.kind == "line":
            # hold steps after a line step: re-pointed after the rebuild (their end = the line's end)
            holds = []
            for k in range(index + 1, len(new)):
                if new[k].kind != "joint" or np.max(np.abs(np.asarray(new[k].end[side]) - old_end)) > 1e-4:
                    break
                holds.append(k)
            built = self.rebuild(new[:index + 1])
            q_line_end = np.array(built[-1].built["traj"][side][-1])
            for k in holds:
                new[k].end = _copy_q(new[k].end)
                new[k].end[side] = q_line_end
        self._commit(new)

    # ── editing ──
    def delete_last(self) -> None:
        if self.intents:
            self.intents = self.intents[:-1]

    def clear(self) -> None:
        """New sequence: no steps (home is kept)."""
        self.intents = []

    def delete(self, index: int) -> None:
        """Delete any step; the following ones are rebuilt from the new predecessor (all or nothing)."""
        if not 0 <= index < len(self.intents):
            raise StepError("no such step")
        self._commit(self.intents[:index] + self.intents[index + 1:])

    def set_hand_end(self, index: int, side: str, value: float) -> None:
        """Hand state (1 open, 0 closed) at the end of a step; the next step starts from it."""
        if not 0 <= index < len(self.intents):
            raise StepError("no such step")
        new = list(self.intents)
        new[index] = copy.copy(new[index])
        new[index].hand_end = dict(new[index].hand_end, **{side: float(value)})
        self._commit(new)

    def move(self, index: int, delta: int) -> None:
        j = index + delta
        if not (0 <= index < len(self.intents) and 0 <= j < len(self.intents)):
            raise StepError("no step to move there")
        new = list(self.intents)
        new[index], new[j] = new[j], new[index]
        self._commit(new)

    def set_duration(self, index: int, duration: float) -> None:
        if not 0 <= index < len(self.intents):
            raise StepError("no such step")
        new = list(self.intents)
        new[index] = copy.copy(new[index])
        new[index].duration = float(duration)
        self._commit(new)

    def set_home(self, q) -> None:
        old = self.home
        self.home = _copy_q(q)
        try:
            self._commit(list(self.intents))
        except StepError:
            self.home = old
            raise

    # ── files ──
    def to_sequence(self) -> dict:
        if not self.intents:
            raise StepError("nothing to save: add a step first")
        return sq.new_sequence(self.home, [it.built for it in self.intents])

    def save(self, name: str) -> str:
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        os.makedirs(config.SEQUENCE_DIR, exist_ok=True)
        path = os.path.join(config.SEQUENCE_DIR, name + ".json")
        sq.save(self.to_sequence(), path)
        return path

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

    def load(self, name: str) -> None:
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        seq = sq.validate_sequence(os.path.join(config.SEQUENCE_DIR, name + ".json"))
        intents = []
        for st in seq["steps"]:
            end = {s: np.array(st["traj"][s][-1]) for s in config.SIDES}
            arm, target = st.get("arm", "both"), None
            if st["type"] == "line":
                tg = st["target"]
                target = ({s: gc.se3_from(tg[s]["pos"], tg[s]["wxyz"]) for s in config.SIDES}
                          if arm == "both" else gc.se3_from(tg["pos"], tg["wxyz"]))
            intents.append(Intent(st["name"], st["type"], st["duration"], end, dict(st["hand_end"]),
                                  arm, target))
        home_old, intents_old = self.home, self.intents
        self.home = {s: np.array(seq["home"][s], dtype=float) for s in config.SIDES}
        try:
            self._commit(intents)
        except StepError:
            self.home, self.intents = home_old, intents_old
            raise

    def moved_sides(self, it: Intent) -> List[str]:
        """Arms that move during a step."""
        arrs = sq.step_arrays(it.built)
        return [s for s in config.SIDES if np.max(np.ptp(arrs[s], axis=0)) > 1e-3]

    def hand_end(self, it: Intent, side: str) -> np.ndarray:
        """TCP (palm centre) position at the end of a step, pelvis frame, metres."""
        return self.arms[side].fk(np.array(it.built["traj"][side][-1])).translation.copy()

    def hand_path(self, side: str, every: int = 5) -> np.ndarray:
        """TCP positions along the whole sequence (every n-th sample), shape (k, 3)."""
        pts = []
        for it in self.intents:
            tr = it.built["traj"][side]
            for q in tr[::every] + [tr[-1]]:
                pts.append(self.arms[side].fk(np.array(q)).translation.copy())
        return np.array(pts)

    def total_time(self) -> float:
        return float(sum(it.duration for it in self.intents))


# ── Robot: player.py as a separate process ───────────────────────────────────────────────────────

RUN_FILE = os.path.join(config.SEQUENCE_DIR, ".robot_run.json")   # not loadable by name (dot)
PLAYER = os.path.join(config.HERE, "player.py")


class RobotRunner:
    """Runs player.py in its own process (the editor itself never talks to the motors).

    stop() sends SIGINT: the player then releases the arms over RELEASE_RAMP_S, exactly as Ctrl+C.
    A run starts with --yes (the GUI asked for a typed PLAY) and only after a dry run of the very same
    file and options succeeded (`dry_ok_for`)."""

    def __init__(self, on_line, player: str = PLAYER, on_state=None):
        self.on_line, self.player, self.on_state = on_line, player, on_state
        self.proc: Optional[subprocess.Popen] = None
        self.mode: Optional[str] = None          # "monitor", "dry", "play", "pose"
        self.dry_ok_for: Optional[str] = None
        # GUI callbacks run on viser's thread pool and the pump threads restart the live view: without
        # this lock two spawns could interleave and orphan a robot run that stop() then cannot reach.
        self._lock = threading.RLock()

    @property
    def busy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _spawn(self, args: List[str], on_done=None, mode: str = "") -> None:
        with self._lock:
            if self.busy and self.mode == "monitor":
                self.mode = mode                  # set first: the monitor's end callback sees the new run
                self._kill(self.proc)             # the live view gives way to real work
            if self.busy:
                raise StepError("the player is already running")
            self.mode = mode
            self.proc = subprocess.Popen([sys.executable, "-u", self.player] + args, cwd=config.HERE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         start_new_session=True)    # Ctrl+C in the editor's terminal
                                                                    # does not reach it; stop() does
            proc = self.proc

        def call(fn, *a):
            # Never let a callback kill this thread: an undrained pipe would block the player's
            # prints inside its control loop (and its release) mid-motion.
            try:
                fn(*a)
            except Exception as e:
                print(f"robot runner: callback failed: {e!r}", file=sys.stderr)

        def pump():
            out = []
            for line in proc.stdout:
                line = line.rstrip()
                if line.startswith("STATE "):
                    if self.on_state:
                        call(lambda: self.on_state(json.loads(line[6:])))
                    continue
                if line and "UserWarning" not in line and not line.startswith("  self.geom"):
                    out.append(line)
                    call(self.on_line, line)
            code = proc.wait()
            if on_done:
                call(on_done, code, out)
        threading.Thread(target=pump, daemon=True).start()

    def dry_run(self, sig: str, args: List[str], on_done) -> None:
        self.dry_ok_for = None

        def done(code, out):
            if code == 0 and any("dry run: nothing sent" in l for l in out):
                self.dry_ok_for = sig
            on_done(code, out)
        self._spawn(args + ["--dry-run"], done, "dry")

    def play(self, sig: str, args: List[str], on_done) -> None:
        if self.dry_ok_for != sig:
            raise StepError("run the dry run first (the sequence or options changed since)")
        self.dry_ok_for = None              # every real run needs a fresh dry run
        self._spawn(args + ["--yes", "--stream-state"], lambda code, out: on_done(code, out), "play")

    def read_pose(self, iface: str, on_done) -> None:
        def done(code, out):
            pose = None
            for l in out:
                if l.startswith("POSE "):
                    pose = json.loads(l[5:])
            on_done(pose, out)
        self._spawn(["--read-pose", "--iface", iface], done, "pose")

    def monitor(self, iface: str, on_done=None) -> None:
        """Read-only live view: the measured pose ~30 Hz (STATE lines) until stop_monitor()."""
        self._spawn(["--monitor", "--iface", iface], on_done, "monitor")

    def stop_monitor(self) -> None:
        with self._lock:
            if self.busy and self.mode == "monitor":
                self._kill(self.proc)

    @staticmethod
    def _signal(proc, sig) -> bool:
        """Signal the process group; False if it is already gone (reaped by its pump thread)."""
        try:
            os.killpg(proc.pid, sig)
            return True
        except ProcessLookupError:
            return False

    @classmethod
    def _kill(cls, proc, timeout: float = 3.0) -> None:
        """End a READ-ONLY process (monitor): SIGINT, then SIGKILL. Never used for a robot run."""
        if not cls._signal(proc, signal.SIGINT):
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            cls._signal(proc, signal.SIGKILL)
            proc.wait()

    def stop(self) -> bool:
        with self._lock:
            if self.busy and self.mode != "monitor":
                return self._signal(self.proc, signal.SIGINT)
            return False


# ── GUI ──────────────────────────────────────────────────────────────────────────────────────────

class EditorApp:
    BLUE, RED = (90, 160, 230), (230, 60, 60)

    def __init__(self, host: str = config.EDITOR_HOST, port: int = config.EDITOR_PORT):
        import viser
        from viser.extras import ViserUrdf
        import trimesh

        self.studio = Studio()
        self.lock = threading.RLock()
        self.q = _copy_q(self.studio.home)
        self.hands = {s: 1.0 for s in config.SIDES}
        self.side = "right"
        self._syncing = False
        self._playing = False

        self.server = viser.ViserServer(host=host, port=port, label="G1 Motion Studio")
        # floor at the real standing height; origin = pelvis, with axes and a height dimension
        self.server.scene.add_grid("/grid", width=2.0, height=2.0, position=(0.0, 0.0, -config.PELVIS_HEIGHT))
        self.server.scene.add_frame("/origin", axes_length=0.1, axes_radius=0.004, origin_radius=0.012)
        self.server.scene.add_label("/origin/label", "origin (0,0,0) = pelvis", position=(0.0, 0.06, 0.03),
                                    font_screen_scale=0.8)
        dim_y, h = 0.32, config.PELVIS_HEIGHT
        self.server.scene.add_line_segments(
            "/dim/pelvis_height",
            np.array([[[0.0, dim_y, -h], [0.0, dim_y, 0.0]],          # vertical: floor -> origin height
                      [[0.0, 0.0, 0.0], [0.0, dim_y, 0.0]],           # from the origin out to the line
                      [[0.0, dim_y - 0.03, -h], [0.0, dim_y + 0.03, -h]],
                      [[0.0, dim_y - 0.03, 0.0], [0.0, dim_y + 0.03, 0.0]]]),
            (230, 160, 0), thickness=0.004)
        self.server.scene.add_label("/dim/pelvis_height_label", f"{h:.2f} m above floor",
                                    position=(0.0, dim_y + 0.02, -h / 2), font_screen_scale=0.8)
        import yourdfpy
        urdf = yourdfpy.URDF.load(config.URDF_PATH, mesh_dir=config.MESH_DIR,
                                  build_collision_scene_graph=False, load_collision_meshes=False)
        # live view: this frame carries the pelvis tilt (IMU) and keeps the feet on the floor
        self.robot_frame = self.server.scene.add_frame("/robot", show_axes=False)
        self.urdf = ViserUrdf(self.server, urdf, root_node_name="/robot")
        self.urdf_names = list(self.urdf.get_actuated_joint_names())

        cap = trimesh.creation.capsule(height=max(config.HAND_CAPSULE_LENGTH - 2 * config.HAND_CAPSULE_RADIUS, 1e-3),
                                       radius=config.HAND_CAPSULE_RADIUS, count=[12, 12])
        cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        cap.apply_translation([config.HAND_CAPSULE_LENGTH / 2, 0, 0])
        self.capsules = {}
        for s in config.SIDES:
            self.capsules[s] = {
                c: self.server.scene.add_mesh_simple(f"/hands/{s}_{c}", cap.vertices, cap.faces,
                                                     color=col, opacity=0.6, visible=(c == "ok"))
                for c, col in (("ok", self.BLUE), ("hit", self.RED))}
        self.tcp_marker = self.server.scene.add_icosphere("/tcp", radius=0.012, color=(255, 200, 0))
        # Picker ball: drag it to where the object is, then "Plan pick" (translation only).
        self.ball = self.server.scene.add_transform_controls(
            "/pick_ball", scale=0.12, disable_rotations=True, position=(0.35, -0.20, 0.05))
        self.obj_marker = self.server.scene.add_icosphere("/pick_ball/sphere", radius=0.025, color=(40, 200, 90))
        self.ball_label = None
        self._label_lock = threading.Lock()
        self._set_ball_label((0.35, -0.20, 0.05))
        self.gizmo = self.server.scene.add_transform_controls("/target", scale=0.15)
        self.balance = balance.Balance(self.studio.cc.model, self.studio.cc.geom)
        self._com_info = {}                      # "sim" / "robot" -> (com, margin) of the last drawing
        self._com_nodes = {}                     # "sim" / "robot" -> ball + shadow handles, last redraw
        self._com_md_at = 0.0
        self.server.on_client_connect(self._on_client)
        self.server.on_client_disconnect(self._on_client_gone)
        self.robot_log: List[str] = []
        self._edit = None                        # (step index, side) of the point being dragged
        self._edit_gizmo = None
        self._seq_nodes = []
        self.runner = RobotRunner(self._robot_line, on_state=self._show_robot)
        # _show_robot runs on the runner's pump thread: own pinocchio Data, so it never races the
        # IK/FK of GUI callbacks that use arm.data
        self._view_data = {s: self.studio.arms[s].model.createData() for s in config.SIDES}
        self._sig_cache = None                   # (intents list, home dict, json of both)
        self._robot_view = False                 # 3D model shows the real robot (run or live view)
        self._build_gui()
        self._update_standing_com()
        self._refresh(move_gizmo=True)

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
        # always visible: what just happened, and STOP
        self.status = g.add_markdown("**Status:** ready")             # wraps: long reasons stay readable
        self.stop_btn = g.add_button("STOP robot", color="red", hint="Releases the arms smoothly over 3 s")
        self.reset_grp = g.add_button_group("Reset", ["New sequence", "Arm to home", "View"])
        self.show_com = g.add_checkbox("Show center of mass", True,
                                       hint="Grey = standing normally (default arms); red = simulated (editor "
                                            "pose or the planned pose during a run); blue = the real robot "
                                            "(live view or run)")
        self.com_md = g.add_markdown("")
        tabs = g.add_tab_group()

        # ── Build: where the hand should go ──
        with tabs.add_tab("Build"):
            g.add_markdown("Drag the **green ball** to the object, then plan the pick.")
            self.pick_xyz = g.add_vector3("Ball xyz (m)", (0.35, -0.20, 0.05), step=0.01)
            self.pick_dist = g.add_number("Approach distance (m)", 0.10, min=0.02, max=0.3, step=0.01)
            self.pick_lift = g.add_number("Lift height (m)", 0.08, min=0.0, max=0.3, step=0.01)
            self.do_lift = g.add_checkbox("Lift after grasp", True, hint="Off: the pick ends holding at the grasp")
            self.pick_arm = g.add_dropdown("Pick with", ["auto", "right", "left"],
                                           hint="auto: the arm on the ball's side first")
            self.replace_seq = g.add_checkbox("Replace sequence", True, hint="Off: add the pick after the current steps")
            self.plan_btn = g.add_button("Plan pick at ball", color="green")
            with g.add_folder("Move the hand"):
                self.arm_dd = g.add_dropdown("Arm", list(config.SIDES), initial_value=self.side)
                self.xyz = g.add_vector3("Hand xyz (m)", (0.3, -0.2, 0.1), step=0.01)
                self.move_btn = g.add_button("Move hand to xyz")
                self.take_pose_btn = g.add_button("Take robot's arm pose",
                                                  hint="Read G1's real arms (read-only); then Add step")
                self.hand_sliders = {s: g.add_slider(f"{s} hand (1 open, 0 closed)", 0.0, 1.0, 0.05, 1.0)
                                     for s in config.SIDES}
            with g.add_folder("Add step"):
                self.step_name = g.add_text("Name", "step")
                self.step_kind = g.add_dropdown("Motion", ["joint (fast)", "line (precise)"])
                self.step_arms = g.add_dropdown("Arms that move", list(ARM_CHOICES),
                                                hint="The other arm holds where it was")
                self.step_dur = g.add_number("Duration (s)", 1.0, min=0.2, max=30.0, step=0.1)
                self.add_btn = g.add_button("Add step")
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
            self.steps_box = g.add_folder("Steps")
            with self.steps_box:
                self.step_list = g.add_markdown("_no steps_")     # total + legend; rows follow
            self._row_handles = []
            self.play_btn = g.add_button("Play preview")
            with g.add_folder("Selected step"):
                g.add_markdown("Select here or **click a point in 3D**.")
                self.step_sel = g.add_dropdown("Step", ["(none)"])
                self.card_arms = g.add_dropdown("Arms that move", list(ARM_CHOICES),
                                                hint="Joint steps only; the other arm holds")
                self.card_dur = g.add_number("Duration (s)", 1.0, min=0.2, max=30.0, step=0.1)
                self.card_dur_btn = g.add_button("Set duration")
                self.card_hand = {s: g.add_dropdown(f"{s} hand at end", ["open", "closed"]) for s in config.SIDES}
                self.card_up = g.add_button("↑ earlier")
                self.card_down = g.add_button("↓ later")
                self.card_drag = g.add_button("Drag its point in 3D")
                self.card_merge = g.add_button("Merge with next (both arms at once)",
                                               hint="For two steps of different arms, e.g. right then left")
                self.card_del = g.add_button("Delete step", color="red")
            with g.add_folder("Home (start pose)"):
                self.home_md = g.add_markdown("Home: **standing pose** (default)")
                self.pose_btn = g.add_button("Use robot pose")
                self.home_reset_btn = g.add_button("Reset to standing")
            with g.add_folder("File"):
                self.file_name = g.add_text("Save as", "new_sequence")
                self.save_btn = g.add_button("Save", hint="Asks before overwriting an existing file")
                self.file_pick = g.add_dropdown("Saved sequences", self._file_options())
                self.load_btn = g.add_button("Load selected")
                self.files_btn = g.add_button("Refresh list")

        # ── Robot: play it on G1 ──
        with tabs.add_tab("Robot"):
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
            self.robot_md = g.add_markdown("_idle_")
            with g.add_folder("Live joints", expand_by_default=False):
                self.joints_md = g.add_markdown(self.JOINTS_IDLE)
            with g.add_folder("Settings", expand_by_default=False):
                self.iface = g.add_text("DDS interface", "eth0")
                self.use_hands = g.add_checkbox("Use hands", False)
            with g.add_folder("Info", expand_by_default=False):
                g.add_markdown(
                    "Origin **(0, 0, 0) = pelvis**; metres: **x** forward, **y** left, **z** up.\n\n"
                    "| | |\n|---|---|\n"
                    f"| Height (sole to head) | {config.ROBOT_HEIGHT:.2f} m |\n"
                    f"| Origin above floor (standing) | {config.PELVIS_HEIGHT:.2f} m |\n"
                    f"| Shoulders above origin | {config.SHOULDER_HEIGHT:.2f} m |\n"
                    f"| Shoulder joints apart | {config.SHOULDER_WIDTH:.2f} m |\n"
                    f"| Arm reach (shoulder to palm) | {config.ARM_REACH:.2f} m |\n\n"
                    f"Floor: z = {-config.PELVIS_HEIGHT:+.2f}. A 0.75 m table top: z = {0.75 - config.PELVIS_HEIGHT:+.2f}.")

        self.arm_dd.on_update(lambda _: self._on_arm())
        self.gizmo.on_update(lambda _: self._on_gizmo())
        self.move_btn.on_click(lambda _: self._on_move_xyz())
        for i, sl in enumerate(self.sliders):
            sl.on_update(lambda _, i=i: self._on_slider(i))
        for s, sl in self.hand_sliders.items():
            sl.on_update(lambda _, s=s: self.hands.__setitem__(s, float(self.hand_sliders[s].value)))
        self.add_btn.on_click(lambda _: self._guard(self._on_add, None))
        self.pick_btn.on_click(lambda _: self._guard(self._on_pick, None))
        self.plan_btn.on_click(lambda _: self._guard(self._on_plan, None))
        self.ball.on_update(lambda _: self._on_ball())
        self.pick_xyz.on_update(lambda _: self._on_pick_xyz())
        self.play_btn.on_click(lambda _: self._on_play())
        # step card
        self.step_sel.on_update(lambda _: self._on_step_selected())
        self.card_dur_btn.on_click(lambda _: self._card(lambda i: self.studio.set_duration(i, float(self.card_dur.value)),
                                                       "duration set"))
        for s, dd in self.card_hand.items():
            dd.on_update(lambda _, s=s: self._on_card_hand(s))
        self.card_arms.on_update(lambda _: self._on_card_arms())
        self.card_up.on_click(lambda _: self._card(lambda i: self.studio.move(i, -1), "moved earlier", -1))
        self.card_down.on_click(lambda _: self._card(lambda i: self.studio.move(i, 1), "moved later", 1))
        self.card_del.on_click(lambda _: self._card(self.studio.delete, "step deleted", None))
        self.card_drag.on_click(lambda _: self._on_card_drag())
        self.card_merge.on_click(lambda _: self._card(self.studio.merge_with_next, "merged: both arms move together"))
        # home
        self.home_btn.on_click(lambda _: self._guard(lambda: self._set_home(self.q, "editor pose"), None))
        self.home_reset_btn.on_click(lambda _: self._guard(
            lambda: self._set_home(config.HOME, "standing pose (default)"), None))
        self.save_btn.on_click(lambda ev: self._on_save(ev.client))
        self.load_btn.on_click(lambda _: self._guard(self._on_load, None))
        self.files_btn.on_click(lambda _: self._refresh_files())
        self.pose_btn.on_click(lambda _: self._on_robot_pose())
        self.take_pose_btn.on_click(lambda _: self._on_take_robot_pose())
        self.dry_btn.on_click(lambda _: self._on_dry_run())
        self.run_btn.on_click(lambda ev: self._on_play_robot(ev.client))
        self.stop_btn.on_click(lambda _: self._on_stop())
        self.reset_grp.on_click(lambda ev: self._on_reset(ev.target.value, ev.client))
        self.show_com.on_update(lambda _: self._on_show_com())
        for h in (self.speed, self.use_hands, self.ret, self.hold_end, self.iface):
            h.on_update(lambda _: self._invalidate_dry())
        self.hold_end.on_update(lambda _: setattr(self.ret, "disabled", bool(self.hold_end.value)))
        self.live_view.on_update(lambda _: self._on_live_view())

    def _lift(self) -> float:
        """Lift height for a pick; 0 = no lift step."""
        return float(self.pick_lift.value) if self.do_lift.value else 0.0

    # ── center of mass ──
    COM_STYLE = {"stand": ((90, 90, 90), "standing CoM", np.array([0.0, 0.04, 0.05])),
                 "sim": ((220, 40, 40), "simulated CoM", np.array([0.0, 0.04, 0.0])),
                 "robot": ((40, 110, 230), "robot CoM", np.array([0.0, 0.04, -0.05]))}

    def _update_com(self, arms, legs=None, waist=None, rpy=None, which: str = "sim",
                    result: Optional[dict] = None, pose=None) -> None:
        """CoM ball, its floor shadow (along gravity), the support area and the margin (display only).

        which = "stand": the reference, G1 standing normally with its default arms (config.HOME);
        "sim": the editor's model (standing legs, waist straight, upright);
        "robot": the measured arms, legs, waist and IMU tilt.
        result: evaluate_tilted() of this pose if already computed; pose: (R, t) pelvis in the scene
        (live view: tilted model), else the pelvis is the scene origin. Numbers stay in the pelvis frame.
        """
        if getattr(self, "show_com", None) is None or not self.show_com.value:
            return
        r = result if result is not None else self.balance.evaluate_tilted(arms, legs, waist, rpy)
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
        """Reference: G1 standing normally, default arms; it never moves."""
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
            n = len(self.studio.intents)
            if n == 0:
                self._say("the sequence is already empty")
                return
            with client.gui.add_modal("New sequence?") as modal:
                client.gui.add_markdown(f"Clear all **{n} steps**? Home, ball and file name stay. "
                                        "Not saved changes are lost.")
                yes = client.gui.add_button("Clear", color="red")
                no = client.gui.add_button("Cancel")

                @yes.on_click
                def _(_ev):
                    modal.close()
                    with self.lock:
                        self._end_point_edit()
                        self.studio.clear()
                        self.q = _copy_q(self.studio.home)
                        self._refresh(move_gizmo=True)
                        self._refresh_list()
                        self._select(None)
                        self._say("new sequence: no steps")

                @no.on_click
                def _(_ev):
                    modal.close()

    # ── step card ──
    def _selected(self) -> Optional[int]:
        v = self.step_sel.value
        if not v or v == "(none)":
            return None
        try:
            i = int(v.split(".", 1)[0]) - 1
        except ValueError:
            return None
        return i if 0 <= i < len(self.studio.intents) else None

    def _card(self, fn, ok_msg: str, follow: Optional[int] = 0):
        """Apply fn(selected index); `follow` moves the selection with the step (None clears it)."""
        i = self._selected()
        if i is None:
            self._say("select a step first (dropdown or click its point in 3D)")
            return
        self._guard(lambda: fn(i), ok_msg)
        if follow is None or not self.studio.intents:
            self._select(None)
        else:
            self._select(min(max(i + follow, 0), len(self.studio.intents) - 1))

    def _select(self, index: Optional[int]):
        self._syncing_card = True
        try:
            opts = self._step_options()
            self.step_sel.options = opts
            self.step_sel.value = opts[index + 1] if index is not None and index + 1 < len(opts) else "(none)"
        finally:
            self._syncing_card = False
        self._on_step_selected()

    def _step_options(self):
        return ["(none)"] + [f"{i}. {it.name}" for i, it in enumerate(self.studio.intents, start=1)]

    def _on_step_selected(self):
        i = self._selected()
        if i is None:
            return
        it = self.studio.intents[i]
        self._syncing_card = True
        try:
            self.card_arms.value = it.arm or "both"
            self.card_dur.value = float(it.duration)
            for s, dd in self.card_hand.items():
                dd.value = "open" if it.hand_end[s] >= 0.5 else "closed"
        finally:
            self._syncing_card = False

    def _on_card_hand(self, side: str):
        if getattr(self, "_syncing_card", False):
            return
        i = self._selected()
        if i is None:
            return
        value = 1.0 if self.card_hand[side].value == "open" else 0.0
        self._guard(lambda: self.studio.set_hand_end(i, side, value), f"{side} hand at end of step {i + 1}: "
                                                                        f"{self.card_hand[side].value}")

    def _on_card_arms(self):
        if getattr(self, "_syncing_card", False):
            return
        i = self._selected()
        if i is None:
            return
        arm = self.card_arms.value
        self._guard(lambda: self.studio.set_arm(i, arm), f"step {i + 1} moves: {arm}")
        self._on_step_selected()                 # shows the real value if it was refused

    def _on_card_drag(self):
        i = self._selected()
        if i is None:
            self._say("select a step first")
            return
        moved = self.studio.moved_sides(self.studio.intents[i]) or [self.side]
        self._on_point_click(i, moved[0])

    def _set_home(self, q, label: str):
        self.studio.set_home(q)
        self.home_md.content = f"Home: **{label}**"
        self._say(f"home = {label}")

    # ── helpers ──
    def _say(self, msg: str):
        self.status_text = msg
        self.status.content = f"**Status:** {msg}"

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
            self._refresh_list()

    def _legs_into(self, q_full: np.ndarray, legs: Optional[Dict[str, List[float]]] = None) -> None:
        legs = legs or config.STANDING_LEGS
        for s in config.SIDES:
            for suffix, v in zip(config.LEG_JOINT_SUFFIXES, legs[s]):
                name = f"{s}_{suffix}_joint"
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v

    def _refresh(self, move_gizmo: bool = False):
        """Model, capsules, markers, sliders and collision tint from self.q."""
        if self._robot_view:
            if self.runner.mode != "play":
                self._update_com(self.q)         # live view: the simulated CoM is the editor pose
            return                               # the model shows the real robot right now
        q_full = np.zeros(len(self.urdf_names))
        self._legs_into(q_full)
        for s in config.SIDES:
            for name, v in zip(gc.arm_joint_names(s), self.q[s]):
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v
        self.urdf.update_cfg(q_full)
        hit = None if self._playing else self.studio.cc.check(self.q)   # steps were checked when built
        for s in config.SIDES:
            arm = self.studio.arms[s]
            arm.fk(self.q[s])
            wrist = arm.data.oMf[arm.model.getFrameId(f"{s}_wrist_yaw_link")]
            bad = bool(hit) and f"{s}_inspire_hand" in hit
            for c in ("ok", "hit"):
                h = self.capsules[s][c]
                h.position, h.wxyz = wrist.translation, gc.wxyz_of(wrist)
                h.visible = (c == "hit") == bad
        tcp = self.studio.arms[self.side].fk(self.q[self.side])
        self.tcp_marker.position = tcp.translation
        self._update_com(self.q)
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

    def _refresh_list(self, keep_edit: bool = False):
        if not keep_edit:
            self._end_point_edit()               # step indices may have changed: (index, side) is stale
        self._invalidate_dry()
        lines = []
        for h in self._seq_nodes:
            h.remove()
        self._seq_nodes = []
        used = set()
        for i, it in enumerate(self.studio.intents, start=1):
            hands = " ".join(f"{s[0].upper()}:{'open' if it.hand_end[s] >= 0.5 else 'closed'}" for s in config.SIDES)
            arm = f", {it.arm or 'both'}"
            pts = []
            for s in self.studio.moved_sides(it):
                used.add(s)
                p = self.studio.hand_end(it, s)
                xyz = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                pts.append(f"{s[0].upper()} {xyz}")
                sc = self.server.scene
                marker = sc.add_icosphere(f"/seq/{s}/p{i}", radius=0.014, color=self.PATH_COLOR[s], position=p)
                marker.on_click(lambda _ev, i=i, s=s: self._on_point_click(i - 1, s))
                self._seq_nodes.append(marker)
                self._seq_nodes.append(sc.add_label(f"/seq/{s}/l{i}", f"{i} {it.name} {xyz}",
                                                    position=p + np.array([0, 0, 0.02]), font_screen_scale=0.7))
            where = f" → {', '.join(pts)}" if pts else ""
            lines.append(f"{i}. **{it.name}** — {it.kind}{arm}, {it.duration:.1f} s, hands {hands}{where}")
        for s in used:
            path = self.studio.hand_path(s)
            if len(path) >= 2:
                self._seq_nodes.append(self.server.scene.add_spline_catmull_rom(
                    f"/seq/{s}/path", path, thickness=0.004, color=self.PATH_COLOR[s]))
        if hasattr(self, "step_sel"):
            keep = self._selected()
            self._syncing_card = True
            try:
                opts = self._step_options()
                self.step_sel.options = opts
                self.step_sel.value = opts[keep + 1] if keep is not None and keep + 1 < len(opts) else "(none)"
            finally:
                self._syncing_card = False
            self._on_step_selected()                 # the card shows the step as it is now
        self.step_list.content = (f"Total **{self.studio.total_time():.1f} s** · hand positions = palm centre, "
                                  "pelvis frame (m): x forward, y left, z up") if lines else "_no steps_"
        self._render_rows(lines)

    def _render_rows(self, lines: List[str]) -> None:
        """One row per step: its line plus Select / up / down / Merge down / Delete buttons."""
        g = self.server.gui
        for h in self._row_handles:
            h.remove()
        self._row_handles = []
        with self.steps_box:
            for i, line in enumerate(lines):
                self._row_handles.append(g.add_markdown(line))
                grp = g.add_button_group(f"#{i + 1}", ["Select", "↑", "↓", "Merge ↓", "Delete"])
                grp.on_click(lambda ev, i=i: self._on_row(i, ev.target.value))
                self._row_handles.append(grp)

    def _on_row(self, i: int, action: str):
        if action == "Select":
            self._select(i)
            self._say(f"step {i + 1} selected: edit it in Selected step below")
        elif action == "↑":
            self._guard(lambda: self.studio.move(i, -1), f"step {i + 1} moved earlier")
            self._select(max(i - 1, 0) if self.studio.intents else None)
        elif action == "↓":
            self._guard(lambda: self.studio.move(i, 1), f"step {i + 1} moved later")
            self._select(min(i + 1, len(self.studio.intents) - 1) if self.studio.intents else None)
        elif action == "Merge ↓":
            self._guard(lambda: self.studio.merge_with_next(i), f"steps {i + 1} and {i + 2} merged: both arms move together")
            self._select(i if i < len(self.studio.intents) else None)
        elif action == "Delete":
            self._guard(lambda: self.studio.delete(i), f"step {i + 1} deleted")
            self._select(None)

    # ── callbacks ──
    def _on_arm(self):
        with self.lock:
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
            if not self.studio.cc.check(self.q):
                self._say("ok" if ok else "target not reached (out of reach?)")

    def _on_slider(self, i: int):
        if self._syncing or self._playing:
            return
        with self.lock:
            self.q[self.side][i] = float(self.sliders[i].value)
            self._refresh(move_gizmo=True)
            if not self.studio.cc.check(self.q):
                self._say("ok")

    def _on_move_xyz(self):
        with self.lock:
            rot = gc.se3_from(self.gizmo.position, self.gizmo.wxyz).rotation
            target = pin.SE3(rot, np.asarray(self.xyz.value, dtype=float))
            q, ok = self.studio.solve_anywhere(self.side, target, self.q[self.side])
            if not ok:
                self._say("that position is out of reach with this hand orientation")
                return
            self.q[self.side] = q
            self._refresh(move_gizmo=True)
            if not self.studio.cc.check(self.q):
                self._say("moved")

    def _on_add(self):
        name = self.step_name.value.strip() or f"step{len(self.studio.intents) + 1}"
        dur = float(self.step_dur.value)
        arm = self.step_arms.value
        if self.step_kind.value.startswith("joint"):
            self.studio.add_joint_step(name, self.q, self.hands, dur, arm)
        elif arm == "both":
            targets = {s: self.studio.arms[s].fk(self.q[s]) for s in config.SIDES}
            self.studio.add_line_step(name, "both", targets, self.hands, dur)
        else:
            self.studio.add_line_step(name, arm, self.studio.arms[arm].fk(self.q[arm]), self.hands, dur)
        self._say(f"added '{name}' ({arm})")

    def _set_ball_label(self, p) -> None:
        """xyz next to the ball. Labels cannot change their text: adding one under the same name
        replaces the old node (no explicit remove; drag updates arrive on several threads)."""
        with self._label_lock:
            self.ball_label = self.server.scene.add_label(
                "/pick_ball/label", f"ball  x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:+.3f} m",
                position=(0.0, 0.0, -0.05), anchor="top-left", font_screen_scale=0.9)

    # ── drag a step's point ──
    def _on_point_click(self, index: int, side: str):
        if self._playing or self._robot_view:
            return
        with self.lock:
            self._end_point_edit()
            pose = self.studio.point_pose(index, side)
            self._edit = (index, side)
            self._edit_gizmo = self.server.scene.add_transform_controls(
                "/edit_point", scale=0.1, position=pose.translation, wxyz=gc.wxyz_of(pose))
            self._edit_gizmo.on_drag_end(lambda _: self._on_point_dragged())
            it = self.studio.intents[index]
            self._select(index)
            self._say(f"editing step {index + 1} ({it.name}, {side}): drag the point, release to re-plan")

    def _on_point_dragged(self):
        with self.lock:
            if self._edit is None:               # edit ended (step list changed) meanwhile
                return
            index, side = self._edit
            target = gc.se3_from(self._edit_gizmo.position, self._edit_gizmo.wxyz)
            try:
                self.studio.move_point(index, side, target)
                p = target.translation
                self._say(f"step {index + 1} moved to ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}); later steps re-planned")
            except StepError as e:
                old = self.studio.point_pose(index, side)
                self._edit_gizmo.position, self._edit_gizmo.wxyz = old.translation, gc.wxyz_of(old)
                self._say(f"not moved: {e}")
            self._refresh_list(keep_edit=True)

    def _end_point_edit(self):
        if self._edit_gizmo is not None:
            self._edit_gizmo.remove()
        self._edit_gizmo, self._edit = None, None

    def _on_ball(self):
        self._set_ball_label(self.ball.position)
        if self._syncing:
            return
        self._syncing = True
        try:
            self.pick_xyz.value = tuple(round(float(v), 3) for v in self.ball.position)
        finally:
            self._syncing = False

    def _on_pick_xyz(self):
        if self._syncing:
            return
        self._syncing = True
        try:
            self.ball.position = np.asarray(self.pick_xyz.value, dtype=float)
            self._set_ball_label(self.ball.position)
        finally:
            self._syncing = False

    def _on_plan(self):
        obj = np.asarray(self.ball.position, dtype=float)
        self._say("planning ...")
        side, approach = self.studio.plan_pick(obj, float(self.pick_dist.value), self._lift(),
                                               replace=bool(self.replace_seq.value), arm=self.pick_arm.value)
        self.side = side
        self.arm_dd.value = side
        self.q, self.hands = self.studio.end_pose()
        self._refresh(move_gizmo=True)
        self._say(f"planned: {side} arm from the {approach}, object ({obj[0]:.2f}, {obj[1]:.2f}, {obj[2]:.2f}); "
                  "Play preview to check")

    def _on_pick(self):
        rot = gc.se3_from(self.gizmo.position, self.gizmo.wxyz).rotation
        obj = np.asarray(self.pick_xyz.value, dtype=float)
        self.ball.position = obj
        self._set_ball_label(obj)
        self.studio.add_pick(self.side, obj, rot, self.pick_dir.value,
                             float(self.pick_dist.value), self._lift())
        self.q, self.hands = self.studio.end_pose()
        self._refresh(move_gizmo=True)
        self._say("pick added (4 steps with lift)" if self._lift() > 0 else "pick added (3 steps, no lift)")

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
                                    f"({len(self.studio.intents)} steps)?")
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

    def _on_load(self):
        name = self.file_pick.value
        if not name or name.startswith("("):
            raise StepError("no saved sequence to load")
        self.studio.load(name)
        self.file_name.value = name                  # Save then writes back to the same file (asks first)
        self.home_md.content = f"Home: **from {name}**"
        self.q, self.hands = self.studio.end_pose()
        self._refresh(move_gizmo=True)
        self._say(f"loaded {name} ({len(self.studio.intents)} steps)")

    def _on_play(self):
        if self._playing or not self.studio.intents:
            return
        threading.Thread(target=self._play, daemon=True).start()

    def _animate(self, frames, duration: float):
        """Show frames ({side: (n, 7)}) evenly over `duration` seconds in real time (frame k at k*dt)."""
        n = len(frames["left"])
        dt = duration / max(n - 1, 1)
        t0 = time.perf_counter()
        for k in range(n):
            delay = t0 + k * dt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            self.q = {s: frames[s][k] for s in config.SIDES}
            self._refresh(move_gizmo=True)

    def _play(self):
        """Preview what the robot will do: start at home, play every step in real time, hold the end,
        and (Return to start ticked) glide back to home like the player; then back to the edit pose."""
        self._playing = True
        saved = _copy_q(self.q)
        home = _copy_q(self.studio.home)
        try:
            self._say("preview: home")
            self._animate({s: np.tile(home[s], (2, 1)) for s in config.SIDES}, 1.0)
            for it in list(self.studio.intents):
                self._say(f"preview: {it.name}")
                self._animate(sq.step_arrays(it.built), it.duration)
            end = _copy_q(self.q)
            self._say("preview: hold")
            self._animate({s: np.tile(end[s], (2, 1)) for s in config.SIDES}, 1.0)
            warn = None
            if self.ret.value and not self.hold_end.value:
                self._say("preview: back to home")
                n = gc.n_samples(config.MOVE_TO_START_S)
                back = {s: gc.joint_traj(end[s], home[s], n) for s in config.SIDES}
                hit, frac = self.studio.cc.check_traj(back)
                if hit:
                    warn = f"return to start collides at {frac:.0%}: {hit} (add a step back toward home)"
                self._animate(back, config.MOVE_TO_START_S)
            self._say(warn or "preview done")
        finally:
            self.q = saved
            self._refresh(move_gizmo=True)
            self._playing = False

    # ── robot ──
    def _show_robot(self, state: dict):
        """Draw the measured pose (arms + waist) from the player's STATE lines."""
        if not self._robot_view:
            return
        q_full = np.zeros(len(self.urdf_names))
        for s in config.SIDES:
            for name, v in zip(gc.arm_joint_names(s), state[s]):
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v
        self._legs_into(q_full, state.get("legs"))
        for name, v in zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), state.get("waist", [])):
            if name in self.urdf_names:
                q_full[self.urdf_names.index(name)] = v
        self.urdf.update_cfg(q_full)
        arms = {s: state[s] for s in config.SIDES}
        legs, waist, rpy = state.get("legs"), state.get("waist"), state.get("rpy")
        r = self.balance.evaluate_tilted(arms, legs, waist, rpy)
        # pelvis tilted by the IMU (yaw ignored: the model stays facing +x), lowest sole point on the floor
        rot, t = r["rot"], np.array([0.0, 0.0, -config.PELVIS_HEIGHT - r["floor_z"]])
        self.robot_frame.wxyz, self.robot_frame.position = gc.wxyz_of(pin.SE3(rot, t)), t
        if "cmd" in state:                       # playing: the simulated CoM is the planned pose right now
            self._update_com(state["cmd"])
        self._update_com(arms, legs, waist, rpy, which="robot", result=r, pose=(rot, t))
        parts = self.balance.parts(arms, legs, waist, self.PART_FRAMES)
        for s in config.SIDES:                   # whole-body FK: the hands follow the waist too
            wrist = parts[f"{s}_wrist_yaw_link"]
            for c in ("ok", "hit"):
                h = self.capsules[s][c]
                h.position, h.wxyz = rot @ wrist.translation + t, gc.wxyz_of(pin.SE3(rot @ wrist.rotation, t))
                h.visible = c == "ok"
        self._joints_table(state, parts, t)

    PART_FRAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
                   "left_ankle_roll_link", "right_ankle_roll_link", "torso_link", "head_link")
    JOINTS_IDLE = "_Turn on **Live robot view** to see every joint of G1 here._"

    def _joints_table(self, state: dict, parts: Dict[str, "pin.SE3"], t: np.ndarray, force: bool = False) -> None:
        """Robot tab → Live joints: all 29 measured joints (deg), IMU, and where the main parts are."""
        now = time.monotonic()
        if not force and now - getattr(self, "_joints_md_at", 0.0) < 0.25:      # 4 updates/s is readable
            return
        self._joints_md_at = now
        deg = lambda v: f"{np.degrees(v):+6.1f}"
        rows = ["| joint (deg) | left | right |", "|---|---:|---:|"]
        for i, sfx in enumerate(config.ARM_JOINT_SUFFIXES):
            rows.append(f"| {sfx.replace('_', ' ')} | {deg(state['left'][i])} | {deg(state['right'][i])} |")
        legs = state.get("legs")
        if legs:
            for i, sfx in enumerate(config.LEG_JOINT_SUFFIXES):
                rows.append(f"| {sfx.replace('_', ' ')} | {deg(legs['left'][i])} | {deg(legs['right'][i])} |")
        lines = ["\n".join(rows)]
        if state.get("waist"):
            w = state["waist"]
            lines.append(f"**Waist** yaw {deg(w[0])}, roll {deg(w[1])}, pitch {deg(w[2])} deg")
        if state.get("rpy"):
            r = state["rpy"]
            lines.append(f"**Pelvis (IMU)** roll {deg(r[0])}, pitch {deg(r[1])}, yaw {deg(r[2])} deg")
        prow = ["| part (m, pelvis frame) | x | y | z |", "|---|---:|---:|---:|"]
        for label, name in (("left hand", "left_rubber_hand"), ("right hand", "right_rubber_hand"),
                            ("left foot", "left_ankle_roll_link"), ("right foot", "right_ankle_roll_link"),
                            ("torso", "torso_link"), ("head", "head_link")):
            p = parts[name].translation
            prow.append(f"| {label} | {p[0]:+.3f} | {p[1]:+.3f} | {p[2]:+.3f} |")
        lines.append("\n".join(prow))
        lines.append(f"Pelvis {t[2] + config.PELVIS_HEIGHT:.2f} m above the floor")
        self.joints_md.content = "\n\n".join(lines)

    def _set_robot_view(self, on: bool):
        self._robot_view = on
        if not on:
            self.robot_frame.wxyz, self.robot_frame.position = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            self.joints_md.content = self.JOINTS_IDLE
            self._refresh(move_gizmo=True)        # back to the edit pose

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
            self._say("live robot view: the model follows G1 (read-only)")
        else:
            self.runner.stop_monitor()

    def _live_ended(self):
        if self.runner.mode != "play":
            self._set_robot_view(False)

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

    def _run_args(self) -> List[str]:
        args = [RUN_FILE, "--iface", self.iface.value.strip() or "eth0", "--speed", f"{float(self.speed.value):.2f}"]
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

    def _run_signature(self) -> str:
        # Studio replaces (never mutates) its intents list and home dict on every change, so the
        # dense-trajectory JSON is rebuilt only when they change, not on every keystroke/refresh.
        intents, home = self.studio.intents, self.studio.home
        c = self._sig_cache
        if c is None or c[0] is not intents or c[1] is not home:
            try:
                seq = self.studio.to_sequence()
            except StepError:
                return ""
            c = self._sig_cache = (intents, home, json.dumps([seq["home"], seq["steps"]], sort_keys=True))
        return c[2] + json.dumps(self._run_args())

    def _on_dry_run(self):
        try:
            with self.lock:
                seq = self.studio.to_sequence()
                sq.save(seq, RUN_FILE)
                sig = self._run_signature()
            self.robot_log = []
            self._robot_line("dry run ...")
            self.run_btn.disabled = True
            self.runner.dry_run(sig, self._run_args(), lambda code, out: self._after_dry(code))
        except (StepError, sq.SequenceError) as e:
            self._say(str(e))

    def _after_dry(self, code: int):
        if self.live_view.value:
            self._on_live_view()
        ok = self.runner.dry_ok_for is not None
        self.run_btn.disabled = not ok
        self._say("dry run OK: Play on robot is enabled" if ok else "dry run refused: see the Robot log")

    def _on_play_robot(self, client):
        if self.runner.dry_ok_for != self._run_signature():
            self._say("run the dry run first (the sequence or options changed since)")
            self.run_btn.disabled = True
            return
        with client.gui.add_modal("Play on the real robot?") as modal:
            client.gui.add_markdown(
                f"Speed **{float(self.speed.value):.2f}**, hands **{'on' if self.use_hands.value else 'off'}**, "
                f"{self._end_words()}. After that the arms are handed back to G1's controller, which "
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
                try:
                    self.robot_log = []
                    self.run_btn.disabled = True
                    self._set_robot_view(True)
                    self.runner.play(self._run_signature(), self._run_args(), lambda code, out: self._after_run(code))
                    self._say("playing on the robot: STOP releases the arms")
                except StepError as e:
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
                    self.q = _copy_q(self.studio.home)
                    self._refresh(move_gizmo=True)
                    self._refresh_list()
                    self._say("home = robot's current arm pose")
                except StepError as e:
                    self._say(f"robot pose read, but: {e}")
        try:
            self.runner.read_pose(self.iface.value.strip() or "eth0", done)
            self._say("reading the robot's arm pose ...")
        except StepError as e:
            self._say(str(e))

    def _on_take_robot_pose(self):
        """Teach by showing: the editor's arms go to G1's measured pose, ready for Add step."""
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
                hit = self.studio.cc.check(self.q)
                if hit:
                    self._say(f"robot pose taken, but it is within {config.COLLISION_MARGIN * 100:.0f} cm of the "
                              f"body ({hit}): a step to it will be refused")
                else:
                    self._say("robot pose taken: press Add step (Arms that move: both, or one arm)")
        try:
            self.runner.read_pose(self.iface.value.strip() or "eth0", done)
            self._say("reading the robot's arm pose ...")
        except StepError as e:
            self._say(str(e))

    def run(self):
        print(f"editor on http://{config.EDITOR_HOST}:{config.EDITOR_PORT}  (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1.0)
        finally:
            if self.runner.stop():          # nobody can watch a run once the editor is gone
                print("editor exiting: stopped the robot run (arms released smoothly)")


if __name__ == "__main__":
    EditorApp().run()
