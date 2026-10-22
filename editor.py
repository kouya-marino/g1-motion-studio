"""G1 Upper-Body Motion Studio — editor (viser web GUI on :8080).

Design, preview and save upper-body sequences. It never imports the Unitree SDK and never moves the
robot: it only writes sequences/*.json, which player.py replays.

    python editor.py            # then open http://<robot>:8080

`Studio` holds the sequence logic (no GUI, unit-tested); `EditorApp` is the viser front end.
Each step keeps its *intent* (end pose, or arm + target for a line step, duration, hands) and the
dense trajectories are rebuilt from the intents, so reordering or editing never breaks continuity.
"""
import copy
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pinocchio as pin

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
    end: Dict[str, np.ndarray]                  # joint step: end pose of both arms
    hand_end: Dict[str, float]
    arm: Optional[str] = None                   # line step only
    target: Optional[pin.SE3] = None            # line step only
    built: dict = field(default_factory=dict)   # sequence.make_step() output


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
        if it.kind == "joint":
            traj = {s: gc.joint_traj(start[s], it.end[s], n) for s in config.SIDES}
        else:
            other = "left" if it.arm == "right" else "right"
            moving = gc.line_traj(self.arms[it.arm], start[it.arm], it.target, n)
            if moving is None:
                raise StepError(f"'{it.name}': the straight line cannot be followed "
                                "(out of reach or an arm flip); add an intermediate step")
            traj = {it.arm: moving, other: np.tile(start[other], (n, 1))}
        v = max(gc.max_speed(traj[s], it.duration) for s in config.SIDES)
        if v > config.MAX_JOINT_SPEED:
            raise StepError(f"'{it.name}': too fast ({v:.1f} rad/s, limit {config.MAX_JOINT_SPEED}); "
                            "make it longer")
        hit, frac = self.cc.check_traj(traj)
        if hit:
            raise StepError(f"'{it.name}': collision at {frac:.0%} of step: {hit}")
        target = None
        if it.kind == "line":
            target = {"pos": it.target.translation.tolist(), "wxyz": gc.wxyz_of(it.target)}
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

    def add_joint_step(self, name: str, q_end, hands_end, duration: float) -> None:
        self._commit(self.intents + [Intent(name, "joint", duration, _copy_q(q_end), dict(hands_end))])

    def add_line_step(self, name: str, arm: str, target: pin.SE3, hands_end, duration: float) -> None:
        q_prev, _ = self.end_pose()
        self._commit(self.intents + [Intent(name, "line", duration, q_prev, dict(hands_end), arm, target)])

    def add_pick(self, arm: str, obj_xyz, rotation: np.ndarray, approach: str = "front",
                 approach_dist: float = 0.10, lift: float = 0.08) -> None:
        """Pre-grasp (joint 1.5 s, hand opens), approach (line 2.0 s), grasp (1.0 s, hand closes),
        lift (line 1.0 s). Hand orientation = `rotation`. All or nothing."""
        if approach not in APPROACH_DIRS:
            raise StepError(f"approach must be one of {APPROACH_DIRS}")
        obj = np.asarray(obj_xyz, dtype=float)
        if approach == "front":
            offset = np.array([-approach_dist, 0.0, 0.0])
        elif approach == "above":
            offset = np.array([0.0, 0.0, approach_dist])
        else:
            offset = np.array([0.0, -approach_dist if arm == "right" else approach_dist, 0.0])
        q_prev, hands_prev = self.end_pose()
        pre = pin.SE3(rotation, obj + offset)
        q_pre_arm, ok = self.solve_anywhere(arm, pre, q_prev[arm])
        if not ok:
            raise StepError("pick: the pre-grasp pose is out of reach")
        q_pre = _copy_q(q_prev)
        q_pre[arm] = q_pre_arm
        opened = dict(hands_prev, **{arm: 1.0})
        closed = dict(hands_prev, **{arm: 0.0})
        new = [
            Intent("pre-grasp", "joint", 1.5, q_pre, opened),
            Intent("approach", "line", 2.0, q_pre, opened, arm, pin.SE3(rotation, obj)),
            Intent("grasp", "joint", 1.0, None, closed),            # end filled after approach
            Intent("lift", "line", 1.0, None, closed, arm, pin.SE3(rotation, obj + [0.0, 0.0, lift])),
        ]
        # grasp holds the approach's end pose: build in two passes
        built = self.rebuild(self.intents + new[:2])
        new[2].end = {s: np.array(built[-1].built["traj"][s][-1]) for s in config.SIDES}
        new[3].end = _copy_q(new[2].end)
        self._commit(self.intents + new)

    # ── editing ──
    def delete_last(self) -> None:
        if self.intents:
            self.intents = self.intents[:-1]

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

    def load(self, name: str) -> None:
        if not SAFE_NAME.match(name or ""):
            raise StepError("file name: letters, digits, - and _ only")
        seq = sq.validate_sequence(os.path.join(config.SEQUENCE_DIR, name + ".json"))
        intents = []
        for st in seq["steps"]:
            end = {s: np.array(st["traj"][s][-1]) for s in config.SIDES}
            target = gc.se3_from(st["target"]["pos"], st["target"]["wxyz"]) if st["type"] == "line" else None
            intents.append(Intent(st["name"], st["type"], st["duration"], end, dict(st["hand_end"]),
                                  st.get("arm"), target))
        home_old, intents_old = self.home, self.intents
        self.home = {s: np.array(seq["home"][s], dtype=float) for s in config.SIDES}
        try:
            self._commit(intents)
        except StepError:
            self.home, self.intents = home_old, intents_old
            raise

    def total_time(self) -> float:
        return float(sum(it.duration for it in self.intents))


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
        self.server.scene.add_grid("/grid", width=2.0, height=2.0, position=(0.0, 0.0, -0.75))
        import yourdfpy
        urdf = yourdfpy.URDF.load(config.URDF_PATH, mesh_dir=config.MESH_DIR,
                                  build_collision_scene_graph=False, load_collision_meshes=False)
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
        self.obj_marker = self.server.scene.add_icosphere("/object", radius=0.02, color=(40, 200, 90),
                                                          visible=False)
        self.gizmo = self.server.scene.add_transform_controls("/target", scale=0.15)
        self.server.on_client_connect(self._on_client)
        self._build_gui()
        self._refresh(move_gizmo=True)

    @staticmethod
    def _on_client(client):
        """Start each browser close to the arms, looking at the workspace in front of the chest."""
        client.camera.position = (1.1, -0.9, 0.55)
        client.camera.look_at = (0.15, -0.05, 0.05)

    # ── GUI layout ──
    def _build_gui(self):
        g = self.server.gui
        with g.add_folder("Pose"):
            self.arm_dd = g.add_dropdown("Arm", list(config.SIDES), initial_value=self.side)
            self.xyz = g.add_vector3("Hand xyz (m)", (0.3, -0.2, 0.1), step=0.01)
            self.move_btn = g.add_button("Move hand to xyz")
            self.sliders = []
            for i, suffix in enumerate(config.ARM_JOINT_SUFFIXES):
                lo, hi = self.studio.arms[self.side].lower[i], self.studio.arms[self.side].upper[i]
                self.sliders.append(g.add_slider(suffix, float(lo), float(hi), 0.01, float(self.q[self.side][i])))
        with g.add_folder("Hands"):
            self.hand_sliders = {s: g.add_slider(f"{s} hand (1 open, 0 closed)", 0.0, 1.0, 0.05, 1.0)
                                 for s in config.SIDES}
        with g.add_folder("Add step"):
            self.step_name = g.add_text("Name", "step")
            self.step_kind = g.add_dropdown("Motion", ["joint (fast)", "line (precise)"])
            self.step_dur = g.add_number("Duration (s)", 1.0, min=0.2, max=30.0, step=0.1)
            self.add_btn = g.add_button("Add step")
        with g.add_folder("Pick helper"):
            self.pick_xyz = g.add_vector3("Object xyz (m)", (0.35, -0.20, 0.05), step=0.01)
            self.pick_dir = g.add_dropdown("Approach from", list(APPROACH_DIRS))
            self.pick_dist = g.add_number("Approach distance (m)", 0.10, min=0.02, max=0.3, step=0.01)
            self.pick_lift = g.add_number("Lift height (m)", 0.08, min=0.0, max=0.3, step=0.01)
            self.pick_btn = g.add_button("Add pick (4 steps)")
        with g.add_folder("Sequence"):
            self.step_list = g.add_markdown("_no steps_")
            self.play_btn = g.add_button("Play preview")
            self.del_btn = g.add_button("Delete last")
            self.sel = g.add_number("Step #", 1, min=1, step=1)
            self.up_btn = g.add_button("Move step up")
            self.down_btn = g.add_button("Move step down")
            self.new_dur = g.add_number("New duration (s)", 1.0, min=0.2, max=30.0, step=0.1)
            self.dur_btn = g.add_button("Set duration of step #")
            self.home_btn = g.add_button("Use current pose as home")
            self.file_name = g.add_text("File name", "example_pick")
            self.save_btn = g.add_button("Save")
            self.load_btn = g.add_button("Load")
        self.status = g.add_text("Status", "ready", disabled=True)

        self.arm_dd.on_update(lambda _: self._on_arm())
        self.gizmo.on_update(lambda _: self._on_gizmo())
        self.move_btn.on_click(lambda _: self._on_move_xyz())
        for i, sl in enumerate(self.sliders):
            sl.on_update(lambda _, i=i: self._on_slider(i))
        for s, sl in self.hand_sliders.items():
            sl.on_update(lambda _, s=s: self.hands.__setitem__(s, float(self.hand_sliders[s].value)))
        self.add_btn.on_click(lambda _: self._guard(self._on_add))
        self.pick_btn.on_click(lambda _: self._guard(self._on_pick))
        self.play_btn.on_click(lambda _: self._on_play())
        self.del_btn.on_click(lambda _: self._guard(self.studio.delete_last, "deleted last step"))
        self.up_btn.on_click(lambda _: self._guard(lambda: self.studio.move(int(self.sel.value) - 1, -1), "moved"))
        self.down_btn.on_click(lambda _: self._guard(lambda: self.studio.move(int(self.sel.value) - 1, 1), "moved"))
        self.dur_btn.on_click(lambda _: self._guard(
            lambda: self.studio.set_duration(int(self.sel.value) - 1, float(self.new_dur.value)), "duration set"))
        self.home_btn.on_click(lambda _: self._guard(lambda: self.studio.set_home(self.q), "home set"))
        self.save_btn.on_click(lambda _: self._guard(
            lambda: self._say(f"saved {self.studio.save(self.file_name.value)}"), None))
        self.load_btn.on_click(lambda _: self._guard(self._on_load, None))

    # ── helpers ──
    def _say(self, msg: str):
        self.status.value = msg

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

    def _refresh(self, move_gizmo: bool = False):
        """Model, capsules, markers, sliders and collision tint from self.q."""
        q_full = np.zeros(len(self.urdf_names))
        for s in config.SIDES:
            for name, v in zip(gc.arm_joint_names(s), self.q[s]):
                if name in self.urdf_names:
                    q_full[self.urdf_names.index(name)] = v
        self.urdf.update_cfg(q_full)
        hit = self.studio.cc.check(self.q)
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

    def _refresh_list(self):
        lines = []
        for i, it in enumerate(self.studio.intents, start=1):
            hands = " ".join(f"{s[0].upper()}:{'open' if it.hand_end[s] >= 0.5 else 'closed'}" for s in config.SIDES)
            arm = f" {it.arm}" if it.kind == "line" else ""
            lines.append(f"{i}. **{it.name}** — {it.kind}{arm}, {it.duration:.1f} s, hands {hands}")
        self.step_list.content = "\n".join(lines) if lines else "_no steps_"
        if lines:
            self.step_list.content += f"\n\nTotal {self.studio.total_time():.1f} s"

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
        if self.step_kind.value.startswith("joint"):
            self.studio.add_joint_step(name, self.q, self.hands, dur)
        else:
            q_prev, _ = self.studio.end_pose()
            other = "left" if self.side == "right" else "right"
            if np.max(np.abs(q_prev[other] - self.q[other])) > 1e-4:
                raise StepError("a line step moves one arm; the other arm must stay where it was")
            self.studio.add_line_step(name, self.side, self.studio.arms[self.side].fk(self.q[self.side]),
                                      self.hands, dur)
        self._say(f"added '{name}'")

    def _on_pick(self):
        rot = gc.se3_from(self.gizmo.position, self.gizmo.wxyz).rotation
        obj = np.asarray(self.pick_xyz.value, dtype=float)
        self.obj_marker.position, self.obj_marker.visible = obj, True
        self.studio.add_pick(self.side, obj, rot, self.pick_dir.value,
                             float(self.pick_dist.value), float(self.pick_lift.value))
        self.q, self.hands = self.studio.end_pose()
        self._refresh(move_gizmo=True)
        self._say("pick added (4 steps)")

    def _on_load(self):
        self.studio.load(self.file_name.value)
        self.q, self.hands = self.studio.end_pose()
        self._refresh(move_gizmo=True)
        self._say(f"loaded {self.file_name.value} ({len(self.studio.intents)} steps)")

    def _on_play(self):
        if self._playing or not self.studio.intents:
            return
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        self._playing = True
        saved = _copy_q(self.q)
        try:
            for it in list(self.studio.intents):
                self._say(f"preview: {it.name}")
                arrs = sq.step_arrays(it.built)
                dt = it.duration / (len(arrs["left"]) - 1)
                t0 = time.perf_counter()
                for k in range(len(arrs["left"])):
                    self.q = {s: arrs[s][k] for s in config.SIDES}
                    self._refresh(move_gizmo=True)
                    delay = t0 + (k + 1) * dt - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
            self._say("preview done")
        finally:
            self.q = saved
            self._refresh(move_gizmo=True)
            self._playing = False

    def run(self):
        print(f"editor on http://{config.EDITOR_HOST}:{config.EDITOR_PORT}  (Ctrl+C to stop)")
        while True:
            time.sleep(1.0)


if __name__ == "__main__":
    EditorApp().run()
