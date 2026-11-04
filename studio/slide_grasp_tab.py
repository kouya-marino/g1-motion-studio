"""The editor's Slide grasp tab: humanoid-g1's slide grasp, simulated on this PC (never on the robot).

The calculation is the slide-grasp simulator's own (studio/slide_grasp/, run by SimWorker in a separate
process); this tab is its panel inside the editor: record, scene, motion, calculate, playback with the timing
chart, result. Its 3D view (the simulator's robot model, table, bag, waypoints) replaces the arm editor's while
"Show slide grasp in 3D" is on, the floors at the same height.

Every text is English with its Japanese (studio/i18n.py): fixed labels through the catalog, generated ones
through tr(). The simulator's own stage names are Japanese; STEP_EN gives their English.
"""
import base64
import io
import os
import threading
import time
from typing import Dict, Optional

import numpy as np

from core import config
from studio import i18n
from studio.i18n import tr
from studio.slide_grasp.labels_en import VIEW_EN, step_en
from studio.slide_grasp_client import SimError, SimWorker

GRAY, BLUE, ORANGE = (150, 150, 150), (30, 90, 200), (240, 120, 20)
WARN_M = 0.03

# the simulator's scene fields: English labels (Japanese = the simulator's own label)
FIELD_EN = {"near_x": "Table near edge x", "far_x": "Table far edge x", "y_min": "Table right edge y",
            "y_max": "Table left edge y", "z_near": "Table height (near edge)",
            "tilt_x_deg": "Tilt front-back (far higher +)", "tilt_y_deg": "Tilt left-right",
            "bag_x": "Bag centre x", "bag_y": "Bag centre y", "bag_angle": "Bag long side direction (deg, 90 = left-right)",
            "bag_long": "Bag long side", "bag_short": "Bag short side", "bag_top": "Bag top height z",
            "thick": "Table-top thickness", "stand_dx": "Robot position front-back (front +)",
            "stand_dy": "Robot position left-right (left +)"}
EST_HINT_EN = {"thick": "Not measured on the robot. Points below this count as the space under the table",
               "stand_dx": "0 = where the robot stood for the record. The table and bag are shifted the other way instead",
               "stand_dy": "0 = where the robot stood for the record. The table and bag are shifted the other way instead"}
TAG = {"record": ("record", "記録"), "changed": ("changed", "変更"), "assumed": ("assumed", "仮"),
       "manual": ("manual", "手入力"), "estimated": ("estimated", "推定"), "same": ("as on the robot", "g1 と同じ")}
MOTION_EN = {"no_hold": "No wait at the end of a segment", "pass_through": "Pass through waypoints",
             "no_initial": "No 0.5 s hold at each stage start"}
MOTION_SHORT_EN = {"no_hold": "no wait", "pass_through": "pass through", "no_initial": "no 0.5 s start"}
HAND_STEPS = (("open", "(1) open", "(1) 開く"), ("thumb", "(2) thumb", "(2) 親指"), ("close", "(3) close", "(3) 閉じる"))
START_OPTS = ("rest pose", "hand position at the record's start")
CODE_OPTS = {"pc": "current code (humanoid-g1 checkout)", "record": "the record's commit",
             "wt": "working-folder code (slide-relax)"}
SCALES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
SPEEDS = ("0.5x", "1x", "2x", "4x")


def step_text(label: str) -> i18n.Text:
    return i18n.Text(step_en(label), label)


def scale_label(s: float) -> str:
    return "1.0x (as on the robot)" if s == 1.0 else f"{s:.1f}x"


def shift_for_panel(pos, look, frac, fov, aspect):
    """Camera and look-at moved sideways so the target shows left of centre (the panel covers the right side)."""
    pos, look = np.asarray(pos, float), np.asarray(look, float)
    d = look - pos
    right = np.cross(d, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    shift = frac * np.linalg.norm(d) * np.tan(fov / 2) * aspect
    return pos + right * shift, look + right * shift


def with_cursor(img, m, t):
    """The chart with a red vertical line at time t (the simulator's with_cursor)."""
    out = img.copy()
    (a, b), (p0, p1) = m["xlim"], m["px"]
    x = int(round(p0 + (m["off"] + t - a) / (b - a) * (p1 - p0)))
    if 0 <= x < out.shape[1]:
        out[m["y"][0]:m["y"][1], max(0, x - 1):x + 2] = (220, 30, 30)
    return out


class SlideGraspPanel:
    ROOT = "/slide_grasp"

    def __init__(self, app):
        self.app = app
        self.sim = SimWorker()
        self.info: Optional[dict] = None          # the worker's hello: fields, defaults, model paths
        self.records = []
        self.loaded: Optional[dict] = None        # the last load: record values, info
        self.res: Optional[dict] = None           # the last calculation
        self.chart = None
        self.view = False
        self.playing = False
        self._want_t = None
        self._shown_t = None
        self._cursor_x = None
        self._loading = False
        self.overrides: Dict[str, list] = {}      # moved blue spheres {name: [x, y, z]} (display frame)
        self._marks = []
        self._gizmos = []
        self.urdf = None
        self._lock = threading.Lock()
        self._tip = None                          # the hand point at the time shown (hand close-up view)
        app.lang.on_change(lambda _lang: self._bg(self.relang_chart))

    # ── layout ──
    def build(self, g) -> None:
        g.add_markdown("**Simulation only.** humanoid-g1's slide grasp (the arm server's own code, run on this PC). "
                       "Nothing here moves the robot.")
        self.md_avail = g.add_markdown("")
        self.view_cb = g.add_checkbox("Show slide grasp in 3D", False,
                                      hint="The 3D view shows the simulator's robot, table, bag and waypoints; off = "
                                           "the arm editor again")
        self.view_cb.on_update(lambda _: self.set_view(bool(self.view_cb.value)))
        self.bg_cam = g.add_button_group("Camera", list(VIEW_EN.values()),
                                         hint="Moves only your view (drag: rotate, right-drag: move, wheel: zoom)")
        self.bg_cam.on_click(lambda e: self.set_camera(e.client, e.target.value))
        with g.add_folder("1. Record"):
            self.dd_rec = g.add_dropdown("Robot record", ["(no records yet)"])
            self.bt_load = g.add_button("Load record (bag, table, arguments)")
            self.bt_pull = g.add_button("Fetch new records from the robot",
                                        hint="Runs humanoid-g1's tools/pull_potato_logs.py --once (reads only, from "
                                             "the arm server); then refreshes the list")
            self.md_pull = g.add_markdown("")
        self.n: Dict[str, object] = {}
        with g.add_folder("2. Scene from the record (m, deg)"):
            g.add_markdown("[record] the robot's value (camera, object detection) · [changed] changed from it (a "
                           "test) · [assumed] not in the record. Hover a field for where it comes from.")
            self.rec_box = g.add_folder("Values", expand_by_default=True)
        with g.add_folder("3. Scene: estimated and typed values"):
            g.add_markdown("Values the robot does not measure")
            self.est_box = g.add_folder("Values ", expand_by_default=True)
        with g.add_folder("4. Motion"):
            g.add_markdown("**raise_deg**: how far the hand is tilted fingertips-up while sliding (0 = the default "
                           "palm). **Calculate**: the robot's own functions plan the waypoints, check reach and table "
                           "distance (refusing for the robot's reasons), build the arm motion and measure the distance "
                           "to the table. The robot does not move.")
            self.dd_arm = g.add_dropdown("Arm", ["right", "left"], initial_value="right")
            self.n_raise = g.add_number("raise_deg (wrist raise angle)", 10.0, step=1.0,
                                        hint="How far the hand is tilted fingertips-up while sliding (0 = default)")
            self.dd_start = g.add_dropdown("Start pose", list(START_OPTS), initial_value=START_OPTS[0])
            self.dd_code = g.add_dropdown("Code version", list(CODE_OPTS.values()), initial_value=CODE_OPTS["pc"])
            self.dd_scale = g.add_dropdown("Motion time scale (test)", [scale_label(s) for s in SCALES],
                                           initial_value=scale_label(1.0),
                                           hint="Shortens the arm motions together; simulator only, the robot is "
                                                "unchanged. Hand open / close times stay")
            with g.add_folder("Move the blue spheres (test)", expand_by_default=False):
                g.add_markdown("On: arrows on the blue spheres. Drag one and release: recalculated at that point "
                               "(the robot's IK and checks; unreachable or too-close points are refused). Small grey "
                               "spheres = the robot's points before moving.")
                self.cb_edit = g.add_checkbox("Drag the blue spheres", False)
                self.cb_auto = g.add_checkbox("Recalculate on release", True)
                self.bt_pts_reset = g.add_button("Back to the robot's points")
                self.md_edit = g.add_markdown("")
            self.cb_retry = g.add_checkbox("Also show the motion after a missed grasp", False,
                                           hint="Open the fingers → move aside → grasp the same bag again → missed again "
                                                "→ open → rest pose (as POTATO_SL_RETRIES 1; working-folder code only)")
            with g.add_folder("Non-stop motion (test)", expand_by_default=False):
                g.add_markdown("Change how the arm stops at waypoints (simulator only). \"No wait\" alone keeps the "
                               "total time (it moves slower); combine with \"pass through\", \"no 0.5 s start\" or the "
                               "time scale to shorten it.")
                self.cb_motion = {}
                self._motion_box = g.add_folder("Options", expand_by_default=True)
            with g.add_folder("Finger angles and forces (test)", expand_by_default=False):
                g.add_markdown("Six angles, comma-separated: little, ring, middle, index, thumb bend, thumb rotation "
                               "(0–1000, 1000 = open). Force = the finger force limit (set_all_finger_forces); the PC "
                               "does not simulate contact, so force only shows in the settings and the chart.")
                self.hand_in = {}
                self._hand_box = g.add_folder("Settings", expand_by_default=True)
                self.bt_hand_reset = g.add_button("Back to the robot's settings")
            self.bt_run = g.add_button("Calculate", color="blue",
                                       hint="The robot's calculation; result, motion and timing chart (the robot does "
                                            "not move)")
        with g.add_folder("5. Playback and timing chart"):
            g.add_markdown("**Red vertical line = now.** Move \"Time\": the line and the robot move together. Top: plan "
                           "(dark blue = arm moves, light blue = waits, orange = hand). Middle: the robot's record. "
                           "Bottom: closest distance to the table (cm). Chart labels are in Japanese.")
            self.img = g.add_image(np.full((10, 10, 3), 255, np.uint8), format="jpeg", jpeg_quality=75)
            self.sl_t = g.add_slider("Time s", 0.0, 1.0, 0.02, 0.0)
            self.bt_play = g.add_button("Play / stop")
            self.dd_speed = g.add_dropdown("Playback speed", list(SPEEDS), initial_value="1x")
            self.md_now = g.add_markdown("")
            self.bt_chart = g.add_button("Show the timing chart full size")
        self.md_points = g.add_markdown("")
        with g.add_folder("6. Result"):
            self.md_res = g.add_markdown("(press Calculate)")
        with g.add_folder("7. Export summary"):
            self.bt_brief = g.add_button("Export summary (studio/slide_grasp/out/brief_*)")
            self.md_brief = g.add_markdown("")

        self.bt_load.on_click(lambda _: self._bg(self.load_selected))
        self.bt_pull.on_click(lambda _: self._bg(self.pull))
        self.bt_run.on_click(lambda _: self._bg(self.run))
        self.cb_retry.on_update(lambda _: self._bg(self.run) if self.loaded else None)
        self.bt_play.on_click(lambda _: self.toggle_play())
        self.bt_chart.on_click(lambda e: self.show_chart(e.client))
        self.sl_t.on_update(lambda _: setattr(self, "_want_t", float(self.sl_t.value)))
        self.bt_brief.on_click(lambda _: self._bg(self.brief))
        self.dd_arm.on_update(lambda _: self.update_tags())
        self.n_raise.on_update(lambda _: self.update_tags())
        self.cb_edit.on_update(lambda _: self.draw_gizmos())
        self.bt_pts_reset.on_click(lambda _: self._bg(self.reset_points))
        self.bt_hand_reset.on_click(lambda _: self.reset_hand())
        self.show_overrides()
        self.g = g
        threading.Thread(target=self._start, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    # ── starting the simulator (in the background: the editor opens at once) ──
    def _start(self) -> None:
        if not self.sim.available:
            self.md_avail.content = tr("**Not available:** no humanoid-g1 checkout. Set G1SIM_HUMANOID_REPO, put "
                                       "humanoid-g1 next to this repo, or mount the robot at ~/robot.",
                                       "**使えません：** humanoid-g1 が見つかりません。G1SIM_HUMANOID_REPO を設定するか、"
                                       "このリポジトリの隣に humanoid-g1 を置くか、ロボットを ~/robot にマウントしてください。")
            return
        self.md_avail.content = tr("Starting the simulator ...", "シミュレーターを起動しています ...")
        try:
            self.info = self.sim.call("hello")
            self._build_fields()
            self.records = self.sim.call("records")
        except SimError as e:
            self.md_avail.content = tr("**Simulator error:** `{e}`", "**シミュレーターのエラー：** `{e}`", e=e)
            return
        self.md_avail.content = tr("humanoid-g1: `{p}`", "humanoid-g1：`{p}`", p=self.info["humanoid_repo"])
        self._set_records()
        first = next((r for r in self.records if r.get("result") == "OK"), self.records[0] if self.records else None)
        if first:
            self.dd_rec.value = first["name"]

    def _build_fields(self) -> None:
        g, info = self.g, self.info
        with self.rec_box:
            for f in info["rec_fields"]:
                self.n[f["key"]] = g.add_number(tr("{en} [{t}]", "{ja} ［{tj}］", en=FIELD_EN[f["key"]], t="manual",
                                                   ja=f["label_ja"], tj="手入力"), f["value"], step=f["step"],
                                                hint=i18n.Text(f["source_ja"], f["source_ja"]))
        with self.est_box:
            for f in info["est_fields"]:
                tag = {"推定": "estimated", "手入力": "manual"}.get(f["tag_ja"], "manual")
                self.n[f["key"]] = g.add_number(tr("{en} [{t}]", "{ja} ［{tj}］", en=FIELD_EN[f["key"]], t=TAG[tag][0],
                                                   ja=f["label_ja"], tj=f["tag_ja"]), f["value"], step=f["step"],
                                                hint=tr(EST_HINT_EN[f["key"]], f["hint_ja"]))
        for h in self.n.values():
            h.on_update(lambda _: self.draw_scene())
        with self._motion_box:
            for k, ja in info["motion_options"].items():
                self.cb_motion[k] = g.add_checkbox(i18n.Text(MOTION_EN.get(k, k), info["motion_short"].get(k, ja)), False,
                                                   hint=i18n.Text(MOTION_EN.get(k, k), ja))
        with self._hand_box:
            for key, en, ja in HAND_STEPS:
                ang, f = info["hand_default"][key]
                t = g.add_text(tr("{en} angles", "{ja} 角度", en=en, ja=ja), ",".join(str(a) for a in ang))
                n = g.add_number(tr("{en} force", "{ja} 力", en=en, ja=ja), f, step=50)
                t.on_update(lambda _: self.update_tags())
                n.on_update(lambda _: self.update_tags())
                self.hand_in[key] = (t, n)
        if not info["wt_available"]:
            self.dd_code.options = [CODE_OPTS["pc"], CODE_OPTS["record"]]

    def _set_records(self) -> None:
        names = [r["name"] for r in self.records] or ["(no records yet)"]
        self.dd_rec.options = names
        self.dd_rec.value = names[0]

    @staticmethod
    def _bg(fn) -> None:
        threading.Thread(target=fn, daemon=True).start()

    # ── record, scene ──
    def pull(self) -> None:
        self.md_pull.content = tr("Fetching from the robot ...", "ロボットから取ってきています ...")
        try:
            r = self.sim.call("pull_records")
        except SimError as e:
            self.md_pull.content = tr("Could not fetch: `{e}`", "取ってこられませんでした：`{e}`", e=e)
            return
        self.records = r["records"]
        self._set_records()
        self.md_pull.content = tr("{last}<br>{n} records; the newest ({name}) is selected: Load record to use it.",
                                  "{last}<br>{n} 件。一番新しい {name} を選びました。「記録を読む」で使います。",
                                  last=r["last"], n=len(self.records), name=self.dd_rec.value)

    def load_selected(self) -> None:
        rec = next((r for r in self.records if r["name"] == self.dd_rec.value), None)
        if not rec:
            self.md_res.content = tr("No record selected", "記録が選ばれていません")
            return
        try:
            L = self.sim.call("load", path=rec["path"])
        except SimError as e:
            self.md_res.content = tr("Could not load: `{e}`", "読めませんでした：`{e}`", e=e)
            return
        self.loaded = L
        self._loading = True
        for k, v in L["values"].items():
            if k in self.n:
                self.n[k].value = v
        self._loading = False
        self.dd_arm.value = L["arm"]
        if L["raise_deg"] is not None:
            self.n_raise.value = float(L["raise_deg"])
        for key, (t, n) in self.hand_in.items():
            ang, f = L["hands"][key]
            t.value, n.value = ",".join(str(a) for a in ang), f
        if L["needs_record_code"] and self.dd_code.value == CODE_OPTS["pc"]:
            self.dd_code.value = CODE_OPTS["record"]     # the record's test settings exist only in its own code
        self.overrides = {}
        self.show_overrides()
        self.set_view(True)
        self.draw_scene()
        self.run()

    def values(self) -> dict:
        return {k: float(h.value) for k, h in self.n.items()}

    def update_tags(self) -> None:
        """[record] / [changed] / [assumed] after each record field; [as on the robot] / [changed] for the fingers."""
        if not self.info:
            return
        rv = (self.loaded or {}).get("rec_vals")
        for f in self.info["rec_fields"]:
            h, v = self.n[f["key"]], float(self.n[f["key"]].value)
            if rv is None:
                tag, hint = "manual", i18n.Text(f["source_ja"], f["source_ja"])
            elif f["key"] not in rv:
                tag = "assumed"
                hint = tr("{s}. Not in this record: an assumed value", "{s}。この記録には無かったので仮の値", s=f["source_ja"])
            else:
                tag = "record" if abs(v - rv[f["key"]]) < 5e-4 else "changed"
                hint = tr("{s}. The record's value {r}", "{s}。記録の値 {r}", s=f["source_ja"], r=rv[f["key"]])
            h.label = tr("{en} [{t}]", "{ja} ［{tj}］", en=FIELD_EN[f["key"]], t=TAG[tag][0], ja=f["label_ja"], tj=TAG[tag][1])
            h.hint = hint
        try:
            hands = self.hand_poses()
        except ValueError:
            hands = None
        for key, en, ja in HAND_STEPS:
            same = hands is not None and hands[key] == self.info["hand_default"][key]
            tag = TAG["same" if same else "changed"]
            t, n = self.hand_in[key]
            t.label = tr("{en} angles [{t}]", "{ja} 角度 ［{tj}］", en=en, t=tag[0], ja=ja, tj=tag[1])
            n.label = tr("{en} force [{t}]", "{ja} 力 ［{tj}］", en=en, t=tag[0], ja=ja, tj=tag[1])
        if self.loaded:
            r = self.loaded
            for h, en, ja, now, recv in ((self.dd_arm, "Arm", "腕", self.dd_arm.value, r["arm"]),
                                         (self.n_raise, "raise_deg (wrist raise angle)", "raise_deg（手首を上げる角度）",
                                          float(self.n_raise.value), r["raise_deg"])):
                tag = TAG["manual" if recv is None else ("record" if now == recv else "changed")]
                h.label = tr("{en} [{t}]", "{ja} ［{tj}］", en=en, t=tag[0], ja=ja, tj=tag[1])

    def hand_poses(self) -> dict:
        out = {}
        for key, en, ja in HAND_STEPS:
            t, n = self.hand_in[key]
            ang = [int(round(float(a))) for a in str(t.value).replace("、", ",").split(",") if a.strip()]
            if len(ang) != 6 or not all(0 <= a <= 1000 for a in ang):
                raise ValueError(f"{en}: six numbers 0-1000 ({t.value})")
            out[key] = [ang, int(n.value)]
        return out

    def reset_hand(self) -> None:
        if not self.info:
            return
        for key, (t, n) in self.hand_in.items():
            ang, f = self.info["hand_default"][key]
            t.value, n.value = ",".join(str(a) for a in ang), f
        self.update_tags()

    def draw_scene(self) -> None:
        if self._loading or not self.info:
            return
        self.update_tags()
        try:
            s = self.sim.call("scene", values=self.values())
        except SimError as e:
            self.md_now.content = tr("Scene error: `{e}`", "場面のエラー：`{e}`", e=e)
            return
        sc = self.app.server.scene
        self._root()
        sc.add_mesh_simple(f"{self.ROOT}/table", np.array(s["table"][0]), np.array(s["table"][1]),
                           color=(200, 170, 120), opacity=0.85, flat_shading=True)
        sc.add_mesh_simple(f"{self.ROOT}/bag", np.array(s["bag"][0]), np.array(s["bag"][1]),
                           color=(240, 240, 245), flat_shading=True)
        if s["changed_since_calc"]:
            self.md_now.content = tr("**Scene changed: press Calculate** to recalculate (playback shows the previous scene)",
                                     "**場面を変えました。「計算する」で計算し直します**（今の再生は前の場面の物）")

    # ── 3D view ──
    def _root(self):
        """The simulator's floor frame under the editor's: floors at the same height (editor origin = pelvis)."""
        if getattr(self, "_root_frame", None) is None:
            self._root_frame = self.app.server.scene.add_frame(self.ROOT, show_axes=False,
                                                               position=(0.0, 0.0, -float(config.PELVIS_HEIGHT)),
                                                               visible=self.view)
        return self._root_frame

    def _ensure_robot(self) -> None:
        if self.urdf is not None or not self.info:
            return
        import yourdfpy
        from viser.extras import ViserUrdf
        u = yourdfpy.URDF.load(self.info["light_urdf"], mesh_dir=self.info["models"], build_scene_graph=True,
                               load_meshes=True)
        self._root()
        self.app.server.scene.add_frame(f"{self.ROOT}/robot", show_axes=False, position=(0.0, 0.0, self.info["base_z"]))
        self.urdf = ViserUrdf(self.app.server, u, root_node_name=f"{self.ROOT}/robot")
        try:
            self.urdf.update_cfg(np.array(self.sim.call("idle_cfg")))
        except SimError:
            pass

    def set_view(self, on: bool) -> None:
        """The 3D view shows this tab's scene (on) or the arm editor's (off). Never both with the Whole body view."""
        app = self.app
        if on and getattr(app.wbp, "view", False):
            app.wbp._set_view(False)
        if on == self.view:
            return
        self.view = on
        if bool(self.view_cb.value) != on:
            self.view_cb.value = on
        if on:
            self._ensure_robot()
        self._root().visible = on
        app.robot_frame.visible = not on
        for h in app.arm_groups + [app.gizmo, app.tcp_marker, app.ball]:
            h.visible = not on
        for h in list(getattr(app, "_scene_nodes", {}).values()):
            h.visible = not on
        if not on:
            app._draw_scene()
            app._refresh(move_gizmo=True)
        self.draw_gizmos()

    # ── calculation ──
    def run(self) -> None:
        if not self.info:
            return
        with self._lock:
            self.playing = False
            self.md_res.content = tr("Calculating ...", "計算中 ...")
            try:
                hands = self.hand_poses()
            except ValueError as e:
                self.md_res.content = tr("Finger settings: {e}", "指の設定：{e}", e=e)
                return
            code = next((k for k, v in CODE_OPTS.items() if v == self.dd_code.value), "pc")
            scale = next((s for s in SCALES if scale_label(s) == self.dd_scale.value), 1.0)
            try:
                r = self.sim.call("simulate", values=self.values(), arm=self.dd_arm.value,
                                  raise_deg=float(self.n_raise.value),
                                  start="record" if self.dd_start.value == START_OPTS[1] else "idle", code=code,
                                  scale=scale, motion={k: bool(cb.value) for k, cb in self.cb_motion.items()},
                                  hands=hands, points=dict(self.overrides), retry=bool(self.cb_retry.value),
                                  lang=self.app.lang.lang)
            except SimError as e:
                self.md_res.content = tr("Could not calculate: `{e}`", "計算できませんでした：`{e}`", e=e)
                return
            self.res = r
            from PIL import Image
            self.chart = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["chart_png"]))).convert("RGB"))
            self.draw_result()

    def draw_result(self) -> None:
        r, sc = self.res, self.app.server.scene
        self._ensure_robot()
        for h in self._marks:
            try:
                h.remove()
            except Exception:
                pass
        m = self._marks = []
        for k, p in r["plan_points"].items():
            m.append(sc.add_icosphere(f"{self.ROOT}/plan/{k}", radius=0.012, color=BLUE, position=tuple(p)))
            m.append(sc.add_label(f"{self.ROOT}/plan/{k}/label", k + (" [moved]" if k in r["points_moved"] else ""),
                                  position=(0, 0, 0.015)))
        for k, p in r["g1_points"].items():
            m.append(sc.add_icosphere(f"{self.ROOT}/g1_pt/{k}", radius=0.008, color=GRAY, opacity=0.6, position=tuple(p)))
        for k, p in r["actual_points"].items():
            m.append(sc.add_icosphere(f"{self.ROOT}/actual/{k}", radius=0.01, color=ORANGE, position=tuple(p)))
            m.append(sc.add_label(f"{self.ROOT}/actual/{k}/label", self.app.lang.t("measured {k}", "実測 {k}", k=k),
                                  position=(0, 0, -0.02)))
        if len(r["tip"]) > 1:
            tip = np.array(r["tip"])
            m.append(sc.add_line_segments(f"{self.ROOT}/tip_path", np.stack([tip[:-1], tip[1:]], 1), colors=BLUE,
                                          thickness=0.003))
        self.draw_gizmos()
        self.sl_t.max = max(r["t_max"], 0.02)
        self.sl_t.value = 0.0
        self._want_t, self._shown_t, self._cursor_x = 0.0, None, None
        if not r["ok"]:
            self.md_now.content = tr("Refused: no motion (the arm stays in its start pose)",
                                     "断られたので、動きはありません（腕は始めの姿勢のまま）")
            self._show(0.0)
        self.img.image = with_cursor(self.chart, r["chart_map"], 0.0)
        self.relang()

    def draw_gizmos(self) -> None:
        for h in self._gizmos:
            try:
                h.remove()
            except Exception:
                pass
        self._gizmos = []
        if not (self.res and self.view and self.cb_edit.value):
            return
        for k, p in self.res["plan_points"].items():
            h = self.app.server.scene.add_transform_controls(f"{self.ROOT}/edit/{k}", scale=0.12, disable_rotations=True,
                                                             position=tuple(p), depth_test=False)
            h.on_drag_end(lambda e, k=k: self.point_moved(k, e.target.position))
            self._gizmos.append(h)

    def point_moved(self, k, pos) -> None:
        self.overrides[k] = [round(float(c), 4) for c in pos]
        self.show_overrides()
        if self.cb_auto.value:
            self._bg(self.run)

    def show_overrides(self) -> None:
        if not self.overrides:
            self.md_edit.content = tr("Moved points: none (the robot's calculation)", "動かした点：なし（g1 の計算どおり）")
            return
        rows = "<br>".join(f"{k}: {v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}" for k, v in self.overrides.items())
        self.md_edit.content = tr("Moved points (x, y, z m):<br>{rows}", "動かした点（x, y, z m）：<br>{rows}", rows=rows)

    def reset_points(self) -> None:
        self.overrides = {}
        self.show_overrides()
        self.run()

    # ── texts that depend on the language ──
    def relang_chart(self) -> None:
        """After an EN | JP switch: the texts, and the timing chart drawn again in the new language."""
        self.relang()
        if not self.res:
            return
        try:
            c = self.sim.call("chart", lang=self.app.lang.lang)
        except SimError:
            return
        if c:
            from PIL import Image
            self.res["chart_map"] = c["chart_map"]
            self.chart = np.asarray(Image.open(io.BytesIO(base64.b64decode(c["chart_png"]))).convert("RGB"))
            self._cursor_x = None
            t = float(self.sl_t.value)
            self.img.image = with_cursor(self.chart, c["chart_map"], t)

    def relang(self) -> None:
        if self.res:
            self.md_res.content = self.result_text()
            self.md_points.content = self.points_text()
            self._shown_t = None                  # the playback line is redrawn in the new language

    def points_text(self) -> i18n.Text:
        r = self.res
        (pre, hov), dz, ins, lift = r["rules"]["hover"], r["rules"]["lower"], r["rules"]["slide"], r["rules"]["lift"]
        rules = {"hover": (f"{pre*100:.0f} cm in front of the near edge, {hov*100:.0f} cm above the table",
                           f"手前の端の {pre*100:.0f} cm 手前・テーブル上 {hov*100:.0f} cm"),
                 "lower": (f"straight below hover, {dz*100:.0f} cm above the table (the thumb touches)",
                           f"hover の真下・テーブル上 {dz*100:.0f} cm（親指が触れる）"),
                 "slide": (f"{ins*100:.0f} cm past the near edge, parallel to the table",
                           f"手前の端から {ins*100:.0f} cm 奥・テーブル面に平行"),
                 "lift": (f"{lift*100:.0f} cm above slide", f"slide の {lift*100:.0f} cm 上"),
                 "side": ("outside the table's right edge (a reachable candidate)", "テーブルの右の端の外（候補から届く物を選ぶ）")}
        keys = [k for k in rules if k in r["plan_points"]]
        return i18n.Text("**How the blue spheres (waypoints) are chosen** (the robot's potato_slide_plan, from the bag "
                         "and table)<br>" + "<br>".join(f"{k}: {rules[k][0]}" for k in keys),
                         "**青い球（中継点）の決め方**（g1 の potato_slide_plan が袋とテーブルから計算）<br>" +
                         "<br>".join(f"{k}：{rules[k][1]}" for k in keys))

    def result_text(self) -> i18n.Text:
        r = self.res
        info = (self.loaded or {}).get("info") or {}
        commit = r["commit"] or ("current code" if r["code"] == "pc" else r["code"])
        start_en = "rest pose" if r["start_mode"] == "idle" else "hand position at the record's start"
        en, ja = [], []
        if info:
            en.append(f"Record **{info['name']}**: result {info['result']}, commit `{info['commit']}`, arm {info['arm']}, "
                      f"method {info['method']}" + (f"<br>refused on the robot: {info['refused']}" if info.get("refused") else ""))
            ja.append(f"記録 **{info['name']}**：結果 {info['result']}、commit `{info['commit']}`、腕 {info['arm']}、"
                      f"方式 {info['method']}" + (f"<br>g1 で断られた理由：{info['refused']}" if info.get("refused") else ""))
        en.append(f"Start pose: {start_en} · code: {commit} · calculated in {r.get('calc_s', '-')} s")
        ja.append(f"始める姿勢：{r['start']}　コード：{commit}　計算 {r.get('calc_s', '-')} s")
        if r["hands_changed"]:
            en.append("**Finger angles / forces changed** (not the robot's)")
            ja.append("**指の角度・力を変えた試し**（g1 とは違う）")
        if r["time_scale"] != 1.0:
            en.append(f"**Motion time {r['time_scale']}x test** (not the robot's; real tracking lag not included)")
            ja.append(f"**動作の時間 {r['time_scale']} 倍の試し**（g1 とは違う。実機の追従の遅れは入っていない）")
        if r["points_moved"]:
            en.append("**Moved blue spheres:** " + ", ".join(r["points_moved"]))
            ja.append("**青い球を動かした試し**：" + "、".join(r["points_moved"]))
        if not r["ok"]:
            en.append(f"### Refused (the robot's arm would not move either)\n`{r['reason']}`")
            ja.append(f"### 断られる（g1 でも腕は動かない）\n`{r['reason']}`")
            return i18n.Text("\n\n".join(en), "\n\n".join(ja))
        total = r["steps"][-1]["t1"]
        en.append(f"### Passes (route {r.get('pre_route')}) · total {total:.1f} s")
        ja.append(f"### 通る（経路 {r.get('pre_route')}）　合計 {total:.1f} s")
        rt = r.get("retry")
        if rt is not None:
            en.append("**After a missed grasp:** " + (f"refused on the way: {rt['refused']}" if rt.get("refused") else
                      "open → move aside → 2nd try → open → rest pose, all calculated"))
            ja.append("**つかみ損ねたときの動き**：" + (f"途中で断られた：{rt['refused']}" if rt.get("refused") else
                      "指を開く → 外側（side）へよける → 2 回目 → 指を開く → 休みの位置、まで計算した"))
        if r["motion"]:
            en.append("**Non-stop motion test:** " + ", ".join(MOTION_SHORT_EN.get(k, k) for k in r["motion"]))
            ja.append("**止まらない動きの試し**：" + "、".join(self.info["motion_short"].get(k, k) for k in r["motion"]))
        if r.get("baseline"):
            b = r["baseline"]
            en.append(f"As on the robot: {b['total']:.1f} s → this test {total:.1f} s ({total - b['total']:+.1f} s). "
                      f"Fastest arm joint {b['speed']:.2f} → {r['max_joint_speed']:.2f} rad/s")
            ja.append(f"g1 と同じ動き方なら {b['total']:.1f} s → この試し {total:.1f} s（{total - b['total']:+.1f} s）。"
                      f"腕の関節の一番速い所 {b['speed']:.2f} → {r['max_joint_speed']:.2f} rad/s")
        rows = {x["label"]: x for x in r["rows"]}
        te = ["| Stage | Time s | Moving / waiting s | Distance to table |", "|---|---|---|---|"]
        tj = ["| 段階 | 時刻 s | 動く / 止まる s | テーブルとの距離 |", "|---|---|---|---|"]
        hand_s = self.info["hand_s"]
        for s in r["steps"]:
            x = rows.get(s["label"], {})
            h = x.get("min_m")
            if h is None:
                he = hj = None
            else:
                warn = "⚠" if (h < WARN_M and not x.get("contact_ok")) else ""
                lift_e = f" (first {r['lift_skip_s']:.0f} s left out)" if s["key"] == "lift" else ""
                lift_j = f"（始めの {r['lift_skip_s']:.0f} s を除く）" if s["key"] == "lift" else ""
                he = f"{h*100:.1f} cm {x['link']} " + ("(may touch here)" if x.get("contact_ok") else warn) + lift_e
                hj = f"{h*100:.1f} cm {x['link']} " + ("（触れてよい段階）" if x.get("contact_ok") else warn) + lift_j
            mv = f"{s['moving_s']} / {s['still_s']}" if s["kind"] == "arm" else None
            mv_e, mv_j = (mv, mv) if mv else (f"(hand {hand_s})", f"（手 {hand_s}）")
            te.append(f"| {step_en(s['label'])} | {s['t0']:.1f}–{s['t1']:.1f} | {mv_e} | {he or 'not above'} |")
            tj.append(f"| {s['label']} | {s['t0']:.1f}〜{s['t1']:.1f} | {mv_j} | {hj or '上に無い'} |")
        en.append("\n".join(te))
        ja.append("\n".join(tj))
        rest = r.get("rest") or {}
        en.append("Return motion (after the slide): " + ("passes" if rest.get("ok") else f"refused `{rest.get('reason')}`"))
        ja.append("戻る動き（すべらせた後から）：" + ("通る" if rest.get("ok") else f"断られる `{rest.get('reason')}`"))
        en.append("Distances use the public model's part shapes (negative = inside the table top); stricter than the "
                  "robot's own check of the hand point only. The real hand can sink 1.5–4 cm.")
        ja.append("距離は公開モデルの部品の形で測った値（天板の中に入ると負）。手の基準点だけを見る g1 の確認より厳しめ。"
                  "実機の手は 1.5〜4 cm 沈むことがある。")
        return i18n.Text("\n\n".join(en), "\n\n".join(ja))

    # ── playback ──
    def toggle_play(self) -> None:
        if not self.res:
            self.md_now.content = tr("**Nothing to play:** press Calculate first", "**再生できる動きがない**：先に「計算する」を押す")
            return
        if not self.res["ok"]:
            self.md_now.content = tr("**Nothing to play:** the robot's calculation refuses this scene (see 6. Result)",
                                     "**再生できる動きがない**：この場面では g1 の計算で断られる（理由は「6. 結果」）")
            return
        self.playing = not self.playing
        if self.playing and self.sl_t.value >= self.sl_t.max - 1e-6:
            self.sl_t.value = 0.0
            self._want_t = 0.0
        elif self.playing:
            self._want_t = float(self.sl_t.value)

    def _loop(self) -> None:
        last = time.time()
        while True:
            time.sleep(0.05)
            now = time.time()
            try:
                if self.playing and self.res and self.res["ok"]:
                    sp = float(str(self.dd_speed.value).rstrip("x"))
                    t = min((self._want_t or 0.0) + (now - last) * sp, self.sl_t.max)
                    self._want_t = round(t, 2)
                    self.sl_t.value = self._want_t
                    if t >= self.sl_t.max:
                        self.playing = False
                last = now
                want = self._want_t
                if want is not None and want != self._shown_t and self.res and self.view:
                    self._shown_t = want
                    self._show(want)
            except Exception as e:                    # a drawing failure never stops playback for good
                print(f"[slide grasp] {e}")

    def _show(self, t: float) -> None:
        try:
            f = self.sim.call("frame", t=float(t))
        except SimError:
            return
        if not f:
            return
        self._tip = f.get("tip") or self._tip
        if self.urdf is not None:
            self.urdf.update_cfg(np.array(f["cfg"]))
        if self.chart is not None and self.res["ok"]:
            m = self.res["chart_map"]
            x = int(round(m["px"][0] + (m["off"] + t - m["xlim"][0]) / (m["xlim"][1] - m["xlim"][0]) * (m["px"][1] - m["px"][0])))
            if x != self._cursor_x:
                self._cursor_x = x
                self.img.image = with_cursor(self.chart, m, t)
        if not self.res["ok"]:
            return
        off = self.res["chart_map"].get("off", 0.0)
        s, c = f.get("step"), f.get("closest")
        se, sj = (step_en(s["label"]), s["label"]) if s else ("", "")
        en = f"**{t:.2f} s** (chart {t + off:.2f} s) {se}"
        ja = f"**{t:.2f} s**（チャート上 {t + off:.2f} s）　{sj}"
        sc = self.app.server.scene
        if c:
            sc.add_icosphere(f"{self.ROOT}/closest", radius=0.008, color=tuple(c["color"]), position=tuple(c["pt"]))
            en += f" · closest to the table: {c['link']} {c['h']*100:.1f} cm"
            ja += f"　テーブルに一番近い部品：{c['link']} {c['h']*100:.1f} cm"
        else:
            sc.add_icosphere(f"{self.ROOT}/closest", radius=0.001, color=GRAY, position=(0, 0, 0), visible=False)
            en += " · no part above the table"
            ja += "　テーブルの上に部品なし"
        self.md_now.content = i18n.Text(en, ja)

    def set_camera(self, client, name_en: str) -> None:
        """One of the simulator's camera presets for the client that clicked (its floor frame -> the editor's)."""
        if not self.info:
            return
        ja = next((j for j, e in VIEW_EN.items() if e == name_en), None)
        if ja == "手元":
            tip = np.array(self._tip if self._tip else (0.3, -0.12, 0.95), float)
            pos, look = tip + [0.25, -0.35, 0.2], tip
        elif ja in self.info["views"]:
            pos, look = (np.array(v, float) for v in self.info["views"][ja])
        else:
            return
        dz = np.array([0.0, 0.0, float(config.PELVIS_HEIGHT)])        # the simulator's floor is z = 0
        pos, look = shift_for_panel(pos - dz, look - dz, 0.37, client.camera.fov, client.camera.aspect)
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = tuple(float(c) for c in pos)       # position first: viser moves look_at with it
        client.camera.look_at = tuple(float(c) for c in look)

    def show_chart(self, client) -> None:
        lang = self.app.lang
        with client.gui.add_modal(lang.t("Timing chart", "タイミングチャート")) as modal:
            if self.chart is None:
                client.gui.add_markdown(lang.t("Not calculated yet: press Calculate in 4. Motion",
                                               "まだ計算していません。「4. 動作」の「計算する」を押してください"))
            else:
                client.gui.add_image(with_cursor(self.chart, self.res["chart_map"], float(self.sl_t.value)))
            client.gui.add_button(lang.t("Close", "閉じる")).on_click(lambda _: modal.close())

    def brief(self) -> None:
        if not self.res:
            self.md_brief.content = tr("Press Calculate first", "先に「計算する」を押してください")
            return
        out = os.path.join(config.ROOT, "studio", "slide_grasp", "out")
        try:
            r = self.sim.call("brief", out_dir=out)
        except SimError as e:
            self.md_brief.content = tr("Not exported: `{e}`", "書き出せませんでした：`{e}`", e=e)
            return
        md = os.path.splitext(r["json"])[0] + ".md"
        with open(md, "w", encoding="utf-8") as f:
            f.write(f"# {self.app.lang.t('Slide grasp simulation', 'slide 把持のシミュレーション結果')}\n\n"
                    f"{self.result_text().ja if self.app.lang.lang == 'ja' else str(self.result_text())}\n\n"
                    f"- {os.path.relpath(r['json'], config.ROOT)}\n- {os.path.relpath(r['chart'], config.ROOT)}\n")
        rel = os.path.relpath(md, config.ROOT)
        self.md_brief.content = tr("Exported: `{p}`", "書き出しました：`{p}`", p=rel)

    def close(self) -> None:
        self.sim.close()
