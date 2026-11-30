"""The slide-grasp simulator as a background process for the editor's Slide grasp tab.

Runs simcore (which puts pinocchio / pink / serial stand-ins on sys.path and changes into the humanoid-g1
checkout) away from the editor's own process. One request per line on stdin, one answer per line on stdout:

    {"id": 1, "cmd": "load", "args": {"path": "..."}}   ->   {"id": 1, "ok": true, "data": {...}}
                                                         or  {"id": 1, "ok": false, "error": "..."}

Everything the simulator prints goes to stderr, so stdout carries only answers. The calculation, the records,
the chart and the summary are the simulator's own code (simcore.py, app.py helpers); this file only keeps the
state between requests and turns results into plain data.
"""
import base64
import datetime
import io
import json
import os
import sys
import threading
import traceback

_OUT = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)   # answers only
sys.stdout = sys.stderr                                                               # prints -> stderr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                   # noqa: E402
import simcore                                       # noqa: E402  (stand-ins + chdir into humanoid-g1)
import app as sim_app                                # noqa: E402  (helpers only; no server is started)
import matplotlib.pyplot as plt                      # noqa: E402
import matplotlib.figure                             # noqa: E402
import matplotlib.text                               # noqa: E402
import matplotlib.ticker                             # noqa: E402
from labels_en import chart_en                       # noqa: E402

# Japanese chart labels on Linux: Noto CJK first (the simulator lists Windows fonts)
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Noto Sans CJK TC", "IPAexGothic", "Yu Gothic", "Meiryo",
                               "MS Gothic", "sans-serif"]

CODE_KEYS = {"pc": "PC の今のコード", "record": "記録の commit", "wt": sim_app.WT_LABEL}


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON: {type(o).__name__}")


class Session:
    def __init__(self):
        self.body = simcore.Body()
        self.hand_default = simcore.hand_poses_default()
        self.aa_cache = {}
        self.rec = None
        self.rec_vals = None
        self.res = None
        self.cl = None
        self.chart_img = None
        self.chart_map = None

    # ── info ──
    def hello(self):
        return {"humanoid_repo": simcore.REPO, "base_z": simcore.BASE_Z, "hand_s": simcore.HAND_S,
                "table_thick": simcore.TABLE_THICK,
                "rec_fields": [{"key": k, "label_ja": l, "value": v, "step": s, "source_ja": src}
                               for k, l, v, s, src in sim_app.REC_FIELDS],
                "est_fields": [{"key": k, "label_ja": l, "value": v, "step": s, "tag_ja": src[0], "hint_ja": src[1]}
                               for k, l, v, s, src in sim_app.EST_FIELDS],
                "motion_options": dict(simcore.MOTION_OPTIONS), "motion_short": dict(sim_app.MOTION_SHORT),
                "time_scales": list(sim_app.TIME_SCALES.values()),
                "hand_default": {k: [list(a), f] for k, (a, f) in self.hand_default.items()},
                "hand_steps": [k for k, _ in sim_app.HAND_STEPS],
                "wt_available": os.path.exists(sim_app.WT_ARM_ACTIONS), "wt_path": sim_app.WT_ARM_ACTIONS,
                "light_urdf": self._light_urdf(), "models": simcore.MODELS,
                "views": {k: [list(p), list(l)] for k, (p, l) in sim_app.VIEWS.items()}}

    @staticmethod
    def _light_urdf():
        import build_model
        return build_model.OUT_LIGHT if os.path.exists(build_model.OUT_LIGHT) else build_model.build_light()

    def records(self):
        out = []
        for p in simcore.list_records():
            try:
                r = simcore.load_record(p)
                out.append({"name": os.path.basename(p), "path": p, "result": r.get("result"), "arm": r.get("arm")})
            except Exception as e:                                # a broken file stays visible, marked
                out.append({"name": os.path.basename(p), "path": p, "result": f"unreadable: {e}", "arm": None})
        return out

    def pull_records(self):
        """New records from the robot's arm server (GET only), via humanoid-g1's tools/pull_potato_logs.py."""
        import subprocess
        try:
            out = subprocess.run([sys.executable, os.path.join(simcore.REPO, "tools", "pull_potato_logs.py"), "--once"],
                                 cwd=simcore.REPO, capture_output=True, text=True, timeout=300,
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8"), encoding="utf-8", errors="replace")
            last = (out.stdout.strip().splitlines() or [out.stderr.strip()[-200:]])[-1]
            ok = out.returncode == 0
        except Exception as e:
            last, ok = str(e), False
        return {"ok": ok, "last": last, "records": self.records()}

    # ── record and scene ──
    def load(self, path):
        self.rec = simcore.load_record(path)
        t = simcore.table_simple(self.rec["table"])
        d = self.rec["det"]
        vals = {"near_x": t["near_x"], "far_x": t["far_x"], "y_min": t["y_min"], "y_max": t["y_max"],
                "z_near": t["z_near"], "tilt_x_deg": t["tilt_x_deg"], "tilt_y_deg": t["tilt_y_deg"],
                "bag_x": d["x"], "bag_y": d["y"], "bag_angle": d.get("angle_deg", 90.0),
                "bag_long": d.get("long_m", 0.19), "bag_short": d.get("short_m", 0.17), "bag_top": d["z"],
                "stand_dx": 0.0, "stand_dy": 0.0}
        far = self.rec["table"].get("far") or {}
        have = {"far_x": "a" in far, "y_min": "y_min" in far, "y_max": "y_max" in far,
                "bag_angle": "angle_deg" in d, "bag_long": "long_m" in d, "bag_short": "short_m" in d}
        self.rec_vals = {k: round(float(vals[k]), 4) for k, *_ in sim_app.REC_FIELDS if have.get(k, True)}
        self.res = self.cl = self.chart_img = None
        thumb = self.rec.get("thumb_bend")
        hands = {k: [list(a), f] for k, (a, f) in self.hand_default.items()}
        if thumb is not None:
            hands["thumb"][0][4] = int(thumb)
        r = self.rec
        return {"values": {k: round(float(v), 4) for k, v in vals.items()}, "rec_vals": self.rec_vals,
                "arm": r["arm"] if r["arm"] in ("right", "left") else "right", "raise_deg": r["raise_deg"],
                "hands": hands, "needs_record_code": bool(r.get("relax") or r.get("axis_min_ratio") is not None),
                "info": {"name": r["name"], "result": r["result"], "commit": r["commit"], "arm": r["arm"],
                         "method": r["method"], "refused": r.get("refused"),
                         "tries": {k: r[k] for k in ("relax", "axis_min_ratio", "thumb_bend") if r.get(k) is not None}}}

    def _scene_inputs(self, v):
        """Panel values -> the robot's (det, table); unchanged table values keep the record's own table."""
        table = simcore.table_from_simple(v["near_x"], v["far_x"], v["y_min"], v["y_max"], v["z_near"],
                                          v["tilt_x_deg"], v["tilt_y_deg"])
        if self.rec:
            t = simcore.table_simple(self.rec["table"])
            if all(abs(v[k] - t[k]) < 1e-3 for k in ("near_x", "far_x", "y_min", "y_max", "z_near", "tilt_x_deg", "tilt_y_deg")):
                table = json.loads(json.dumps(self.rec["table"]))
        base = dict(self.rec["det"]) if self.rec else {"axis_confident": True, "source": "manual"}
        a = np.radians(v["bag_angle"])
        det = dict(base, x=v["bag_x"], y=v["bag_y"], z=v["bag_top"], angle_deg=v["bag_angle"],
                   long_m=v["bag_long"], short_m=v["bag_short"])
        if abs(v["bag_angle"] - float(base.get("angle_deg", -999))) > 1e-6:
            det["axis"] = [float(np.cos(a)), float(np.sin(a))]
        return simcore.shift_scene(det, table, v["stand_dx"], v["stand_dy"])

    def scene(self, values):
        det, table = self._scene_inputs(values)
        vt, ft = sim_app.slab_mesh(simcore.table_corners(table), float(values["thick"]))
        vb, fb = sim_app.bag_mesh(det, table)
        changed = bool(self.res) and (det != self.res.get("det") or table != self.res.get("table"))
        return {"table": [np.asarray(vt).tolist(), np.asarray(ft).tolist()],
                "bag": [np.asarray(vb).tolist(), np.asarray(fb).tolist()], "changed_since_calc": changed}

    # ── calculation ──
    def _aa(self, code):
        import asyncio
        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(asyncio.new_event_loop())
        if code == "wt":
            if "wt" not in self.aa_cache:
                import importlib.util
                spec = importlib.util.spec_from_file_location("arm_actions_wt", sim_app.WT_ARM_ACTIONS)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.aa_cache["wt"] = mod
            return self.aa_cache["wt"], CODE_KEYS["wt"]
        commit = self.rec["commit"] if (code == "record" and self.rec) else None
        if commit not in self.aa_cache:
            self.aa_cache[commit] = simcore.slide_sim.load_arm_actions(commit)
        return self.aa_cache[commit], commit

    def _chart(self, lang):
        """The simulator's timing chart; in English, every text on it is swapped just before it is saved (the
        layout, and so the time -> pixel map, stay the simulator's)."""
        orig = matplotlib.figure.Figure.savefig

        def savefig(fig, *a, **kw):
            if lang == "en":
                for ax in fig.axes:                      # tick labels come back from their formatter at save
                    for axis in (ax.xaxis, ax.yaxis):
                        fmt = axis.get_major_formatter()
                        if isinstance(fmt, matplotlib.ticker.FixedFormatter):        # older matplotlib
                            fmt.seq = [chart_en(x) for x in fmt.seq]
                        elif isinstance(fmt, matplotlib.ticker.FuncFormatter):       # 3.10: set_ticklabels
                            fmt.func = (lambda f: lambda x, pos=None: chart_en(str(f(x, pos))))(fmt.func)
                for t in fig.findobj(matplotlib.text.Text):
                    s = t.get_text()
                    if s:
                        t.set_text(chart_en(s))
            return orig(fig, *a, **kw)
        matplotlib.figure.Figure.savefig = savefig
        try:
            return sim_app.chart_image(self.res, self.cl, self.rec, with_map=True)
        finally:
            matplotlib.figure.Figure.savefig = orig

    def chart(self, lang="en"):
        """The last calculation's timing chart in `lang` (PNG, base64) and its time -> pixel map."""
        if not self.res:
            return None
        self.chart_img, self.chart_map = self._chart(lang)
        buf = io.BytesIO()
        import PIL.Image
        PIL.Image.fromarray(self.chart_img).save(buf, format="PNG")
        return {"chart_png": base64.b64encode(buf.getvalue()).decode(), "chart_map": self.chart_map}

    def simulate(self, values, arm, raise_deg, start, code, scale, motion, hands, points, retry, lang="en"):
        det, table = self._scene_inputs(values)
        aa, commit = self._aa(code)
        q0, how = simcore.start_q("record" if start == "record" else "idle", self.rec, arm, aa)
        hand_poses = {k: (list(map(int, a)), int(f)) for k, (a, f) in hands.items()}
        mir = arm == "left"
        plan_pts = {k: [v[0], -v[1] if mir else v[1], v[2]] for k, v in (points or {}).items()}
        rx = {"relax": self.rec.get("relax"), "axis_min_ratio": self.rec.get("axis_min_ratio")} if self.rec else {}
        mot = {k: True for k, on in (motion or {}).items() if on}
        res = simcore.simulate_slide(aa, det, table, raise_deg=float(raise_deg), arm=arm, q0=q0, time_scale=float(scale),
                                     hand_poses=hand_poses, motion=mot, points=plan_pts, retry=bool(retry), **rx)
        res["time_scale"] = float(scale)
        if res["ok"] and (mot or float(scale) != 1.0):
            with simcore.slide_sim.quiet():
                base = simcore.simulate_slide(aa, det, table, raise_deg=float(raise_deg), arm=arm, q0=q0,
                                              hand_poses=hand_poses, with_rest=False, **rx)
            if base["ok"]:
                res["baseline"] = {"total": base["steps"][-1]["t1"], "speed": base["max_joint_speed"]}
        res["start"], res["commit"], res["det"], res["table"] = how, commit, det, table
        res["start_mode"], res["code"] = start, code
        cl = None
        if res["ok"]:
            cl = simcore.clearance_series(self.body, res, table, thick=float(values["thick"]))
            res["clearance_rows"] = simcore.summarize_clearance(res, cl)
        self.res, self.cl = res, cl
        self.chart_img, self.chart_map = self._chart(lang)
        return self._result(aa)

    def _result(self, aa):
        res, cl = self.res, self.cl
        mir = bool(res["plan"].get("mirrored"))
        disp = lambda p: [float(p[0]), -float(p[1]) if mir else float(p[1]), float(p[2])]
        pts = {k: disp(p) for k, p in (res["plan"].get("points") or {}).items()}
        g1_pts = {k: disp(p) for k, p in (res["plan"].get("points_g1") or {}).items() if k in res.get("points", {})}
        rp = ((res.get("check") or {}).get("raise") or {}).get("point") or res.get("points", {}).get("side")
        if rp:
            pts["side"] = disp(rp)
        rec_arm = self.rec["arm"] if self.rec else res["arm"]
        hov = ((res.get("check") or {}).get("raise") or {}).get("hover_above_table_m")
        hov = aa.POTATO_SL_HOVER_M if hov is None else hov
        buf = io.BytesIO()
        import PIL.Image
        PIL.Image.fromarray(self.chart_img).save(buf, format="PNG")
        steps = [{k: v for k, v in s.items() if k != "segments"} for s in res["steps"]]
        return {"ok": res["ok"], "reason": res.get("reason"), "arm": res["arm"], "t_max": float(res["t"][-1]) if res["ok"] else 0.0,
                "steps": steps, "pre_route": res.get("pre_route"), "rows": res.get("clearance_rows", []),
                "rest": res.get("rest"), "baseline": res.get("baseline"), "motion": sorted(res.get("motion") or []),
                "time_scale": res["time_scale"], "points_moved": sorted((res.get("points") or {}).keys()),
                "hands_changed": bool(res.get("hand_poses")) and res["hand_poses"] != self.hand_default,
                "retry": res.get("retry"), "start": res["start"], "start_mode": res["start_mode"],
                "code": res["code"], "commit": res["commit"], "calc_s": res.get("calc_s"),
                "max_joint_speed": res.get("max_joint_speed"),
                "plan_points": pts, "g1_points": g1_pts, "actual_points": simcore.actual_points(self.rec, rec_arm),
                "tip": cl["tip"] if cl else [], "q_start": np.asarray(res["q_start"]).tolist(),
                "rules": {"hover": [aa.POTATO_SL_PRE_M, hov], "lower": res["plan"].get("touch_dz", aa.POTATO_SL_TOUCH_DZ),
                          "slide": aa.POTATO_SL_INSERT_M, "lift": aa.POTATO_SL_LIFT_M},
                "lift_skip_s": simcore.LIFT_SKIP_S, "contact_ok": list(simcore.TABLE_CONTACT_OK),
                "chart_png": base64.b64encode(buf.getvalue()).decode(), "chart_map": self.chart_map}

    def frame(self, t):
        """The robot's pose and the closest part to the table at time t of the last calculation."""
        res, cl = self.res, self.cl
        if not res:
            return None
        if not res["ok"]:
            return {"cfg": self.body.cfg(np.array(res["q_start"]), [1000] * 6, res["arm"]).tolist(), "step": None}
        n = int(np.clip(np.searchsorted(res["t"], t), 0, len(res["t"]) - 1))
        out = {"cfg": self.body.cfg(res["q"][n], res["hand"][n], res["arm"]).tolist(), "step": None, "closest": None}
        s = simcore.step_at(res, t)
        if s:
            out["step"] = {"label": s["label"], "key": s["key"]}
        if cl and cl["t"]:
            k = int(np.argmin(np.abs(np.array(cl["t"]) - t)))
            out["tip"] = cl["tip"][k]
            if cl["h"][k] is not None:
                ok = bool(s) and s["key"] in simcore.TABLE_CONTACT_OK
                out["closest"] = {"h": cl["h"][k], "link": cl["link"][k], "pt": cl["pt"][k],
                                  "color": list(sim_app.color_for(cl["h"][k], ok))}
        return out

    def idle_cfg(self):
        return self.body.cfg(simcore.slide_sim.idle_q29(), [1000] * 6).tolist()

    def brief(self, out_dir):
        """The summary files (simulator format, Japanese) for the last calculation."""
        res = self.res
        if not res:
            return None
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        s = simcore.summary(res, res.get("clearance_rows"))
        s.update(start=res["start"], commit=res["commit"], record=self.rec["name"] if self.rec else None,
                 bag=res["det"], table=res["table"])
        jpath = os.path.join(out_dir, f"brief_{stamp}.json")
        json.dump(s, open(jpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        import PIL.Image
        cpath = os.path.join(out_dir, f"brief_{stamp}_chart.png")
        PIL.Image.fromarray(self.chart_img).save(cpath)
        return {"json": jpath, "chart": cpath}


def main():
    sess = None
    lock = threading.Lock()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id, cmd, args = req.get("id"), req["cmd"], req.get("args") or {}
            with lock:
                if sess is None:
                    sess = Session()
                if cmd == "quit":
                    break
                fn = getattr(sess, cmd, None)
                if cmd.startswith("_") or not callable(fn):
                    raise ValueError(f"unknown command {cmd}")
                data = fn(**args)
            msg = {"id": req_id, "ok": True, "data": data}
        except Exception as e:
            traceback.print_exc()
            msg = {"id": req_id, "ok": False, "error": f"{type(e).__name__}: {e}"}
        _OUT.write(json.dumps(msg, default=_jsonable, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
