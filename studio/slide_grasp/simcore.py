"""G1 シミュレーターの計算部分（画面なしでも動く）。ロボットは動かさない。

G1 のプログラム（upper_body/arm_actions.py）をそのまま呼ぶ：
  potato_slide_plan / potato_slide_solve      中継点と IK、断る判断
  PotatoSlideMove                              G1 が register_actions に渡す動作列（偽のロボットで受け取る）
  register_actions                             同上（偽のロボットの target_positions_ などに入る）
受け取った動作列を arm_control_3.LowCmdWrite と同じ式（sigmoid の補間）で 50 Hz の指令の動きにする。
各段階は、前の段階の終わりの角度（計算値）から始める。

コマンドで使う（リポジトリの一番上で）：
  python .local-docs/g1sim/simcore.py --record .local-docs/g1_records/pg_20261030_201759_274.json
  python .local-docs/g1sim/simcore.py --x 0.40 --y -0.10 --arm right --json
"""
import argparse
import asyncio
import glob
import inspect
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "sim")
sys.path.insert(0, SIM)
import slide_sim              # noqa: E402  （../sim の試作。sys.path と作業フォルダをリポジトリに合わせる）
import numpy as np            # noqa: E402

REPO = slide_sim.REPO
MODELS = os.path.join(HERE, "models")
URDF = os.path.join(MODELS, "g1_inspire.urdf")
BASE_Z = 0.8                  # 骨盤の高さ（G1 の計算と同じ前提）
DT = 0.02                     # 50 Hz（arm_control_3 の control_dt_）
HAND_S = 1.9                  # 手の動作 1 回の時間（推定。POTATO_SL_SETTLE_S 1.0 s の待ち＋通信など。G1 の記録 20:17 で 1.9〜2.1 s）
TABLE_THICK = 0.04            # 天板の厚さ（推定）。これより下の点はテーブルの下の空間として数えない
RECORD_DIRS = [os.path.join(REPO, ".local-docs", "g1_records"),
               os.path.join(os.path.expanduser("~"), "Documents", "G1_logs", "g1", "records")]

# slide 把持の流れ（server.py の _potato_grasp_slide_impl と同じ順番）
SLIDE_STEPS = [("hand", "open", "(1) 開く"), ("arm", "pre", "上げる→袋の手前の上"), ("hand", "thumb", "(2) 親指"),
               ("arm", "lower", "下ろす"), ("arm", "slide", "すべらせる"), ("hand", "close", "(3) 閉じる"),
               ("arm", "lift", "持ち上げ→運搬姿勢")]
LIFT_SKIP_S = 1.0             # 持ち上げの段階の始め（保持 0.5 s＋動き出し）は、テーブルとの距離の集計から外す
TABLE_CONTACT_OK = ("lower", "slide", "(2) 親指", "(3) 閉じる")   # 親指がテーブルに触れるのが正しい段階


# ---------------------------------------------------------------- 記録・場面
def list_records():
    """記録の一覧（新しい順）。同じ名前の記録が両方のフォルダにあれば、先のフォルダの物を使う"""
    out = {}
    for d in RECORD_DIRS:
        for p in glob.glob(os.path.join(d, "**", "pg_*.json"), recursive=True):
            out.setdefault(os.path.basename(p), p)
    return [out[k] for k in sorted(out, reverse=True)]


def load_record(path):
    d = json.load(open(path, encoding="utf-8"))
    slide = d.get("slide") or {}
    det = (d.get("plan") or {}).get("det")
    # 測ったままのテーブル（table_seen）。plan["table"] は左手のとき左右反転済みなので、そのまま渡すと二重に反転する
    sp = slide.get("plan") or {}
    table = sp.get("table_seen") or sp.get("table") or (d.get("plan") or {}).get("table")
    return {"path": path, "name": d.get("name") or os.path.basename(path), "raw": d, "det": det, "table": table,
            "arm": (d.get("plan") or {}).get("arm") or (d.get("query") or {}).get("arm") or "right",
            "method": (d.get("plan") or {}).get("method") or (d.get("query") or {}).get("method"),
            # raise_deg：G1 が実際に使った値（relax E で変えた場合も）。無ければ呼んだときの値
            "raise_deg": (slide.get("plan") or {}).get("raise_deg", (d.get("query") or {}).get("raise_deg")),
            "commit": (d.get("git") or {}).get("commit"),
            # 試しの設定（feature/potato-slide-ik-relax の ?relax=、?axis_min_ratio=、?thumb_bend=）
            "relax": (d.get("query") or {}).get("relax"), "axis_min_ratio": (d.get("query") or {}).get("axis_min_ratio"),
            "thumb_bend": (d.get("query") or {}).get("thumb_bend"),
            "timeline": d.get("timeline") or [], "slide": slide, "result": d.get("result"),
            "refused": slide.get("refused")}


def table_from_simple(near_x, far_x, y_min, y_max, z_near, tilt_x_deg, tilt_y_deg, y_center=None):
    """手で入れた値 → G1 の measure_table と同じ形の dict（potato_slide_plan に渡せる物）"""
    cx, cy = np.tan(np.radians(tilt_x_deg)), np.tan(np.radians(tilt_y_deg))
    yc = (y_min + y_max) / 2 if y_center is None else y_center
    c0 = z_near - cx * near_x - cy * yc
    return {"y_center": yc, "z_hint": z_near,
            "plane": {"c0": float(c0), "cx": float(cx), "cy": float(cy), "tilt_x_deg": tilt_x_deg, "tilt_y_deg": tilt_y_deg},
            "far": {"a": float(far_x), "b": 0.0, "y_min": float(y_min), "y_max": float(y_max)},
            "near_x": float(near_x), "seen_near_x": float(near_x), "near_from": "simulator (manual)"}


def table_simple(table):
    """G1 の table dict → 手で入れる値（画面の欄）"""
    p, far = table["plane"], table.get("far") or {}
    yc = table.get("y_center") or 0.0
    near_x = table["near_x"]
    return {"near_x": near_x, "far_x": far.get("a", near_x + 0.6) + far.get("b", 0.0) * yc,
            "y_min": far.get("y_min", -0.4), "y_max": far.get("y_max", 0.4),
            "z_near": p["c0"] + p["cx"] * near_x + p["cy"] * yc,
            "tilt_x_deg": float(np.degrees(np.arctan(p["cx"]))), "tilt_y_deg": float(np.degrees(np.arctan(p["cy"]))),
            "y_center": yc}


def shift_scene(det, table, dx, dy):
    """ロボットの立ち位置を (dx, dy) 動かす = 袋とテーブルを (-dx, -dy) ずらす（向きは変えない）"""
    if not dx and not dy:
        return det, table
    det = dict(det, x=det["x"] - dx, y=det["y"] - dy)
    t = json.loads(json.dumps(table))
    p = t["plane"]
    p["c0"] = p["c0"] + p["cx"] * dx + p["cy"] * dy
    t["near_x"] -= dx
    if t.get("seen_near_x") is not None:
        t["seen_near_x"] -= dx
    if t.get("y_center") is not None:
        t["y_center"] -= dy
    far = t.get("far") or {}
    if "a" in far:
        far["a"] = far["a"] - dx + far.get("b", 0.0) * dy
    for k in ("y_min", "y_max"):
        if k in far:
            far[k] -= dy
    return det, t


def plane_z(table, x, y):
    p = table["plane"]
    return p["c0"] + p["cx"] * x + p["cy"] * y


def table_corners(table):
    """テーブルの上面の 4 隅（手前右・手前左・奥左・奥右）"""
    far = table.get("far") or {}
    y0, y1 = far.get("y_min", -0.4), far.get("y_max", 0.4)
    xa = lambda y: far.get("a", table["near_x"] + 0.6) + far.get("b", 0.0) * y
    pts = [(table["near_x"], y0), (table["near_x"], y1), (xa(y1), y1), (xa(y0), y0)]
    return np.array([[x, y, plane_z(table, x, y)] for x, y in pts])


# ---------------------------------------------------------------- 偽のロボット
class CaptureRobot(slide_sim.FakeRobot):
    """register_actions の受け取り役。state は arm_control_3 の STATE_IDLE(2) / STATE_RUNNING(1)。"""

    def __init__(self, q29=None):
        super().__init__(q29)
        self.state = 2
        self.stopped_ = False
        self.time_ = 0.0

    def get_initial_action(self):
        """arm_control_3.get_initial_action と同じ：今の腕の角度（左 7、右 7、腰 3）を CurrentPosition で保つ"""
        q = self.q()
        cur = np.concatenate([q[15:22], q[22:29], q[12:15]])
        return self._ap.CurrentPosition(cur)


def arm17_to_q29(v, q_base):
    q = np.array(q_base, dtype=float)
    q[15:22], q[22:29], q[12:15] = v[0:7], v[7:14], v[14:17]
    return q


def _traj(r, alpha=5.0):
    """arm_control_3._traj と同じ式"""
    gamma = 1.0 / (1.0 + np.exp(alpha * 0.5))
    beta = 0.5 / (0.5 - gamma)
    z = 1.0 / (1.0 + np.exp(-alpha * (r - 0.5)))
    return np.clip((z - 0.5) * beta + 0.5, 0.0, 1.0)


# 止まらない動きの試し（シミュレーターだけ。G1 は変わらない）。どれも False が G1 と同じ
MOTION_OPTIONS = {"no_hold": "区間の終わりの待ちを無くす（区間の 85 % で着いて止まる → 100 % かけて着く）",
                  "pass_through": "中継点で止まらずに通り抜ける（段階の中の中継点をつないだ道を、始めと終わりだけ減速して進む）",
                  "no_initial": "段階の始めの 0.5 s（今の姿勢を保つだけ）を無くす"}


def expand(robot, opts=None):
    """register_actions で入った動作列 → 50 Hz の指令（arm_control_3.LowCmdWrite と同じ決め方）。
    opts：MOTION_OPTIONS の試し（{名前: True}）。無ければ G1 と同じ。
    戻り値：(時刻の配列, 17 個の関節の配列 N×17, 区間の一覧 [(始め, 動き終わり, 区間の終わり)])"""
    opts = opts or {}
    pos = [np.asarray(p, dtype=float) for p in robot.target_positions_]
    cum, act = list(robot.target_durations_), list(robot.action_durations_)
    lin = list(getattr(robot, "action_linear_", [False] * len(pos)))
    if opts.get("no_initial"):         # 先頭の CurrentPosition の保持（cum[0]）を無くす
        cum = [c - cum[0] for c in cum]
    if opts.get("no_hold") and not opts.get("pass_through"):   # 各区間：区間の長さいっぱいかけて着く
        act = [act[0]] + [cum[i + 1] - cum[i] for i in range(len(pos) - 1)]
    if opts.get("pass_through"):
        return _expand_pass_through(pos, cum, act, opts)
    ts = np.arange(DT, cum[-1] + 1e-9, DT)
    out = np.zeros((len(ts), 17))
    for n, t in enumerate(ts):
        for i, x in enumerate(cum[1:]):
            if x > t:
                r = (t - cum[i]) / act[i + 1]
                if not (i + 1 < len(lin) and lin[i + 1]):
                    r = _traj(r)
                ratio = float(np.clip(r, 0.0, 1.0))
                out[n] = ratio * pos[i + 1] + (1 - ratio) * pos[i]
                break
        else:
            out[n] = pos[-1]
    segs = [(0.0, 0.0, cum[0])]      # 先頭の CurrentPosition：今の姿勢を保つだけ（動かない）
    segs += [(cum[i], cum[i] + act[i + 1], cum[i + 1]) for i in range(len(pos) - 1)]
    return ts, out, segs


def _expand_pass_through(pos, cum, act, opts):
    """中継点を通り抜ける：段階の中の中継点を関節の空間で直線につないだ道を、段階全体で 1 回の sigmoid
    （始めと終わりだけ減速）で進む。区間の時間の割合は元の動作列のまま。待ちは無くす"""
    durs = [act[i + 1] for i in range(len(pos) - 1)]       # 動く時間だけ（待ちは無くす。no_hold の引き伸ばしは使わない）
    t0 = cum[0]
    knots = np.concatenate([[0.0], np.cumsum(durs)])
    T = float(knots[-1])
    ts = np.arange(DT, t0 + T + 1e-9, DT)
    out = np.zeros((len(ts), 17))
    for n, t in enumerate(ts):
        if t <= t0:
            out[n] = pos[0]
            continue
        tau = float(_traj((t - t0) / T)) * T
        i = int(np.clip(np.searchsorted(knots, tau, side="right") - 1, 0, len(durs) - 1))
        r = 0.0 if durs[i] <= 0 else np.clip((tau - knots[i]) / durs[i], 0.0, 1.0)
        out[n] = (1 - r) * pos[i] + r * pos[i + 1]
    return ts, out, [(0.0, 0.0, t0), (t0, t0 + T, t0 + T)]


def capture(aa, robot, coro_fn, *args, time_scale=1.0, opts=None):
    """G1 の async 関数（PotatoSlideMove など）を偽のロボットで回し、register_actions の中身を受け取る"""
    async def go():
        aa.lock = asyncio.Lock()      # import 時に作られた Lock は別のループの物なので作り直す
        await coro_fn(robot, *args)
    robot.target_positions_ = None
    asyncio.run(go())
    robot.state = 2
    if robot.target_positions_ is None:
        raise RuntimeError("register_actions が呼ばれなかった")
    if time_scale != 1.0:      # シミュレーターだけの試し：動作列の時間をまとめて縮める（G1 は変わらない）
        robot.target_durations_ = [float(x) * time_scale for x in robot.target_durations_]
        robot.action_durations_ = [float(x) * time_scale for x in robot.action_durations_]
    return expand(robot, opts)


def hand_cfg(v):
    """Inspire の 6 個の値（0〜1000、小指・薬指・中指・人差し指・親指の曲げ・親指の回転、1000 = 開く）→
    モデルの関節 6 個（親指の回転、親指の曲げ、人差し指、中指、薬指、小指）。見た目だけの近似。"""
    f = [1.0 - float(a) / 1000.0 for a in v]
    return [f[5] * 1.3, f[4] * 0.6, f[3] * 1.7, f[2] * 1.7, f[1] * 1.7, f[0] * 1.7]


def start_q(mode, rec=None, arm="right", aa=None):
    """計算を始める角度。mode: idle（休みの姿勢）/ record（記録の始めの手の位置に合う角度を IK で求める）"""
    q = slide_sim.idle_q29()
    if mode != "record" or not rec:
        return q, "休みの姿勢"
    at = (rec.get("slide") or {}).get("at_start") or {}
    if not at.get("tip_xyz"):
        return q, "休みの姿勢（記録に始めの手の位置が無い）"
    kin = slide_sim.g1_kin.NumpyKinematics()
    qm = q.copy()
    if arm == "left":      # 記録の左手の値は左右反転した座標。右腕として解いて左へ戻す
        for k in range(7):
            qm[22 + k] = aa._MIRROR_SIGNS[k] * q[15 + k]
    sol, err = kin.solve_right_arm_ik(qm, at["tip_xyz"], at["tip_rpy"])
    if arm == "left":
        for k in range(7):
            q[15 + k] = aa._MIRROR_SIGNS[k] * sol[k]
    else:
        q[22:29] = sol
    return q, f"記録の始めの手の位置 {np.round(at['tip_xyz'], 3).tolist()}（IK の残り {err*100:.1f} cm 相当）"


# ---------------------------------------------------------------- slide 把持
def hand_poses_default():
    """G1 の指の設定（hand_actions.POTATO_SL_POSES）：{段階: (角度 6 個, 力)}。角度は 0〜1000（1000 = 開く）、
    並びは 小指・薬指・中指・人差し指・親指の曲げ・親指の回転"""
    from upper_body import hand_actions
    wt = os.path.join(os.path.dirname(REPO), "humanoid-g1-slide-relax", "upper_body", "hand_actions.py")
    if os.path.exists(wt):       # G1 で試している作業フォルダの値（親指 500・650 など）を既定にする
        import importlib.util
        spec = importlib.util.spec_from_file_location("hand_actions_wt", wt)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            hand_actions = mod
        except Exception as e:   # 読めなければ PC の今のコードの値
            print(f"[sim] worktree hand_actions not loaded: {e}")
    return {k: (list(v[0]), int(v[1])) for k, v in hand_actions.POTATO_SL_POSES.items()}


def apply_points(aa, plan, points):
    """中継点を手で動かした試し：points = {名前: [x, y, z]}（計画の座標。左腕なら左右反転した座標）。
    hover の高さは G1 では候補（POTATO_SL_HOVER_CANDIDATES）から選ぶので、候補をその高さ 1 つにする。
    side は候補をその点 1 つにする。戻り値：元に戻す定数 {名前: 元の値}"""
    restore = {}
    for k, v in (points or {}).items():
        if k in ("hover", "lower", "slide", "lift"):
            plan["points"][k] = [float(c) for c in v]
        elif k == "side":
            plan["side_candidates"] = [[float(c) for c in v]]
    if "hover" in (points or {}) and hasattr(aa, "POTATO_SL_HOVER_CANDIDATES"):
        restore["POTATO_SL_HOVER_CANDIDATES"] = aa.POTATO_SL_HOVER_CANDIDATES
        aa.POTATO_SL_HOVER_CANDIDATES = (float(points["hover"][2]) - plan["z_table_at_lower"],)
    return restore


def simulate_slide(aa, det, table, raise_deg=None, arm="right", q0=None, with_rest=True, time_scale=1.0,
                   hand_poses=None, motion=None, points=None, relax=None, axis_min_ratio=None, retry=False):
    """slide 把持の流れを PC で回す。戻り値の dict：
    ok, reason, plan, check, steps（段階ごとの時刻）, t, q（N×29）, hand（N×6、Inspire の値）, rest（戻る動きの計算）
    relax / axis_min_ratio：G1 の ?relax= と ?axis_min_ratio= と同じ試し（その版のコードに potato_slide_relaxed が
    あるときだけ。無い版では無視）
    retry：つかみ損ねたときの動き（G1 の POTATO_SL_RETRIES）も続けて回す：指を開く → 手を外側へよける →
    同じ袋をもう一度つかむ → また損ねたとして指を開く → 休みの位置へ（その版のコードに to="side" があるときだけ）"""
    relaxed = getattr(aa, "potato_slide_relaxed", None)
    if relaxed is not None and (relax or axis_min_ratio is not None):
        with relaxed(relax or "", POTATO_SL_AXIS_MIN_RATIO=axis_min_ratio):
            res = simulate_slide(aa, det, table, raise_deg, arm, q0, with_rest, time_scale, hand_poses, motion, points,
                                 retry=retry)
        res["relax"] = {"relax": relax, "axis_min_ratio": axis_min_ratio}
        return res
    poses = hand_poses or hand_poses_default()       # 指の角度と力（試しで変えられる。既定は G1 と同じ）
    t_calc = time.time()
    kw = {"arm": arm} if "arm" in inspect.signature(aa.potato_slide_plan).parameters else {}
    plan = aa.potato_slide_plan(det, table=table, touch_dz=None, raise_deg=raise_deg, **kw)
    plan["points_g1"] = {k: list(v) for k, v in plan["points"].items()}     # G1 が決めた中継点（動かす前）
    restore = apply_points(aa, plan, points)
    robot = CaptureRobot(q0)
    res = {"ok": False, "reason": None, "plan": plan, "arm": arm, "steps": [], "q_start": robot.q().tolist(),
           "points": dict(points or {})}
    try:
        with slide_sim.quiet():
            solved = aa.potato_slide_solve(robot, plan)
    except RuntimeError as e:
        for k, v in restore.items():
            setattr(aa, k, v)
        res["reason"] = str(e)
        res["t"], res["q"], res["hand"] = np.zeros(1), robot.q()[None, :], np.full((1, 6), 1000.0)
        return res
    for k, v in restore.items():
        setattr(aa, k, v)
    res["check"] = solved["check"]
    res["pre_route"] = solved.get("pre_route")
    hand_now, force_now = [1000] * 6, None     # 休みの姿勢では指は開いている（arm_control_3 の STATE_IDLE）
    ts, qs, hs, fs, t0 = [], [], [], [], 0.0
    q_after_slide = None
    def hand_step(key, label):
        nonlocal hand_now, force_now, t0
        hand_now, force_now = list(poses[key][0]), poses[key][1]
        n = int(round(HAND_S / DT))
        t = t0 + DT * np.arange(1, n + 1)
        ts.append(t); qs.append(np.repeat(robot.q()[None, :], n, 0)); hs.append(np.repeat([hand_now], n, 0))
        fs.append(np.full(n, np.nan if force_now is None else force_now))
        res["steps"].append({"kind": "hand", "key": key, "label": label, "t0": t0, "t1": t0 + HAND_S,
                             "command": hand_now, "force": force_now})
        t0 += HAND_S

    def arm_step(key, label, fn, *args):
        nonlocal t0
        tt, v17, segs = capture(aa, robot, fn, *args, time_scale=time_scale, opts=motion)
        q = np.array([arm17_to_q29(v, robot.q()) for v in v17])
        ts.append(t0 + tt); qs.append(q); hs.append(np.repeat([hand_now], len(tt), 0))
        fs.append(np.full(len(tt), np.nan if force_now is None else force_now))
        moving = sum(b - a for a, b, _ in segs)
        res["steps"].append({"kind": "arm", "key": key, "label": label, "t0": t0, "t1": t0 + tt[-1],
                             "moving_s": round(moving, 2), "still_s": round(tt[-1] - moving, 2),
                             "segments": [(t0 + a, t0 + b, t0 + c) for a, b, c in segs]})
        robot.set_q(q[-1])
        t0 += tt[-1]

    for kind, key, label in SLIDE_STEPS:
        if kind == "hand":
            hand_now, force_now = list(poses[key][0]), poses[key][1]
            n = int(round(HAND_S / DT))
            t = t0 + DT * np.arange(1, n + 1)
            ts.append(t); qs.append(np.repeat(robot.q()[None, :], n, 0)); hs.append(np.repeat([hand_now], n, 0))
            fs.append(np.full(n, np.nan if force_now is None else force_now))
            res["steps"].append({"kind": kind, "key": key, "label": label, "t0": t0, "t1": t0 + HAND_S,
                                 "command": hand_now, "force": force_now})
            t0 += HAND_S
            continue
        args = (solved, key, plan) if key == "pre" else (solved, key)
        tt, v17, segs = capture(aa, robot, aa.PotatoSlideMove, *args, time_scale=time_scale, opts=motion)
        q = np.array([arm17_to_q29(v, robot.q()) for v in v17])
        ts.append(t0 + tt); qs.append(q); hs.append(np.repeat([hand_now], len(tt), 0))
        fs.append(np.full(len(tt), np.nan if force_now is None else force_now))
        moving = sum(b - a for a, b, _ in segs)
        res["steps"].append({"kind": kind, "key": key, "label": label, "t0": t0, "t1": t0 + tt[-1],
                             "moving_s": round(moving, 2), "still_s": round(tt[-1] - moving, 2),
                             "segments": [(t0 + a, t0 + b, t0 + c) for a, b, c in segs]})
        robot.set_q(q[-1])                     # 次の段階は、この段階の終わりの角度（計算値）から始める
        t0 += tt[-1]
        if key == "slide":
            q_after_slide = q[-1].copy()
    if retry and "to" in inspect.signature(aa.potato_slide_rest_solve).parameters:
        res["retry"] = {}
        try:
            hand_step("open", "つかみ損ね：指を開く")
            with slide_sim.quiet():
                aside = aa.potato_slide_rest_solve(robot, table, arm=arm, to="side")
            arm_step("aside", "手を外側へよける", aa.PotatoSlideRest, aside)
            res["retry"]["aside"] = aside["check"]
            plan2 = aa.potato_slide_plan(det, table=table, touch_dz=None, raise_deg=raise_deg, **kw)
            with slide_sim.quiet():
                solved2 = aa.potato_slide_solve(robot, plan2)
            res["retry"]["second"] = solved2["check"]
            for kind, key, label in SLIDE_STEPS:
                if kind == "hand":
                    hand_step(key, "2 回目 " + label)
                else:
                    arm_step(key, "2 回目 " + label, aa.PotatoSlideMove, *((solved2, key, plan2) if key == "pre" else (solved2, key)))
            hand_step("open", "2 回目も損ねた：指を開く")
            with slide_sim.quiet():
                back = aa.potato_slide_rest_solve(robot, table, arm=arm)
            arm_step("rest", "休みの位置へ", aa.PotatoSlideRest, back)
            res["retry"]["rest"] = back["check"]
        except RuntimeError as e:
            res["retry"]["refused"] = str(e)
    res.update(ok=True, t=np.concatenate(ts), q=np.concatenate(qs), hand=np.concatenate(hs), hand_force=np.concatenate(fs),
               hand_poses=poses, motion=dict(motion or {}))
    # 腕の関節の一番速い所（rad/s）：速くした試しで、どれだけ速く回すことになるかの目安
    arm_j = slice(15, 22) if arm == "left" else slice(22, 29)
    dq = np.abs(np.diff(res["q"][:, arm_j], axis=0)) / DT
    res["max_joint_speed"] = float(dq.max()) if len(dq) else 0.0
    if with_rest and q_after_slide is not None:
        try:
            with slide_sim.quiet():
                rkw = {"arm": arm} if "arm" in inspect.signature(aa.potato_slide_rest_solve).parameters else {}
                rr = aa.potato_slide_rest_solve(CaptureRobot(q_after_slide), table, **rkw)
            res["rest"] = {"ok": True, "check": rr["check"]}
        except RuntimeError as e:
            res["rest"] = {"ok": False, "reason": str(e)}
    res["calc_s"] = round(time.time() - t_calc, 2)
    return res


# ---------------------------------------------------------------- テーブルとの距離（部品の形で）
class Body:
    """公開モデルの部品の形（頂点）で、腕・手とテーブルの距離を測る"""
    ARM_LINKS = ["{s}_elbow_link", "{s}_wrist_roll_link", "{s}_wrist_pitch_link", "{s}_wrist_yaw_link"]

    def __init__(self, urdf=URDF):
        import trimesh
        import yourdfpy
        if not os.path.exists(urdf):
            import build_model
            build_model.build(urdf)
        self.u = yourdfpy.URDF.load(urdf, mesh_dir=MODELS, build_scene_graph=True, load_meshes=False)
        self.names = list(self.u.actuated_joint_names)
        self.verts = {}
        for name, link in self.u.link_map.items():
            if not link.visuals or link.visuals[0].geometry.mesh is None:
                continue
            fn = os.path.join(MODELS, link.visuals[0].geometry.mesh.filename)
            v = np.asarray(trimesh.load(fn, force="mesh").vertices)
            step = max(1, len(v) // 400)
            self.verts[name] = v[::step]

    def links(self, arm):
        s, h = ("right", "R_") if arm == "right" else ("left", "L_")
        return [l.format(s=s) for l in self.ARM_LINKS] + [n for n in self.verts if n.startswith(h)]

    def cfg(self, q29, hand6, arm="right", other_hand=(1000,) * 6):
        c = np.zeros(len(self.names))
        c[:29] = q29
        right, left = (hand6, other_hand) if arm == "right" else (other_hand, hand6)
        c[29:35], c[35:41] = hand_cfg(left), hand_cfg(right)     # L_ が先、R_ が後（actuated_joint_names の順）
        return c

    def set(self, q29, hand6, arm="right"):
        self.u.update_cfg(self.cfg(q29, hand6, arm))

    def world(self, link, v=None):
        T = self.u.get_transform(link, self.u.base_link)
        v = self.verts[link] if v is None else np.atleast_2d(v)
        return v @ T[:3, :3].T + T[:3, 3] + [0, 0, BASE_Z]

    def tip(self, arm="right"):
        """手の基準点（G1 の right_hand_tip：手首の最後の関節から前へ 0.15 m）"""
        return self.world(f"{arm}_wrist_yaw_link", [0.15, 0, 0])[0]

    def clearance(self, table, arm="right", thick=TABLE_THICK):
        """テーブルの上（と天板の中）にある部品の点の、テーブル面からの一番低い高さと、その部品の名前。
        天板（厚さ thick）より下の点はテーブルの下の空間なので数えない。上にも中にも無ければ None。"""
        far = table.get("far") or {}
        best = (None, None, None)
        for link in self.links(arm):
            if link not in self.verts:
                continue
            w = self.world(link)
            xa = far.get("a", 9.0) + far.get("b", 0.0) * w[:, 1]
            m = ((w[:, 0] >= table["near_x"]) & (w[:, 0] <= xa) &
                 (w[:, 1] >= far.get("y_min", -9.0)) & (w[:, 1] <= far.get("y_max", 9.0)))
            if not m.any():
                continue
            h = w[m, 2] - plane_z(table, w[m, 0], w[m, 1])
            keep = h > -thick
            if not keep.any():
                continue
            k = int(np.argmin(np.where(keep, h, np.inf)))
            if best[0] is None or h[k] < best[0]:
                best = (float(h[k]), link, w[m][k])
        return best


def clearance_series(body, res, table, every=2, thick=None):
    """再生の各時刻のテーブルとの距離（every フレームごと）と、手の基準点の通り道"""
    arm = res["arm"]
    out = {"t": [], "h": [], "link": [], "pt": [], "tip": []}
    for n in range(0, len(res["t"]), every):
        body.set(res["q"][n], res["hand"][n], arm)
        h, link, pt = body.clearance(table, arm, TABLE_THICK if thick is None else thick)
        out["t"].append(float(res["t"][n])); out["h"].append(h); out["link"].append(link)
        out["pt"].append(None if pt is None else pt.tolist()); out["tip"].append(body.tip(arm).tolist())
    return out


def step_at(res, t):
    for s in res["steps"]:
        if s["t0"] <= t <= s["t1"] + 1e-9:
            return s
    return None


def summarize_clearance(res, cl):
    """段階ごとの、テーブルとの一番近い距離"""
    rows = []
    for s in res["steps"]:
        t_from = s["t0"] + (LIFT_SKIP_S if s["key"] == "lift" else 0.0)   # 持ち上げの始めは、まだ親指がテーブルに触れている
        hs = [(h, l) for t, h, l in zip(cl["t"], cl["h"], cl["link"]) if t_from <= t <= s["t1"] and h is not None]
        if not hs:
            rows.append({"label": s["label"], "key": s["key"], "min_m": None, "link": None})
            continue
        h, l = min(hs)
        rows.append({"label": s["label"], "key": s["key"], "min_m": round(h, 4), "link": l,
                     "contact_ok": s["key"] in TABLE_CONTACT_OK or s["label"] in TABLE_CONTACT_OK})
    return rows


def actual_points(rec, arm):
    """記録にある、その時点の実際の手の基準点（左手は記録の値が左右反転なので戻す）"""
    out = {}
    sl = (rec or {}).get("slide") or {}
    for k in ("at_start", "after_lower", "after_slide"):
        p = (sl.get(k) or {}).get("tip_xyz")
        if p:
            p = list(p)
            if arm == "left":
                p[1] = -p[1]
            out[k] = p
    return out


def summary(res, cl_rows=None):
    s = {"ok": res["ok"], "reason": res["reason"], "arm": res["arm"], "pre_route": res.get("pre_route"),
         "points": res["plan"].get("points"),
         "steps": [{k: v for k, v in st.items() if k != "segments"} for st in res["steps"]],
         "total_s": round(res["steps"][-1]["t1"], 2) if res["steps"] else None, "rest": res.get("rest")}
    if res["ok"]:
        s["check"] = res["check"]
    if cl_rows is not None:
        s["clearance"] = cl_rows
    return s


def main():
    ap = argparse.ArgumentParser(description="slide 把持を PC で計算する（ロボットは動かない）")
    ap.add_argument("--record", default=slide_sim.DEFAULT_RECORD)
    ap.add_argument("--commit", default=None, help="この commit の arm_actions.py で計算（record = 記録の commit）")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--raise-deg", type=float, default=None)
    ap.add_argument("--x", type=float, default=None)
    ap.add_argument("--y", type=float, default=None)
    ap.add_argument("--start", default="idle", choices=["idle", "record"])
    ap.add_argument("--no-clearance", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rec = load_record(a.record)
    commit = rec["commit"] if a.commit == "record" else a.commit
    aa = slide_sim.load_arm_actions(commit)
    det = dict(rec["det"])
    if a.x is not None:
        det["x"] = a.x
    if a.y is not None:
        det["y"] = a.y
    arm = a.arm or rec["arm"]
    rd = a.raise_deg if a.raise_deg is not None else rec["raise_deg"]
    q0, how = start_q(a.start, rec, arm, aa)
    res = simulate_slide(aa, det, rec["table"], raise_deg=rd, arm=arm, q0=q0)
    rows = None
    if res["ok"] and not a.no_clearance:
        rows = summarize_clearance(res, clearance_series(Body(), res, rec["table"]))
    s = summary(res, rows)
    s["start"] = how
    if a.json:
        print(json.dumps(s, ensure_ascii=False, indent=1, default=float))
        return
    print(f"始める姿勢：{how}")
    if not res["ok"]:
        print("断られる：", res["reason"])
        return
    print(f"通る（{s['pre_route']}）。合計 {s['total_s']} s")
    for st in s["steps"]:
        extra = f"  動く {st['moving_s']} s / 止まる {st['still_s']} s" if st["kind"] == "arm" else ""
        print(f"  {st['t0']:6.2f}〜{st['t1']:6.2f} s  {st['label']}{extra}")
    for r in rows or []:
        if r["min_m"] is not None:
            print(f"  テーブルとの距離 {r['label']}: {r['min_m']*100:.1f} cm（{r['link']}）")
    rest = res.get("rest") or {}
    print("戻る動き（すべらせた後から）：", "通る" if rest.get("ok") else f"断られる：{rest.get('reason')}")


if __name__ == "__main__":
    main()
