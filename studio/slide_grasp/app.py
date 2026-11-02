"""G1 シミュレーターの画面（ブラウザ）。ロボットは動かさない。g1 にも接続しない（PC のファイルだけを読む）。

起動（リポジトリの一番上のフォルダで）：
  python .local-docs/g1sim/app.py
ブラウザで http://localhost:8088 を開く。止めるときはこの窓で Ctrl+C。
"""
import datetime
import io
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simcore                # noqa: E402  （作業フォルダをリポジトリの一番上に変える）
import numpy as np            # noqa: E402
import trimesh                # noqa: E402
import viser                  # noqa: E402
import yourdfpy               # noqa: E402
from viser.extras import ViserUrdf   # noqa: E402

import matplotlib             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

OUT = os.path.join(HERE, "out")
PORT = 8088          # MotionStudio の編集画面（8080）、タイムライン（8083）、g1_agent（8090）と別にする
GREEN, YELLOW, RED, GRAY = (60, 170, 90), (230, 170, 30), (220, 50, 50), (150, 150, 150)
WARN_M, NG_M = 0.03, 0.01      # テーブルとの距離：3 cm 未満は黄、1 cm 未満は赤
# 記録から読む値：(キー, 名前, 初めの値, 刻み, 記録のどこから読むか)
REC_FIELDS = [("near_x", "テーブル手前の端 x", 0.20, 0.005, "slide.plan.table.near_x（カメラで見たテーブルの手前の端）"),
              ("far_x", "テーブル奥の端 x", 0.54, 0.005, "slide.plan.table.far（カメラで見た奥の端の線。テーブル中央の y での値）"),
              ("y_min", "テーブル右の端 y", -0.30, 0.01, "slide.plan.table.far.y_min（奥の端が見えた範囲の右端）"),
              ("y_max", "テーブル左の端 y", 0.29, 0.01, "slide.plan.table.far.y_max（奥の端が見えた範囲の左端）"),
              ("z_near", "テーブルの高さ（手前の端）", 0.855, 0.005, "slide.plan.table.plane（カメラで測った面）から計算"),
              ("tilt_x_deg", "前後の傾き（奥が高い +）", 7.4, 0.1, "slide.plan.table.plane.cx（カメラで測った面）"),
              ("tilt_y_deg", "左右の傾き", -0.6, 0.1, "slide.plan.table.plane.cy（カメラで測った面）"),
              ("bag_x", "袋の中心 x", 0.377, 0.005, "plan.det.x（物体検出）"),
              ("bag_y", "袋の中心 y", -0.122, 0.005, "plan.det.y（物体検出）"),
              ("bag_angle", "袋の長辺の向き（度、90 = 左右）", 96.5, 1.0, "plan.det.angle_deg（物体検出）"),
              ("bag_long", "袋の長辺", 0.195, 0.005, "plan.det.long_m（物体検出）"),
              ("bag_short", "袋の短辺", 0.173, 0.005, "plan.det.short_m（物体検出）"),
              ("bag_top", "袋の上面の高さ z", 0.906, 0.005, "plan.det.z（物体検出）")]
# 記録に無い値：(キー, 名前, 初めの値, 刻み, (種類, 説明))
EST_FIELDS = [("thick", "天板の厚さ", simcore.TABLE_THICK, 0.005,
               ("推定", "g1 は測っていない。これより下の部品の点は、テーブルの下の空間として数えない")),
              ("stand_dx", "ロボットの立ち位置 前後（前 +）", 0.0, 0.01,
               ("手入力", "0 = 記録のときの立ち位置。ロボットの代わりに、テーブルと袋を逆にずらして計算する")),
              ("stand_dy", "ロボットの立ち位置 左右（左 +）", 0.0, 0.01,
               ("手入力", "0 = 記録のときの立ち位置。ロボットの代わりに、テーブルと袋を逆にずらして計算する"))]
MOTION_SHORT = {"no_hold": "待ちを無くす", "pass_through": "中継点を通り抜ける", "no_initial": "始めの 0.5 s を無くす"}
TIME_SCALES = {"1.0 倍（g1 と同じ）": 1.0, "0.9 倍": 0.9, "0.8 倍": 0.8, "0.7 倍": 0.7, "0.6 倍": 0.6, "0.5 倍": 0.5}
FONT_SIZES = {"標準": 14.8, "大": 18.5, "特大": 22.0}     # 操作欄の基準の文字の大きさ（px）。viser の初期値は 14.8
LABEL_SCALE = 1.0              # 3D の中の文字の大きさ


PANEL_WIDTHS = {"広い": "50vw", "標準": None}     # 操作欄の幅（広い = 画面の半分）


def font_css(px, panel=None):
    """操作欄の見た目（文字の大きさ、欄の幅）。viser に設定が無いので CSS で変える。
    .cb6siu5 / .cb6siu0 は viser 1.1.1 の操作欄の部品の名前（版が変わると効かなくなるだけで、壊れはしない）"""
    css = (f"html {{ font-size: {px}px !important; }}"
           ".mantine-Modal-content { flex: 0 0 92vw !important; width: 92vw !important; max-width: 92vw !important; }")
    if panel:
        css += (f".cb6siu5 {{ width: {panel} !important; left: auto !important; right: 0.5em !important; }}"
                ".cb6siu0 { max-height: calc(100vh - 2em) !important; }")
    return f"<style>{css}</style>"


# 見る向き：(カメラの位置, 見る点)。x は前、y は左、z は上（m）
VIEWS = {"斜め後ろ": ((-1.6, -2.4, 1.75), (0.15, -0.05, 0.75)),
         "正面": ((1.7, -0.1, 1.25), (0.2, -0.1, 0.9)),
         "右横": ((0.3, -1.7, 1.0), (0.3, -0.1, 0.9)),
         "左横": ((0.05, 1.7, 1.0), (0.05, 0.1, 0.9)),     # 左から見るとロボットが画面の右（操作欄の側）に来るので、見る点を体に寄せる
         "真上": ((0.05, -0.1, 2.6), (0.3, -0.1, 0.85))}


# g1 の記録の区切り（英語）→ 日本語。区切りの名前は、その段階が「終わった」時刻に付く
LAP_JA = {"table measured": "テーブル計測", "plan checked": "計算", "(1) open": "(1) 開く",
          "above the pre point": "上げる→手前の上", "(2) thumb": "(2) 親指", "lowered": "下ろす", "slid in": "すべらせる",
          "(3) closed": "(3) 閉じる", "lifted": "持ち上げ", "camera True": "カメラ確認", "camera False": "カメラ確認",
          "camera None": "カメラ確認", "palm-up done": "手のひら上へ"}


LAP_KIND = {"(1) open": ("hand", "open"), "(2) thumb": ("hand", "thumb"), "(3) closed": ("hand", "close"),
            "above the pre point": ("arm", "pre"), "lowered": ("arm", "lower"), "slid in": ("arm", "slide"),
            "lifted": ("arm", "lift")}
KIND_COLOR = {"hand": "#e7a33e", "arm": "#3a78c2", None: "#8a8a8a"}
DIFF_WARN_S = 0.5              # 予定と実測の差がこれ以上なら赤字


PANEL_SHIFT = {"広い": 0.5, "標準": 0.37}   # 操作欄に隠れない部分の中心が、画面の中心から左へどれだけか（半幅に対する割合）


def shift_for_panel(pos, look, frac, fov, aspect):
    """見る点を画面の中心ではなく、左へ frac（半幅に対する割合）寄せて見えるように、カメラと見る点を右へ平行にずらす"""
    pos, look = np.asarray(pos, float), np.asarray(look, float)
    d = look - pos
    right = np.cross(d, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    shift = frac * np.linalg.norm(d) * np.tan(fov / 2) * aspect
    return pos + right * shift, look + right * shift


def color_for(h, contact_ok):
    if h is None:
        return GRAY
    if contact_ok:
        return (70, 130, 220)     # 親指がテーブルに触れる段階（触れるのが正しい）は青
    return RED if h < NG_M else (YELLOW if h < WARN_M else GREEN)


def slab_mesh(corners, thick):
    """テーブルの上面の 4 隅から、厚さ thick の板の形"""
    top = np.asarray(corners)
    v = np.vstack([top, top - [0, 0, thick]])
    f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
         [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]
    return v, np.array(f)


def bag_mesh(det, table):
    a = np.radians(float(det.get("angle_deg", 90.0)))
    u, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    L, S = float(det.get("long_m", 0.19)) / 2, float(det.get("short_m", 0.17)) / 2
    c = np.array([det["x"], det["y"]])
    pts = [c + u * L + w * S, c - u * L + w * S, c - u * L - w * S, c + u * L - w * S]
    z_top = float(det["z"])
    top = [[p[0], p[1], z_top] for p in pts]
    bot = [[p[0], p[1], simcore.plane_z(table, p[0], p[1])] for p in pts]
    v = np.array(top + bot)
    f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
         [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]
    return v, np.array(f)


def record_hand_commands(rec):
    """記録の指の指令を、g1 が送った時刻に並べる：[(始め, 終わり, 6 個の値)]。
    指令を送ったのは、その段階の 1 つ前の区切りの時刻（例：(3) 閉じる は「すべらせる」が終わった時刻）。無ければ []"""
    if not rec:
        return []
    tl = [(float(t), str(tag)) for t, tag in rec.get("timeline") or []]
    slide = rec.get("slide") or {}
    raw_q = ((rec.get("raw") or {}).get("query") or {})
    steps = [("(1) open", [1000] * 6), ("(2) thumb", (slide.get("thumb") or {}).get("command")),
             ("(2b) thumb turned", (slide.get("thumb_turn") or {}).get("command")),
             ("(3) closed", (slide.get("close") or {}).get("command"))]
    out = []
    for tag, c in steps:
        k = next((i for i, (_, g) in enumerate(tl) if g == tag), None)
        if k is None or not c or k == 0:
            continue
        out.append((tl[k - 1][0], tl[k][0], [float(v) for v in c]))
    out.sort(key=lambda o: o[0])
    if out and tl:     # 最後の指令は記録の終わりまで続く（手のひらを上に向けるときは g1 が別に指を動かす）
        out = [(a, (out[i + 1][0] if i + 1 < len(out) else tl[-1][0]), c) for i, (a, _b, c) in enumerate(out)]
    return out


def chart_image(res, cl, rec, with_map=False):
    """タイミングチャート：上から、計算（予定）、g1 の記録（実測）、テーブルとの距離。
    with_map：時刻 → 画像の横の位置の対応も返す（今の時刻の縦線を引くため）"""
    fig, (ax1, axa, axf, ax2) = plt.subplots(4, 1, figsize=(11, 9.0), gridspec_kw={"height_ratios": [1.3, 1, 0.8, 0.9]},
                                             sharex=True, dpi=110)
    rows = []
    tl = (rec or {}).get("timeline") or []
    # 予定の棒は、記録で計算が終わった時刻（plan checked）から始める（記録と並べて比べるため）
    off = next((float(t) for t, tag in tl if tag == "plan checked"), 0.0)
    if res and res["ok"]:
        for s in res["steps"]:
            if s["kind"] == "hand":
                ax1.barh(1, s["t1"] - s["t0"], left=off + s["t0"], color="#e7a33e", edgecolor="white")
            else:
                for a, b, c in s["segments"]:
                    if b > a:
                        ax1.barh(1, b - a, left=off + a, color="#3a78c2", edgecolor="white")
                    if c > b:
                        ax1.barh(1, c - b, left=off + b, color="#b9cfe8", edgecolor="white")
            k = res["steps"].index(s)
            ax1.text(off + (s["t0"] + s["t1"]) / 2, 1.42 + 0.28 * (k % 2), s["label"], ha="center", fontsize=10)
        rows.append((1, "計算（予定）"))
    if tl:
        t_prev = 0.0
        plan_s = {st["key"]: st["t1"] - st["t0"] for st in res["steps"]} if res and res["ok"] else {}
        for k, (t, tag) in enumerate(tl):
            kind, key = LAP_KIND.get(str(tag), (None, None))
            ax1.barh(0, t - t_prev, left=t_prev, color=KIND_COLOR[kind], edgecolor="white")
            ax1.text((t_prev + t) / 2, -0.55 - 0.28 * (k % 2), LAP_JA.get(str(tag), str(tag)), ha="center", fontsize=9)
            if key in plan_s:      # 予定との差（実測 − 予定）
                d = (t - t_prev) - plan_s[key]
                ax1.text((t_prev + t) / 2, 0, f"{d:+.1f}s", ha="center", va="center", fontsize=9, fontweight="bold",
                         color="#ffe14d" if abs(d) >= DIFF_WARN_S else "white")
            t_prev = t
        rows.append((0, "g1 の記録（実測）"))
    ax1.set_yticks([r[0] for r in rows])
    ax1.set_yticklabels([r[1] for r in rows], fontsize=11)
    ax1.set_ylim(-1.2, 2.0)
    # 指の角度：計算（設定した指令、実線）と g1 の記録（実測、点線）。記録は記録の腕の手
    trace = (((rec or {}).get("raw") or {}).get("force_trace") or {}).get((rec or {}).get("arm") or "right") or {}
    cmd = record_hand_commands(rec)      # g1 が実際に指令した時刻と値（記録の区切りから）
    for k, (name, col) in enumerate(zip(FINGERS, FINGER_COLORS)):
        if cmd:    # 記録があれば、指令は記録の時刻で描く（計算の時刻は記録とずれるので薄く）
            axa.step([c[0] for c in cmd] + [cmd[-1][1]], [c[2][k] for c in cmd] + [cmd[-1][2][k]], where="post",
                     color=col, lw=1.6, label=name)
            if res and res["ok"]:
                axa.plot(res["t"] + off, res["hand"][:, k], color=col, lw=0.8, alpha=0.3)
        elif res and res["ok"]:
            axa.plot(res["t"] + off, res["hand"][:, k], color=col, lw=1.6, label=name)
        if trace.get("t"):
            axa.plot(trace["t"], [a[k] for a in trace["angles"]], color=col, lw=0.9, ls=":")
            axf.plot(trace["t"], [f[k] for f in trace["forces"]], color=col, lw=1.0, label=name)
    if res and res["ok"]:
        axf.plot(res["t"] + off, res["hand_force"], color="#222", lw=1.4, ls="--", label="力の上限（設定）")
    axa.set_ylim(-50, 1050)
    axa.set_ylabel("指の角度\n(1000=開く)", fontsize=11)
    if axa.get_legend_handles_labels()[0]:
        axa.legend(fontsize=8, ncol=6, loc="lower left", framealpha=0.8)
    axf.set_ylabel("指の力\n（実測）", fontsize=11)
    if res and res["ok"]:
        axf.legend(fontsize=8, loc="upper left", framealpha=0.8)
    if cl and cl["t"]:
        h = [np.nan if v is None else v * 100 for v in cl["h"]]
        ax2.plot(np.array(cl["t"]) + off, h, color="#333", lw=1)
        ax2.axhline(0, color="red", lw=0.8)
        ax2.axhline(WARN_M * 100, color="orange", lw=0.6, ls="--")
        ax2.set_ylim(-6, 30)
    ax2.set_ylabel("テーブルとの\n距離 cm", fontsize=11)
    ax2.set_xlabel("時刻 s", fontsize=11)
    for ax in (ax1, axa, axf, ax2):
        ax.tick_params(labelsize=10)
        ax.grid(axis="x", alpha=0.3)
    t_end = max(off + float(res["t"][-1]) if res and res["ok"] else 1.0, float(tl[-1][0]) if tl else 0.0)
    ax2.set_xlim(0, t_end + 0.3)
    fig.tight_layout()
    fig.canvas.draw()
    h_px = fig.bbox.height
    (x0, _), (x1, _) = ax2.transData.transform([(ax2.get_xlim()[0], 0), (ax2.get_xlim()[1], 0)])
    y_top = h_px - ax1.get_window_extent().y1
    y_bot = h_px - ax2.get_window_extent().y0
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    import PIL.Image
    img = np.asarray(PIL.Image.open(buf).convert("RGB"))
    if not with_map:
        return img
    return img, {"xlim": ax2.get_xlim(), "px": (x0, x1), "y": (int(y_top), int(y_bot)), "off": off}


FINGERS = ["小指", "薬指", "中指", "人差し指", "親指 曲げ", "親指 回転"]   # Inspire の 6 個の値の並び
FINGER_COLORS = ["#8c564b", "#9467bd", "#2ca02c", "#1f77b4", "#d62728", "#ff7f0e"]
WT_LABEL = "作業フォルダのコード（slide-relax）"
WT_ARM_ACTIONS = os.path.join(os.path.dirname(simcore.REPO), "humanoid-g1-slide-relax", "upper_body", "arm_actions.py")
HAND_STEPS = [("open", "(1) 開く"), ("thumb", "(2) 親指"), ("close", "(3) 閉じる")]


def with_cursor(img, m, t):
    """チャートの画像に、時刻 t（計算の時刻）の縦の赤い線を引いた物"""
    out = img.copy()
    (a, b), (p0, p1) = m["xlim"], m["px"]
    x = int(round(p0 + (m["off"] + t - a) / (b - a) * (p1 - p0)))
    if 0 <= x < out.shape[1]:
        out[m["y"][0]:m["y"][1], max(0, x - 1):x + 2] = (220, 30, 30)
    return out


class App:
    def __init__(self):
        self.server = viser.ViserServer(port=PORT, label="G1 シミュレーター")
        self.body = simcore.Body()
        import build_model     # 表示は軽くした形（読み込みを速くする）。テーブルとの距離は simcore.Body が元の形で測る
        light = build_model.OUT_LIGHT if os.path.exists(build_model.OUT_LIGHT) else build_model.build_light()
        u = yourdfpy.URDF.load(light, mesh_dir=simcore.MODELS, build_scene_graph=True, load_meshes=True)
        # 右斜め後ろの上から。操作欄が右半分を隠すので、ロボットが左の画面の中心に来るようカメラを右へずらす
        self.server.initial_camera.fov = np.radians(45.0)     # 広角（初期 75°）だと端がゆがむので絞る
        pos, look = shift_for_panel(*VIEWS["斜め後ろ"], PANEL_SHIFT["広い"], self.server.initial_camera.fov, 1.5)
        self.server.initial_camera.position, self.server.initial_camera.look_at = tuple(pos), tuple(look)
        self.server.scene.add_grid("/floor", width=3, height=3, cell_size=0.1, section_size=0.5)
        self.server.scene.add_frame("/axes", show_axes=True, axes_length=0.3, axes_radius=0.006, position=(0, 0, 0.003))
        for name, pos in (("X（前）", (0.34, 0, 0)), ("Y（左）", (0, 0.34, 0)), ("Z（上）", (0, 0, 0.34))):
            self.server.scene.add_label(f"/axes/{name}", name, position=pos, font_screen_scale=LABEL_SCALE)
        self.server.scene.add_frame("/robot", show_axes=False, position=(0, 0, simcore.BASE_Z))
        self.urdf = ViserUrdf(self.server, u, root_node_name="/robot")
        self.records = simcore.list_records()
        self.aa_cache = {}
        self.rec, self.res, self.cl, self.lock = None, None, None, threading.Lock()
        self.overrides = {}        # 画面で動かした青い球 {名前: [x, y, z]}（画面の座標）
        self.playing = False
        self._build_gui()
        self.urdf.update_cfg(self.body.cfg(simcore.slide_sim.idle_q29(), [1000] * 6))
        if self.records:      # 最初は、うまくいった回（結果 OK）の一番新しい記録を開いて計算しておく
            first = next((p for p in self.records if simcore.load_record(p)["result"] == "OK"), self.records[0])
            self.dd_rec.value = os.path.basename(first)
            self.load_record(first)

    # ------------------------------------------------------------ 画面の部品
    def _build_gui(self):
        g = self.server.gui
        self.hand_default = simcore.hand_poses_default()
        g.configure_theme(control_width="large")
        g.add_markdown("**G1 シミュレーター（slide 把持）**　ロボットは動きません。PC のファイルだけを使います。<br>"
                       "青い球：計画の中継点　橙の球：記録の実測の手の位置　青い線：手の基準点の通り道　"
                       "小さい球：テーブルに一番近い部品の点（緑 3 cm 以上、黄 1〜3 cm、赤 1 cm 未満、青 親指が触れてよい段階）")
        self.css = g.add_html(font_css(FONT_SIZES["大"], PANEL_WIDTHS["広い"]))   # 操作欄の文字の大きさと幅
        self.dd_font = g.add_dropdown("文字の大きさ", list(FONT_SIZES), initial_value="大")
        self.dd_width = g.add_dropdown("欄の幅", list(PANEL_WIDTHS), initial_value="広い")
        g.add_markdown("**3D の操作**：マウス左ドラッグ = 回転　右ドラッグ = 移動　ホイール = 拡大・縮小")
        self.bg_view = g.add_button_group("見る向き", list(VIEWS) + ["手元"],
                                          hint="マウスでも動かせる：左ドラッグで回す、ホイールで近づく、右ドラッグで中心をずらす")
        with g.add_folder("1. 記録から読む"):
            names = [os.path.basename(p) for p in self.records] or ["（記録が見つからない）"]
            self.dd_rec = g.add_dropdown("g1 の記録", names, initial_value=names[0])
            self.bt_load = g.add_button("記録の袋・テーブル・引数を入れる")
            self.bt_pull = g.add_button("g1 から新しい記録を取ってくる",
                                        hint="tools/pull_potato_logs.py --once を回して一覧を作り直す（g1 は読むだけ）")
            self.md_pull = g.add_markdown("")
        self.n = {}
        with g.add_folder("2. 場面：記録から読んだ値（m・度）"):
            g.add_markdown("［記録］g1 の記録の値（カメラ・物体検出で測った値）<br>［変更］記録の値から変えた（試し）<br>"
                           "［仮］記録に無かったので仮に入れた値<br>欄にマウスを乗せると、記録のどこから読んだかが出る")
            for key, label, v, step, _src in REC_FIELDS:
                self.n[key] = g.add_number(label, v, step=step)
        with g.add_folder("3. 場面：推定・手で入れる値"):
            g.add_markdown("記録には無い値（g1 では測っていない）")
            for key, label, v, step, src in EST_FIELDS:
                self.n[key] = g.add_number(f"{label} ［{src[0]}］", v, step=step, hint=src[1])
        with g.add_folder("4. 動作"):
            g.add_markdown("**raise_deg**：すべらせる間の手を、指先が上がる向きに何度起こすか（0 = 基準の手のひらの向き。"
                           "g1 の既定は 0、20:17 の記録は 10）<br>"
                           "**計算する**：g1 と同じ関数で、中継点を決め → 届くか・テーブルに近すぎないかを確かめ"
                           "（だめなら g1 と同じ理由で断る）→ 腕に送る動きを作り → テーブルとの距離を測る。ロボットは動かない")
            self.dd_arm = g.add_dropdown("腕", ["right", "left"], initial_value="right")
            self.n_raise = g.add_number("raise_deg（手首を上げる角度）", 10.0, step=1.0,
                                        hint="すべらせる間の手を、指先が上がる向きに何度起こすか（0 = 基準の向き）")
            self.dd_start = g.add_dropdown("始める姿勢", ["休みの姿勢", "記録の始めの手の位置"], initial_value="休みの姿勢")
            self.dd_code = g.add_dropdown("コードの版", ["PC の今のコード", "記録の commit", WT_LABEL],
                                          initial_value=WT_LABEL if os.path.exists(WT_ARM_ACTIONS) else "PC の今のコード",
                                          hint=f"{WT_LABEL}：g1 で試しているブランチの作業フォルダ（{WT_ARM_ACTIONS}）")
            self.dd_scale = g.add_dropdown("動作の時間の倍率（試し）", list(TIME_SCALES), initial_value="1.0 倍（g1 と同じ）",
                                           hint="腕の動作列の時間をまとめて縮める。シミュレーターだけの試しで、g1 は変わらない。"
                                                "手の開閉の時間は変えない")
            with g.add_folder("青い球を動かす（試し）", expand_by_default=False):
                g.add_markdown("ON にすると青い球に矢印が出る。矢印をつまんで動かし、離すと、その点で計算し直す"
                               "（g1 と同じ IK・確認。届かない・テーブルに近すぎる点は断られる）。"
                               "灰色の小さい球 = 動かす前の g1 の点。hover の高さは g1 では候補から選ぶので、"
                               "動かした高さ 1 つだけで試す")
                self.cb_edit = g.add_checkbox("青い球をつまんで動かす", False)
                self.cb_auto = g.add_checkbox("離したらすぐ計算し直す", True)
                self.bt_pts_reset = g.add_button("g1 の点に戻す")
                self.md_edit = g.add_markdown("動かした点：なし（g1 の計算どおり）")
            self.cb_retry = g.add_checkbox("つかみ損ねたときの動きも見る", False,
                                           hint="指を開く → 手を side（テーブルの端の外）へよける → 同じ袋をもう一度つかむ → "
                                                "2 回目も損ねたとして指を開く → 休みの位置へ（g1 の POTATO_SL_RETRIES 1 と同じ流れ。"
                                                "コードの版が作業フォルダのときだけ）")
            with g.add_folder("止まらない動きの試し", expand_by_default=False):
                g.add_markdown("中継点で止まる動きを変えて試す（シミュレーターだけ。g1 は変わらない）。"
                               "「待ちを無くす」だけでは合計時間は変わらない（同じ時間でゆっくり動く）。"
                               "時間を縮めるには「通り抜ける」「始めの 0.5 s を無くす」や「時間の倍率」と組み合わせる")
                self.cb_motion = {k: g.add_checkbox(v, False) for k, v in simcore.MOTION_OPTIONS.items()}
            with g.add_folder("指の角度と力（試し）", expand_by_default=False):
                g.add_markdown("角度 6 個をカンマで区切る：小指, 薬指, 中指, 人差し指, 親指の曲げ, 親指の回転（0〜1000、1000 = 開く）。"
                               "力は指の力の上限（g1 の set_all_finger_forces）。PC では物との接触を計算しないので、"
                               "力は設定とチャートの表示だけ")
                self.hand_in = {}
                for key, label in HAND_STEPS:
                    ang, f = self.hand_default[key]
                    self.hand_in[key] = (g.add_text(f"{label} 角度", ",".join(str(a) for a in ang)),
                                         g.add_number(f"{label} 力", f, step=50))
                self.bt_hand_reset = g.add_button("g1 の設定に戻す")
            self.bt_run = g.add_button("計算する", color="blue",
                                       hint="g1 と同じ計算をして、結果・動き・タイミングチャートを作る（ロボットは動かない）")
        with g.add_folder("5. 再生とタイミングチャート"):
            g.add_markdown("**赤い縦線 = 今の時刻**。下の「時刻」のつまみを動かすと、赤い線とロボットが一緒に動く<br>"
                           "上の段：計算（予定）　濃い青 = 腕が動く、薄い青 = 止まって待つ、橙 = 手の開閉（推定 %.1f s）<br>"
                           "中の段：g1 の記録（実測）　灰の区切り = その段階が終わった時刻<br>"
                           "中の段の白い数字 = 実測 − 予定（秒）。黄色は差が 0.5 s 以上<br>"
                           "指の角度の段：実線 = 指令（記録を読んだときは g1 が送った時刻、薄い線 = 計算の時刻）、"
                           "点線 = g1 の記録の実測（6 本、1000 = 開く）。指を閉じている約 2 s は監視を止めているので実測が切れる<br>"
                           "指の力の段：g1 の記録の実測（6 本）と、設定した力の上限（黒の破線）<br>"
                           "下の段：テーブルとの一番近い距離（cm）。赤い横線 = 0（触れる）、橙の点線 = 3 cm" % simcore.HAND_S)
            self.img = g.add_image(np.full((10, 10, 3), 255, np.uint8), format="jpeg", jpeg_quality=75)
            self.sl_t = g.add_slider("時刻 s", 0.0, 1.0, 0.02, 0.0)
            self.bt_play = g.add_button("再生 / 停止")
            self.dd_speed = g.add_dropdown("速さ", ["0.5 倍", "1 倍", "2 倍", "4 倍"], initial_value="1 倍")
            self.md_now = g.add_markdown("")
            self.bt_chart = g.add_button("タイミングチャートを画面いっぱいに表示")
        self.md_points = g.add_markdown("")
        with g.add_folder("6. 結果"):
            self.md_res = g.add_markdown("（「計算する」を押す）")
        with g.add_folder("7. 要約の書き出し"):
            self.bt_brief = g.add_button("要約を書き出す（out/brief_*.md）")
            self.md_brief = g.add_markdown("")

        self.bt_load.on_click(lambda _: self.load_record(self._rec_path()))
        self.bt_pull.on_click(lambda _: threading.Thread(target=self.pull_records, daemon=True).start())
        self.bt_run.on_click(lambda _: self.run())
        self.cb_retry.on_update(lambda _: threading.Thread(target=self.run, daemon=True).start())   # 印を変えたら計算し直す
        self.bt_play.on_click(lambda _: self._toggle_play())
        self.bt_chart.on_click(lambda e: self.show_chart(e.client))
        # つまみは位置を覚えるだけ。表示の更新は loop() が 1 か所で、一番新しい位置だけを描く
        # （つまみを動かすたびに描くと、処理が重なって古い位置の画像があとから届き、赤い線が飛ぶ）
        self.sl_t.on_update(lambda _: setattr(self, "_want_t", float(self.sl_t.value)))
        self.bt_brief.on_click(lambda _: self.write_brief())
        self.dd_font.on_update(lambda _: self._apply_css())
        self.dd_width.on_update(lambda _: self._apply_css())
        self.bg_view.on_click(lambda e: self.set_view(e.client, e.target.value))
        for h in self.n.values():
            h.on_update(lambda _: self.draw_scene())
        self.dd_arm.on_update(lambda _: self.update_tags())
        for ht, hf in self.hand_in.values():
            ht.on_update(lambda _: self.update_tags())
            hf.on_update(lambda _: self.update_tags())
        self.bt_hand_reset.on_click(lambda _: self.reset_hand())
        self.cb_edit.on_update(lambda _: self.draw_result() if self.res else None)
        self.bt_pts_reset.on_click(lambda _: self.reset_points())
        self.n_raise.on_update(lambda _: self.update_tags())

    def _apply_css(self):
        self.css.content = font_css(FONT_SIZES[self.dd_font.value], PANEL_WIDTHS[self.dd_width.value])

    def show_chart(self, client):
        """押した人の画面の中央に、タイミングチャートを大きく出す（閉じるボタン付き）"""
        chart = getattr(self, "chart", None)
        with client.gui.add_modal("タイミングチャート") as modal:
            if chart is None:
                client.gui.add_markdown("まだ計算していない。「4. 動作」の「計算する」を押す")
            else:
                client.gui.add_image(with_cursor(chart, self.chart_map, float(self.sl_t.value)))
            client.gui.add_button("閉じる").on_click(lambda _: modal.close())

    def set_view(self, client, name):
        """押した人の画面のカメラだけを動かす。手元：今の時刻の手の基準点を、右斜め前の上から見る"""
        if name == "手元":
            tip = np.array([0.3, -0.12, 0.95])
            if self.cl and self.cl["tip"]:
                k = int(np.argmin(np.abs(np.array(self.cl["t"]) - self.sl_t.value)))
                tip = np.array(self.cl["tip"][k])
            pos, look = tip + [0.25, -0.35, 0.2], tip
        else:
            pos, look = VIEWS[name]
        # 順番が大事：viser は位置を変えると、向きを保ったまま見る点も一緒に動かす。位置を先に、見る点を後に設定する
        pos, look = shift_for_panel(pos, look, PANEL_SHIFT[self.dd_width.value], client.camera.fov, client.camera.aspect)
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = tuple(float(c) for c in pos)
        client.camera.look_at = tuple(float(c) for c in look)

    def pull_records(self):
        """g1 から記録を取ってきて（GET だけ）、記録の一覧を作り直す。一番新しい記録を選んでおく"""
        import subprocess
        self.md_pull.content = "g1 から取ってきています…"
        try:
            out = subprocess.run([sys.executable, os.path.join(simcore.REPO, "tools", "pull_potato_logs.py"), "--once"],
                                 cwd=simcore.REPO, capture_output=True, text=True, timeout=300,
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8"), encoding="utf-8", errors="replace")
            last = (out.stdout.strip().splitlines() or [out.stderr.strip()[-200:]])[-1]
        except Exception as e:      # g1 につながらないときなど
            last = f"取ってこられませんでした：{e}"
        self.records = simcore.list_records()
        names = [os.path.basename(p) for p in self.records] or ["（記録が見つからない）"]
        self.dd_rec.options = names
        self.dd_rec.value = names[0]
        self.md_pull.content = f"{last}<br>一覧：{len(self.records)} 件（一番新しい {names[0]} を選んだ。「記録の袋・テーブル・引数を入れる」で読む）"

    def _rec_path(self):
        for p in self.records:
            if os.path.basename(p) == self.dd_rec.value:
                return p
        return None

    # ------------------------------------------------------------ 場面
    def load_record(self, path):
        if not path:
            return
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
        # 記録にあった値だけを「記録の値」として覚える（無かった物は仮の値）
        self.rec_vals = {k: round(float(vals[k]), 4) for k, *_ in REC_FIELDS if have.get(k, True)}
        self._loading = True
        for k, v in vals.items():
            self.n[k].value = round(float(v), 4)
        self._loading = False
        self.dd_arm.value = self.rec["arm"] if self.rec["arm"] in ("right", "left") else "right"
        if self.rec["raise_deg"] is not None:
            self.n_raise.value = float(self.rec["raise_deg"])
        self.reset_hand()
        if self.rec.get("thumb_bend") is not None:        # ?thumb_bend=：(2) 親指の曲げ
            ang = list(self.hand_default["thumb"][0])
            ang[4] = int(self.rec["thumb_bend"])
            self.hand_in["thumb"][0].value = ",".join(str(a) for a in ang)
        if self.rec.get("relax") or self.rec.get("axis_min_ratio") is not None:
            if self.dd_code.value == "PC の今のコード":
                self.dd_code.value = "記録の commit"     # 試しの設定は、その版のコードにしか無い
        self.update_tags()
        info = (f"記録 **{self.rec['name']}**：結果 {self.rec['result']}、commit `{self.rec['commit']}`、"
                f"腕 {self.rec['arm']}、方式 {self.rec['method']}")
        if self.rec.get("refused"):
            info += f"<br>g1 で断られた理由：{self.rec['refused']}"
        tries = [f"{k}={self.rec[k]}" for k in ("relax", "axis_min_ratio", "thumb_bend") if self.rec.get(k) is not None]
        if tries:
            info += f"<br>試しの設定：{'、'.join(tries)}（同じ設定で計算する。コードは記録の commit）"
        self.res, self.cl = None, None
        self.overrides = {}
        if hasattr(self, "md_edit"):
            self.show_overrides()
        self.draw_scene()
        self.run()             # 読み込んだら、そのまま計算する
        self.md_res.content = info + "<br><br>" + self.md_res.content

    def scene_inputs(self):
        """画面の値 → g1 の形の (det, table)。テーブルの奥の端の傾き（far.b）など、記録にあって画面に無い値は記録の物を使う"""
        v = {k: float(h.value) for k, h in self.n.items()}
        table = simcore.table_from_simple(v["near_x"], v["far_x"], v["y_min"], v["y_max"], v["z_near"],
                                          v["tilt_x_deg"], v["tilt_y_deg"])
        if self.rec and self._same_table(v):
            table = json.loads(json.dumps(self.rec["table"]))      # 変えていなければ記録の値をそのまま
        base = dict(self.rec["det"]) if self.rec else {"axis_confident": True, "source": "manual"}
        a = np.radians(v["bag_angle"])
        det = dict(base, x=v["bag_x"], y=v["bag_y"], z=v["bag_top"], angle_deg=v["bag_angle"],
                   long_m=v["bag_long"], short_m=v["bag_short"])
        if abs(v["bag_angle"] - float(base.get("angle_deg", -999))) > 1e-6:
            det["axis"] = [float(np.cos(a)), float(np.sin(a))]
        return simcore.shift_scene(det, table, v["stand_dx"], v["stand_dy"])

    def _same_table(self, v):
        t = simcore.table_simple(self.rec["table"])
        return all(abs(v[k] - t[k]) < 1e-3 for k in ("near_x", "far_x", "y_min", "y_max", "z_near", "tilt_x_deg", "tilt_y_deg"))

    def update_tags(self):
        """記録から読む欄の名前の後ろに［記録］［変更］［仮］を付け、欄の説明に記録の値と出どころを出す"""
        rv = getattr(self, "rec_vals", None)
        for key, label, _v, _step, src in REC_FIELDS:
            h, v = self.n[key], float(self.n[key].value)
            if rv is None:
                tag, hint = "手入力", src
            elif key not in rv:
                tag, hint = "仮", f"{src}。この記録には無かったので仮の値"
            else:
                tag = "記録" if abs(v - rv[key]) < 5e-4 else "変更"
                hint = f"{src}。記録の値 {rv[key]}"
            if h.label != f"{label} ［{tag}］":
                h.label = f"{label} ［{tag}］"
            if h.hint != hint:
                h.hint = hint
        for key, label in HAND_STEPS:          # 指の設定：g1 と同じか
            ht, hf = self.hand_in[key]
            try:
                same = self.hand_poses()[key] == tuple(self.hand_default[key])
            except ValueError:
                same = False
            for h, base in ((ht, f"{label} 角度"), (hf, f"{label} 力")):
                name = f"{base} ［{'g1 と同じ' if same else '変更'}］"
                if h.label != name:
                    h.label = name
        if self.rec:
            for h, base, now, recv in ((self.dd_arm, "腕", self.dd_arm.value, self.rec["arm"]),
                                       (self.n_raise, "raise_deg（手首を上げる角度）", float(self.n_raise.value),
                                        self.rec["raise_deg"])):
                tag = "手入力" if recv is None else ("記録" if now == recv else "変更")
                if h.label != f"{base} ［{tag}］":
                    h.label = f"{base} ［{tag}］"

    def relax_kw(self):
        """記録を g1 で動かしたときの試しの設定（?relax=、?axis_min_ratio=）。記録が無ければ無し"""
        if not self.rec:
            return {}
        return {"relax": self.rec.get("relax"), "axis_min_ratio": self.rec.get("axis_min_ratio")}

    def hand_poses(self):
        """画面の指の設定 → {段階: (角度 6 個, 力)}。書き方がおかしければ ValueError"""
        out = {}
        for key, label in HAND_STEPS:
            ht, hf = self.hand_in[key]
            ang = [int(round(float(a))) for a in ht.value.replace("、", ",").split(",") if a.strip()]
            if len(ang) != 6 or not all(0 <= a <= 1000 for a in ang):
                raise ValueError(f"{label} の角度は 0〜1000 の数を 6 個：{ht.value}")
            out[key] = (ang, int(hf.value))
        return out

    def reset_hand(self):
        for key, label in HAND_STEPS:
            ang, f = self.hand_default[key]
            self.hand_in[key][0].value = ",".join(str(a) for a in ang)
            self.hand_in[key][1].value = f
        self.update_tags()

    def draw_scene(self):
        if getattr(self, "_loading", False):
            return
        self.update_tags()
        det, table = self.scene_inputs()
        vt, ft = slab_mesh(simcore.table_corners(table), float(self.n["thick"].value))
        self.server.scene.add_mesh_simple("/table", vt, ft, color=(200, 170, 120), opacity=0.85, flat_shading=True)
        vb, fb = bag_mesh(det, table)
        self.server.scene.add_mesh_simple("/bag", vb, fb, color=(240, 240, 245), flat_shading=True)
        if self.res and (det != self.res.get("det") or table != self.res.get("table")):
            self.md_now.content = "**場面を変えた。「計算する」を押すと、新しい場面で計算し直す**（今の再生は前の場面の物）"

    # ------------------------------------------------------------ 計算
    def aa_for(self):
        if self.dd_code.value == WT_LABEL:
            if WT_LABEL not in self.aa_cache:
                import asyncio, importlib.util
                try:
                    asyncio.get_event_loop()
                except RuntimeError:
                    asyncio.set_event_loop(asyncio.new_event_loop())
                spec = importlib.util.spec_from_file_location("arm_actions_wt", WT_ARM_ACTIONS)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.aa_cache[WT_LABEL] = mod
            return self.aa_cache[WT_LABEL], WT_LABEL
        commit = self.rec["commit"] if (self.dd_code.value == "記録の commit" and self.rec) else None
        if commit not in self.aa_cache:
            import asyncio    # arm_actions は読み込み時に asyncio.Lock() を作る。画面の処理の流れには既定のループが無いので用意する
            try:
                asyncio.get_event_loop()
            except RuntimeError:
                asyncio.set_event_loop(asyncio.new_event_loop())
            self.aa_cache[commit] = simcore.slide_sim.load_arm_actions(commit)
        return self.aa_cache[commit], commit

    def run(self):
        with self.lock:
            self.playing = False
            self.md_res.content = "計算中…"
            try:
                det, table = self.scene_inputs()
                aa, commit = self.aa_for()
                arm = self.dd_arm.value
                mode = "record" if self.dd_start.value == "記録の始めの手の位置" else "idle"
                q0, how = simcore.start_q(mode, self.rec, arm, aa)
                scale = TIME_SCALES[self.dd_scale.value]
                motion = {k: True for k, cb in self.cb_motion.items() if cb.value}
                hands = self.hand_poses()
                rx = self.relax_kw()
                res = simcore.simulate_slide(aa, det, table, raise_deg=float(self.n_raise.value), arm=arm, q0=q0,
                                             time_scale=scale, hand_poses=hands, motion=motion, points=self.plan_points(),
                                             retry=self.cb_retry.value, **rx)
                res["time_scale"] = scale
                if res["ok"] and (motion or scale != 1.0):    # 比べるため、g1 と同じ動き方でも計算する
                    with simcore.slide_sim.quiet():
                        base = simcore.simulate_slide(aa, det, table, raise_deg=float(self.n_raise.value), arm=arm,
                                                      q0=q0, hand_poses=hands, with_rest=False, **rx)
                    if base["ok"]:
                        res["baseline"] = {"total": base["steps"][-1]["t1"], "speed": base["max_joint_speed"]}
                res["start"], res["commit"], res["det"], res["table"] = how, commit or "PC の今のコード", det, table
                cl = None
                if res["ok"]:
                    cl = simcore.clearance_series(self.body, res, table, thick=float(self.n["thick"].value))
                    res["clearance_rows"] = simcore.summarize_clearance(res, cl)
            except Exception as e:      # 画面を止めないため、どんな失敗も結果欄に出す
                import traceback
                traceback.print_exc()
                self.md_res.content = f"計算できなかった：`{type(e).__name__}: {e}`"
                return
            self.res, self.cl = res, cl
            self.draw_result()

    def draw_result(self):
        res, cl, sc = self.res, self.cl, self.server.scene
        for h in getattr(self, "_marks", []):      # 前の計算の印を消す（名前の文字は球と一緒に消える）
            h.remove()
        m = self._marks = []
        mir = bool(res["plan"].get("mirrored"))      # 左腕の計画は左右反転した座標なので、表示では戻す
        disp = lambda p: (float(p[0]), -float(p[1]) if mir else float(p[1]), float(p[2]))
        pts = {k: disp(p) for k, p in (res["plan"].get("points") or {}).items()}
        rules = self.point_rules(res)
        for k, p in pts.items():
            m.append(sc.add_icosphere(f"/plan/{k}", radius=0.012, color=(30, 90, 200), position=p))
            sc.add_label(f"/plan/{k}/label", k + (" ［変更］" if k in res.get("points", {}) else ""),
                         position=(0, 0, 0.015), font_screen_scale=LABEL_SCALE)
        for k, p in (res["plan"].get("points_g1") or {}).items():      # 動かす前の g1 の点（灰色）
            if k in res.get("points", {}):
                m.append(sc.add_icosphere(f"/g1_pt/{k}", radius=0.008, color=GRAY, opacity=0.6, position=disp(p)))
        rp = ((res.get("check") or {}).get("raise") or {}).get("point") or res.get("points", {}).get("side")
        rp = disp(rp) if rp else None
        if rp:
            m.append(sc.add_icosphere("/plan/side", radius=0.012, color=(30, 90, 200), position=rp))
            sc.add_label("/plan/side/label", "side" + (" ［変更］" if "side" in res.get("points", {}) else ""),
                         position=(0, 0, 0.015), font_screen_scale=LABEL_SCALE)
        self.draw_gizmos(dict(pts, **({"side": rp} if rp else {})))
        rec_arm = self.rec["arm"] if self.rec else res["arm"]     # 実測の点の左右反転は、計算の腕ではなく記録の腕で決める
        for k, p in simcore.actual_points(self.rec, rec_arm).items():
            m.append(sc.add_icosphere(f"/actual/{k}", radius=0.01, color=(240, 120, 20), position=tuple(p)))
            sc.add_label(f"/actual/{k}/label", f"実測 {k}", position=(0, 0, -0.02), font_screen_scale=LABEL_SCALE)
        if cl and len(cl["tip"]) > 1:
            tip = np.array(cl["tip"])
            m.append(sc.add_line_segments("/tip_path", np.stack([tip[:-1], tip[1:]], 1), colors=(30, 90, 200), thickness=0.003))
        if not res["ok"]:      # 断られた：腕は始めの姿勢のまま
            self.urdf.update_cfg(self.body.cfg(np.array(res["q_start"]), [1000] * 6, res["arm"]))
            sc.add_icosphere("/closest", radius=0.001, color=GRAY, visible=False)
            self.md_now.content = "断られたので、動きは無い（腕は始めの姿勢のまま）"
        self.sl_t.max = float(res["t"][-1]) if res["ok"] else 0.0
        self.sl_t.value = 0.0
        self._want_t, self._shown_t = 0.0, None
        self.md_points.content = ("**青い球（中継点）の決め方**（g1 の potato_slide_plan が袋とテーブルから計算）<br>" +
                                  "<br>".join(f"{k}：{v}" for k, v in rules.items() if k in pts or (k == "side" and rp)))
        self.md_res.content = self.result_text()
        self.chart, self.chart_map = chart_image(res, cl, self.rec, with_map=True)
        self._cursor_x = None
        self.img.image = with_cursor(self.chart, self.chart_map, 0.0)

    def draw_gizmos(self, pts):
        """「青い球をつまんで動かす」が ON のとき、各点に移動つまみ（矢印）を出す。離すと計算し直す"""
        for h in getattr(self, "_gizmos", []):
            h.remove()
        self._gizmos = []
        if not self.cb_edit.value:
            return
        for k, p in pts.items():
            h = self.server.scene.add_transform_controls(f"/edit/{k}", scale=0.12, disable_rotations=True,
                                                         position=tuple(p), depth_test=False)
            h.on_drag_end(lambda e, k=k: self.point_moved(k, e.target.position))
            self._gizmos.append(h)

    def point_moved(self, k, pos):
        """つまみを離した：その点を覚え（画面の座標のまま）、必要なら計算し直す"""
        self.overrides[k] = [round(float(c), 4) for c in pos]
        self.show_overrides()
        if self.cb_auto.value:
            self.run()

    def show_overrides(self):
        if not self.overrides:
            self.md_edit.content = "動かした点：なし（g1 の計算どおり）"
            return
        self.md_edit.content = "動かした点（x, y, z m）：<br>" + "<br>".join(
            f"{k}：{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}" for k, v in self.overrides.items())

    def reset_points(self):
        self.overrides = {}
        self.show_overrides()
        self.run()

    def plan_points(self):
        """動かした点（画面の座標）→ 計画の座標（左腕は左右反転）"""
        mir = self.dd_arm.value == "left"
        return {k: [v[0], -v[1] if mir else v[1], v[2]] for k, v in self.overrides.items()}

    def point_rules(self, res):
        """青い球（g1 が計算した中継点）の決め方。値は g1 の arm_actions の定数から読む"""
        aa, _ = self.aa_for()
        hov = ((res.get("check") or {}).get("raise") or {}).get("hover_above_table_m")
        hov = aa.POTATO_SL_HOVER_M if hov is None else hov
        return {"hover": f"手前の端の {aa.POTATO_SL_PRE_M*100:.0f} cm 手前・テーブル上 {hov*100:.0f} cm",
                "lower": f"hover の真下・テーブル上 {res['plan'].get('touch_dz', aa.POTATO_SL_TOUCH_DZ)*100:.0f} cm（親指が触れる）",
                "slide": f"手前の端から {aa.POTATO_SL_INSERT_M*100:.0f} cm 奥・テーブル面に平行",
                "lift": f"slide の {aa.POTATO_SL_LIFT_M*100:.0f} cm 上",
                "side": "テーブルの右の端の外（候補から届く物を選ぶ）"}

    def result_text(self):
        res = self.res
        L = [f"始める姿勢：{res['start']}　コード：{res['commit']}　計算 {res.get('calc_s', '-')} s"]
        if res.get("hand_poses") and res["hand_poses"] != self.hand_default:
            L.append("**指の角度・力を変えた試し**（g1 とは違う）")
        if res.get("time_scale", 1.0) != 1.0:
            L.append(f"**動作の時間 {res['time_scale']} 倍の試し**（g1 とは違う。実機の追従の遅れは入っていない）")
        if not res["ok"] and res.get("points"):
            L.append("**青い球を動かした試し**：" + "、".join(res["points"]))
        if not res["ok"]:
            L.append(f"### 断られる（g1 でも腕は動かない）\n`{res['reason']}`")
            return "\n\n".join(L)
        L.append(f"### 通る（経路 {res.get('pre_route')}）　合計 {res['steps'][-1]['t1']:.1f} s")
        rt = res.get("retry")
        if rt is not None:
            L.append("**つかみ損ねたときの動き**：" + (f"途中で断られた：{rt['refused']}" if rt.get("refused") else
                     "指を開く → 外側（side）へよける → 2 回目 → 指を開く → 休みの位置、まで計算した"))
        if res.get("points"):
            L.append("**青い球を動かした試し**：" + "、".join(res["points"]) + "（g1 の計算とは違う点）")
        if res.get("motion"):
            L.append("**止まらない動きの試し**：" + "、".join(MOTION_SHORT[k] for k in res["motion"]))
        if res.get("baseline"):
            b, tot = res["baseline"], res["steps"][-1]["t1"]
            L.append(f"g1 と同じ動き方なら {b['total']:.1f} s → この試し {tot:.1f} s（{tot - b['total']:+.1f} s）。"
                     f"腕の関節の一番速い所 {b['speed']:.2f} → {res['max_joint_speed']:.2f} rad/s")
        rows = {r["label"]: r for r in res.get("clearance_rows", [])}
        tb = ["| 段階 | 時刻 s | 動く / 止まる s | テーブルとの距離 |", "|---|---|---|---|"]
        for s in res["steps"]:
            r = rows.get(s["label"], {})
            h = r.get("min_m")
            if h is None:
                hs = "上に無い"
            else:
                mark = "（触れてよい段階）" if r.get("contact_ok") else ("⚠" if h < WARN_M else "")
                if s["key"] == "lift":
                    mark += f"（始めの {simcore.LIFT_SKIP_S:.0f} s を除く）"
                hs = f"{h*100:.1f} cm {r['link']} {mark}"
            mv = f"{s['moving_s']} / {s['still_s']}" if s["kind"] == "arm" else f"（手 {simcore.HAND_S}）"
            tb.append(f"| {s['label']} | {s['t0']:.1f}〜{s['t1']:.1f} | {mv} | {hs} |")
        L.append("\n".join(tb))
        rest = res.get("rest") or {}
        L.append("戻る動き（すべらせた後から）：" + ("通る" if rest.get("ok") else f"断られる `{rest.get('reason')}`"))
        L.append("距離は公開モデルの部品の形で測った値（天板の中に入ると負）。手の基準点だけを見る g1 の確認より厳しめ。"
                 "実機の手は 1.5〜4 cm 沈むことがある。")
        return "\n\n".join(L)

    # ------------------------------------------------------------ 再生
    def show_time(self, t):
        res = self.res
        if not res or not res["ok"]:
            return
        n = int(np.clip(np.searchsorted(res["t"], t), 0, len(res["t"]) - 1))
        self.urdf.update_cfg(self.body.cfg(res["q"][n], res["hand"][n], res["arm"]))
        if getattr(self, "chart", None) is not None:      # チャートの赤い縦線を今の時刻へ（線の位置が変わったときだけ送る）
            m = self.chart_map
            x = int(round(m["px"][0] + (m["off"] + t - m["xlim"][0]) / (m["xlim"][1] - m["xlim"][0]) * (m["px"][1] - m["px"][0])))
            if x != getattr(self, "_cursor_x", None):
                self._cursor_x = x
                self.img.image = with_cursor(self.chart, m, t)
        s = simcore.step_at(res, t)
        off = (getattr(self, "chart_map", None) or {}).get("off", 0.0)
        txt = f"**{t:.2f} s**（チャート上 {t + off:.2f} s）　{s['label'] if s else ''}"
        if self.cl and self.cl["t"]:
            k = int(np.argmin(np.abs(np.array(self.cl["t"]) - t)))
            h, link, pt = self.cl["h"][k], self.cl["link"][k], self.cl["pt"][k]
            ok = bool(s) and s["key"] in simcore.TABLE_CONTACT_OK
            if h is not None:
                self.server.scene.add_icosphere("/closest", radius=0.008, color=color_for(h, ok), position=tuple(pt))
                txt += f"　テーブルに一番近い部品：{link} {h*100:.1f} cm"
            else:
                self.server.scene.add_icosphere("/closest", radius=0.001, color=GRAY, position=(0, 0, 0), visible=False)
                txt += "　テーブルの上に部品なし"
        self.md_now.content = txt

    def _toggle_play(self):
        if not self.res:
            self.md_now.content = "**再生できる動きがない**：先に「4. 動作」の「計算する」を押す"
            return
        if not self.res["ok"]:
            self.md_now.content = "**再生できる動きがない**：この場面では g1 の計算で断られる（腕は動かない）。理由は「6. 結果」"
            return
        self.playing = not self.playing
        if self.playing and self.res and self.sl_t.value >= self.sl_t.max - 1e-6:
            self.sl_t.value = 0.0
            self._want_t = 0.0
        elif self.playing:
            self._want_t = float(self.sl_t.value)

    def loop(self):
        last = time.time()
        while True:
            time.sleep(0.05)
            now = time.time()
            if self.playing and self.res and self.res["ok"]:
                sp = float(self.dd_speed.value.split()[0])
                t = min(getattr(self, "_want_t", 0.0) + (now - last) * sp, self.sl_t.max)
                self._want_t = round(t, 2)
                self.sl_t.value = self._want_t
                if t >= self.sl_t.max:
                    self.playing = False
            last = now
            want = getattr(self, "_want_t", None)
            if want is not None and want != getattr(self, "_shown_t", None) and self.res:
                self._shown_t = want
                try:
                    self.show_time(want)
                except Exception as e:       # 表示の失敗で再生を止めない
                    print(f"[show_time] {e}")

    # ------------------------------------------------------------ 要約の書き出し
    def write_brief(self):
        res = self.res
        if not res:
            self.md_brief.content = "先に「計算する」を押す"
            return
        os.makedirs(OUT, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        s = simcore.summary(res, res.get("clearance_rows"))
        s.update(start=res["start"], commit=res["commit"], record=self.rec["name"] if self.rec else None,
                 bag=res["det"], table=res["table"])
        jpath = os.path.join(OUT, f"brief_{stamp}.json")
        json.dump(s, open(jpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        md = [f"# slide 把持のシミュレーション結果（{stamp}）", "",
              "PC のシミュレーター（g1 と同じ arm_actions の関数を呼ぶ）の結果。ロボットでは試していない。", "",
              f"- 記録：{s['record']}　コード：{s['commit']}　腕：{s['arm']}　始める姿勢：{s['start']}",
              f"- 袋：x {res['det']['x']:.3f}, y {res['det']['y']:.3f}, 向き {res['det'].get('angle_deg')}°",
              f"- テーブル：手前の端 x {res['table']['near_x']:.3f}", "", self.result_text(), "",
              f"数値の全部：`{os.path.relpath(jpath, simcore.REPO).replace(os.sep, '/')}`"]
        cpath = os.path.join(OUT, f"brief_{stamp}_chart.png")
        import PIL.Image
        PIL.Image.fromarray(self.chart).save(cpath)
        md.insert(-1, f"タイミングチャート：`{os.path.relpath(cpath, simcore.REPO).replace(os.sep, '/')}`")
        mpath = os.path.join(OUT, f"brief_{stamp}.md")
        open(mpath, "w", encoding="utf-8").write("\n".join(md))
        self.md_brief.content = f"書き出した：`{os.path.relpath(mpath, simcore.REPO).replace(os.sep, '/')}`"


def main():
    app = App()
    port = app.server.get_port()     # 8088 が使用中なら viser は次の番号を使う
    print(f"\nブラウザで http://localhost:{port} を開いてください（止めるときは Ctrl+C）\n", flush=True)
    app.loop()


if __name__ == "__main__":
    main()
