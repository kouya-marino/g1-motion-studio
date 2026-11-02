"""slide 把持の制約をゆるめる案を、シミュレーターの中だけで比べる（g1 のコードは変えない）。

案ごとに、袋の位置と向きを変えて potato_slide_solve が通る数を数える。
  python .local-docs/g1sim/relax.py --variant V2 --arm right
  python .local-docs/g1sim/relax.py --summary
結果：out/relax_<案>_<腕>.json

すべらせる向きを選ぶ部分（g1 では potato_slide_plan の中で「一番前を向いた辺」に決め打ち）だけは、
向きを指定できるように、ここに写してある（plan_with_dir）。ほかは g1 の関数をそのまま呼ぶ。
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simcore                # noqa: E402
import numpy as np            # noqa: E402

ANGLES = [0, 30, 60, 90, 120, 150]
XS = np.round(np.arange(0.30, 0.4801, 0.03), 3)
YS = np.round(np.arange(-0.30, 0.3001, 0.05), 3)
LONG, SHORT = 0.20, 0.14

# 案：(説明, 設定)。設定のキー
#   pre_m：親指を下ろす点の袋の手前の端からの距離（g1 0.05）
#   edges：袋の 4 辺から、ひねりの小さい順にすべらせる向きを選んで順に試す（g1 は一番前を向いた辺だけ）
#   out_cap / in_cap：手首を体の外側 / 内側へひねる上限（度）。g1 は両方 34°（越えると上限で止める）
#   path_dev / splits：下ろす・すべらせる道のまっすぐさの許容（g1 0.003 m、(1, 2, 4)）
#   margin：テーブルの手前の端からの余裕（g1 0.02 m）
#   other_arm：その腕で断られたら、もう一方の腕でも試す
VARIANTS = {
    "V0": ("今の g1", {}),
    "V1": ("(c) 親指を下ろす点 5→3 cm", {"pre_m": 0.03}),
    "V2": ("V1 + (b) 別の辺も試す（外側 34°・内側 5° まで）", {"pre_m": 0.03, "edges": True, "out_cap": 34, "in_cap": 5}),
    "V3": ("V2 の外側を 90° まで（横向きにすべらせる）", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 5}),
    "V4": ("V3 + 内側も 90° まで（右手で右→左など）", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 90}),
    "V5": ("V3 + 道のまっすぐさ 3→6 mm・8 分割まで", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 5,
                                                  "path_dev": 0.006, "splits": (1, 2, 4, 8)}),
    "V6": ("V5 + テーブルの端の余裕 2→1 cm", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 5,
                                         "path_dev": 0.006, "splits": (1, 2, 4, 8), "margin": 0.01}),
    "V7": ("V6 + hover の高さの候補に 15・13 cm を足す", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 5,
                                                   "path_dev": 0.006, "splits": (1, 2, 4, 8), "margin": 0.01,
                                                   "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13)}),
    "V8": ("V7 + raise_deg を 10・0・20 と順に試す", {"pre_m": 0.03, "edges": True, "out_cap": 90, "in_cap": 5,
                                                "path_dev": 0.006, "splits": (1, 2, 4, 8), "margin": 0.01,
                                                "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13), "raises": (10.0, 0.0, 20.0)}),
    "V9": ("V1 + hover 15・13 cm + raise_deg 10・0・20（向きの選び方・道・余裕は g1 のまま）",
           {"pre_m": 0.03, "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13), "raises": (10.0, 0.0, 20.0)}),
    "V10": ("A〜E（向きの選び方は g1 のまま）", {"pre_m": 0.03, "path_dev": 0.006, "splits": (1, 2, 4, 8),
                                                "margin": 0.01, "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13),
                                                "raises": (10.0, 0.0, 20.0)}),
    "V11": ("V10 + hover では向きを気にせず、下ろす途中で合わせる", {"pre_m": 0.03, "path_dev": 0.006, "splits": (1, 2, 4, 8),
                                                "margin": 0.01, "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13),
                                                "raises": (10.0, 0.0, 20.0), "free": True}),
    "V12": ("V11 + (b) 別の辺・横向き・右→左も試す（外側・内側 90° まで）", {"pre_m": 0.03, "edges": True, "out_cap": 90,
                                                "in_cap": 90, "path_dev": 0.006, "splits": (1, 2, 4, 8),
                                                "margin": 0.01, "hovers": (0.25, 0.22, 0.20, 0.18, 0.15, 0.13),
                                                "raises": (10.0, 0.0, 20.0), "free": True}),
}


def plan_with_dir(aa, det, table, raise_deg, arm, d, half, edge, pre_m):
    """potato_slide_plan（arm_actions.py:2088-2146）と同じ計算で、すべらせる向き d（計画の座標、単位ベクトル）を
    指定した物。ひねりの上限では止めない（上限は呼ぶ側で候補を選ぶときに使う）"""
    from upper_body import potato_table_edge
    if arm == "left":
        table = aa._sl_mirror_table(table)
    touch_dz = aa.POTATO_SL_TOUCH_DZ
    finger = math.radians(aa.POTATO_SL_FINGER_DEG)
    yaw = (math.atan2(d[1], d[0]) - finger + math.pi) % (2 * math.pi) - math.pi
    w = (math.cos(finger + yaw), math.sin(finger + yaw))
    cx, cy = det["x"] + aa.POTATO_SL_X_TRIM, det["y"] + aa.POTATO_SL_Y_TRIM
    ex, ey = cx - half * d[0], cy - half * d[1]
    px, py = ex - pre_m * w[0], ey - pre_m * w[1]
    sx, sy = ex + aa.POTATO_SL_INSERT_M * w[0], ey + aa.POTATO_SL_INSERT_M * w[1]
    table_z = lambda x_, y_: potato_table_edge.plane_z(table, x_, y_)
    z_lower = table_z(px, py) + touch_dz
    z_slide = table_z(sx, sy) + touch_dz
    z_hover = max(table_z(px, py) + aa.POTATO_SL_HOVER_M, z_lower + 0.02)
    r0, p0, y0 = aa.POTATO_SL_PALM_RPY
    level_m = aa._axis_rotation(np.array([w[1], -w[0], 0.0]), math.radians(raise_deg)) @ \
        aa._rpy_matrix(r0, p0, y0 + aa.POTATO_SL_YAW_SIGN * yaw)
    rpy = aa._matrix_rpy(aa.potato_slide_table_tilt(table) @ level_m)
    r4 = lambda p: [round(float(c), 4) for c in p]
    return {"edge": edge, "slide_dir": r4(d), "hand_dir": r4(w), "yaw_deg": round(math.degrees(yaw), 1),
            "arm": arm, "mirrored": arm == "left", "rpy": r4(rpy), "table": table, "table_plane_used": True,
            "near_edge": r4((ex, ey)), "z_table_at_lower": round(float(table_z(px, py)), 4), "touch_dz": touch_dz,
            "raise_deg": raise_deg, "side_candidates": aa._sl_side_points(table, px, table_z),
            "points": {"hover": r4((px, py, z_hover)), "lower": r4((px, py, z_lower)),
                       "slide": r4((sx, sy, z_slide)), "lift": r4((sx, sy, z_slide + aa.POTATO_SL_LIFT_M))}}


def edge_candidates(det, arm, out_cap, in_cap):
    """袋の 4 辺（の外向き）を、すべらせる向きの候補にする。計画の座標（左腕は左右反転）で、
    ひねり（yaw）が上限の中の物を、ひねりの小さい順に。yaw < 0 = 体の外側（右手なら右）"""
    a = math.radians(det["angle_deg"] if arm != "left" else (180.0 - det["angle_deg"]) % 180.0)
    u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    cands = [(u, LONG / 2, "short"), ((-u[0], -u[1]), LONG / 2, "short"),
             (v, SHORT / 2, "long"), ((-v[0], -v[1]), SHORT / 2, "long")]
    out = []
    for d, half, edge in cands:
        yaw = math.degrees(math.atan2(d[1], d[0]))
        if -out_cap - 1e-6 <= yaw <= in_cap + 1e-6:
            out.append((abs(yaw), d, half, edge, yaw))
    return [c[1:] for c in sorted(out)]


def try_one(aa, det, table, arm, cfg, raise_deg=10.0):
    """1 つの袋を 1 つの腕で。(通るか, 理由の記号, 使った向きの yaw)。cfg["raises"] があれば順に試す"""
    first = None
    for rd in cfg.get("raises", (raise_deg,)):
        ok, mark, yaw = _try_one(aa, det, table, arm, cfg, rd)
        if ok:
            return ok, mark, yaw
        first = first or (ok, mark, yaw)
    return first


def _try_one(aa, det, table, arm, cfg, raise_deg):
    import bag_sweep
    pre_m = cfg.get("pre_m", aa.POTATO_SL_PRE_M)
    plans = []
    if cfg.get("edges"):
        dm = dict(det, y=-det["y"]) if arm == "left" else det
        for d, half, edge, yaw in edge_candidates(det, arm, cfg["out_cap"], cfg["in_cap"]):
            plans.append(plan_with_dir(aa, dm, table, raise_deg, arm, d, half, edge, pre_m))
    if not plans:      # g1 と同じ選び方（一番前を向いた辺、ひねりは 34° で止める）
        aa.POTATO_SL_PRE_M = pre_m
        plans.append(aa.potato_slide_plan(det, table=table, raise_deg=raise_deg, arm=arm))
    first_err = None
    for plan in plans:
        try:
            with simcore.slide_sim.quiet():
                if cfg.get("free"):
                    import free_hover
                    s = free_hover.solve_free(aa, simcore.CaptureRobot(), plan)
                    return True, "○" if s["check"]["hover_yaw_frac"] == 1.0 else "◎", plan.get("yaw_deg")
                aa.potato_slide_solve(simcore.CaptureRobot(), plan)
            return True, "○", plan.get("yaw_deg")
        except RuntimeError as e:
            first_err = first_err or str(e)
    return False, bag_sweep.classify(first_err), None


def run(variant, arm, record):
    rec = simcore.load_record(record)
    aa = simcore.slide_sim.load_arm_actions(None)
    cfg = VARIANTS[variant][1]
    if "path_dev" in cfg:
        aa.POTATO_SL_PATH_MAX_DEV_M = cfg["path_dev"]
    if "splits" in cfg:
        aa.POTATO_SL_SPLITS = cfg["splits"]
    if "margin" in cfg:
        aa.POTATO_SL_TABLE_MARGIN_M = cfg["margin"]
    if "hovers" in cfg:
        aa.POTATO_SL_HOVER_CANDIDATES = cfg["hovers"]
    rows = []
    for ang in ANGLES:
        for x in XS:
            for y in YS:
                det = dict(rec["det"], x=float(x), y=float(y), angle_deg=float(ang), long_m=LONG, short_m=SHORT,
                           axis=[math.cos(math.radians(ang)), math.sin(math.radians(ang))], axis_confident=True)
                ok, mark, yaw = try_one(aa, det, rec["table"], arm, cfg)
                rows.append({"angle": ang, "x": float(x), "y": float(y), "ok": ok, "mark": mark, "yaw": yaw})
    return rows


def summary():
    res = {}
    for f in glob.glob(os.path.join(HERE, "out", "relax_V*_*.json")):
        v, arm = os.path.basename(f)[6:-5].split("_")
        res[(v, arm)] = json.load(open(f, encoding="utf-8"))
    for v in sorted({k[0] for k in res}):
        line = [f"{v} {VARIANTS[v][0]}"]
        both = {}
        for arm in ("right", "left"):
            rows = res.get((v, arm))
            if not rows:
                continue
            c = collections.Counter(r["mark"] for r in rows)
            line.append(f"{arm}: 通る {c['○'] + c['◎']}/{len(rows)}（うち新しい動き方 {c['◎']}） {dict((k, n) for k, n in c.items() if k not in '○◎')}")
            for r in rows:
                both.setdefault((r["angle"], r["x"], r["y"]), []).append((arm, r["ok"]))
        # 腕の決まり（g1：y < 0 は右手、y >= 0 は左手）と、断られたらもう一方も試す
        if len(both) and all(len(a) == 2 for a in both.values()):
            rule = sum(dict(a)["right" if k[2] < 0 else "left"] for k, a in both.items())
            either = sum(any(ok for _, ok in a) for a in both.values())
            line.append(f"腕の決まりどおり 通る {rule}/{len(both)}、もう一方の腕も試す 通る {either}/{len(both)}")
            for ang in ANGLES:
                ks = [k for k in both if k[0] == ang]
                line.append(f"   {ang:3d}°: 決まりどおり {sum(dict(both[k])['right' if k[2] < 0 else 'left'] for k in ks)}"
                            f" / 両腕 {sum(any(ok for _, ok in both[k]) for k in ks)} / {len(ks)}")
        print("\n  ".join(line))


def draw_map(variant):
    """腕の決まり（y < 0 は右手）どおりの結果を、袋の向きごとの地図に描く。out/relax_<案>_map.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import bag_sweep
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
    rows = {}
    for arm in ("right", "left"):
        for r in json.load(open(os.path.join(HERE, "out", f"relax_{variant}_{arm}.json"), encoding="utf-8")):
            if (r["y"] < 0) == (arm == "right"):
                rows[(r["angle"], r["x"], r["y"])] = r
    color = {m: c for _, m, _, c in bag_sweep.REASONS}
    color.update({"○": bag_sweep.OK_COLOR, "◎": "#1f77b4"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
    for ax, ang in zip(axes.flat, ANGLES):
        n = 0
        for (a, x, y), r in rows.items():
            if a != ang:
                continue
            n += r["ok"]
            ax.add_patch(plt.Rectangle((y - 0.024, x - 0.014), 0.048, 0.028, color=color.get(r["mark"], "#000")))
            ax.text(y, x, r["mark"], ha="center", va="center", fontsize=8, color="white")
        ax.set_title(f"袋の長辺の向き {ang}°：通る {n}", fontsize=11)
        ax.set_xlim(0.34, -0.34)
        ax.set_ylim(min(XS) - 0.02, max(XS) + 0.02)
        ax.set_xlabel("袋の中心 y（m、+ が左。y < 0 は右手）")
        ax.set_ylabel("袋の中心 x（m、前）")
        ax.grid(alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=bag_sweep.OK_COLOR, label="○ 通る（今の動き方）"),
               plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="◎ 通る（hover では向きを気にせず、下ろす途中で合わせる）")] +         [plt.Rectangle((0, 0), 1, 1, color=c, label=f"{m} {ja}") for _, m, ja, c in bag_sweep.REASONS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10)
    fig.suptitle(f"{variant} {VARIANTS[variant][0]}：通る {sum(r['ok'] for r in rows.values())} / {len(rows)}", fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(os.path.join(HERE, "out", f"relax_{variant}_map.png"), dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    ap.add_argument("--arm", default="right")
    ap.add_argument("--record", default=simcore.slide_sim.DEFAULT_RECORD)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--map", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
        return
    if a.map:
        draw_map(a.variant)
        return
    t0 = time.time()
    rows = run(a.variant, a.arm, a.record)
    json.dump(rows, open(os.path.join(HERE, "out", f"relax_{a.variant}_{a.arm}.json"), "w", encoding="utf-8"))
    c = collections.Counter(r["mark"] for r in rows)
    print(f"{a.variant} {a.arm}: {dict(c)} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
