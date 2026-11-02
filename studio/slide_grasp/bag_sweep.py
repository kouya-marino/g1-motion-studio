"""袋の位置と向きを変えて、slide 把持の計算（g1 と同じ potato_slide_plan → potato_slide_solve）が通るか・
断られるならどの理由かを数える。ロボットは動かさない。

使い方（リポジトリの一番上で）：
  python .local-docs/g1sim/bag_sweep.py                  # 右手と左手、20:17 の記録のテーブル
  python .local-docs/g1sim/bag_sweep.py --arms right --long 0.20 --short 0.14
結果：out/sweep_<腕>.json と out/sweep_<腕>.png（向きごとの地図）
"""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simcore                # noqa: E402
import numpy as np            # noqa: E402

ANGLES = [0, 30, 60, 90, 120, 150]          # 袋の長辺の向き（度）。0 = 前後、90 = 左右（180 で同じ向きに戻る）
XS = np.round(np.arange(0.30, 0.5001, 0.02), 3)
YS = {"right": np.round(np.arange(-0.30, 0.0501, 0.05), 3), "left": np.round(np.arange(-0.05, 0.3001, 0.05), 3)}

# 断られた理由の分類（g1 の RuntimeError の文の始まり）。地図の記号と色
REASONS = [("no table in front", "T", "テーブルが手前に無い（袋が手前すぎ）", "#bbbbbb"),
           ("no side point works", "S", "横の中継点・手前の上（hover）に届かない", "#e15759"),
           ("no hover height works", "H", "真上に上げてから hover に届かない", "#ff9da7"),
           ("raise", "R", "上げる途中でテーブルに近い", "#f28e2b"),
           ("lower", "L", "下ろす道（届かない・曲がる）", "#b07aa1"),
           ("slide", "D", "すべらせる道（届かない・曲がる）", "#9c755f"),
           ("lift", "U", "持ち上げに届かない", "#76b7b2"),
           ("the table", "P", "テーブルの面・端が測れていない", "#888888")]
OK_COLOR = "#59a14f"


def classify(msg):
    for head, mark, ja, col in REASONS:
        if (msg or "").startswith(head):
            return mark
    return "?"


def run(aa, base_det, table, arm, raise_deg, long_m, short_m):
    rows = []
    for ang in ANGLES:
        for x in XS:
            for y in YS[arm]:
                det = dict(base_det, x=float(x), y=float(y), angle_deg=float(ang), long_m=long_m, short_m=short_m,
                           axis=[float(np.cos(np.radians(ang))), float(np.sin(np.radians(ang)))], axis_confident=True)
                kw = {"arm": arm}
                plan = aa.potato_slide_plan(det, table=table, raise_deg=raise_deg, **kw)
                row = {"angle": ang, "x": float(x), "y": float(y), "yaw_deg": plan["yaw_deg"], "capped": plan["yaw_capped"],
                       "slide_dir": plan["slide_dir"]}
                try:
                    with simcore.slide_sim.quiet():
                        s = aa.potato_slide_solve(simcore.CaptureRobot(), plan)
                    row.update(ok=True, route=s.get("pre_route"),
                               hover_h=(s["check"].get("raise") or {}).get("hover_above_table_m"))
                except RuntimeError as e:
                    row.update(ok=False, mark=classify(str(e)), msg=str(e)[:400])
                rows.append(row)
    return rows


def draw(rows, arm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
    color = {m: c for _, m, _, c in REASONS}
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
    for ax, ang in zip(axes.flat, ANGLES):
        for r in (r for r in rows if r["angle"] == ang):
            c = OK_COLOR if r["ok"] else color.get(r.get("mark"), "#000")
            ax.add_patch(plt.Rectangle((r["y"] - 0.024, r["x"] - 0.0095), 0.048, 0.019, color=c))
            ax.text(r["y"], r["x"], "○" if r["ok"] else r.get("mark", "?"), ha="center", va="center", fontsize=8,
                    color="white")
        # 袋の向き（長辺）を絵で：中央に小さな長方形
        a = np.radians(ang)
        ax.annotate("", xy=(0.0 + 0.03 * np.sin(a) * (-1 if arm == "right" else 1) * 0, 0), xytext=(0, 0))
        ax.set_title(f"袋の長辺の向き {ang}°（0 = 前後、90 = 左右）", fontsize=11)
        ax.set_xlim(max(YS[arm]) + 0.04, min(YS[arm]) - 0.04)      # 左（+y）を左に描く（ロボットの後ろから見た向き）
        ax.set_ylim(min(XS) - 0.02, max(XS) + 0.02)
        ax.set_xlabel("袋の中心 y（m、+ が左）")
        ax.set_ylabel("袋の中心 x（m、前）")
        ax.grid(alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=OK_COLOR, label="○ 通る")] + \
        [plt.Rectangle((0, 0), 1, 1, color=c, label=f"{m} {ja}") for _, m, ja, c in REASONS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=simcore.slide_sim.DEFAULT_RECORD)
    ap.add_argument("--arms", default="right,left")
    ap.add_argument("--long", type=float, default=0.20)
    ap.add_argument("--short", type=float, default=0.14)
    ap.add_argument("--raise-deg", type=float, default=10.0)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    rec = simcore.load_record(a.record)
    aa = simcore.slide_sim.load_arm_actions(a.commit)
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    for arm in a.arms.split(","):
        t0 = time.time()
        rows = run(aa, rec["det"], rec["table"], arm, a.raise_deg, a.long, a.short)
        json.dump(rows, open(os.path.join(out, f"sweep_{arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        title = (f"{'右手' if arm == 'right' else '左手'}：袋 {a.long*100:.0f}×{a.short*100:.0f} cm、raise_deg {a.raise_deg:.0f}、"
                 f"テーブル = {rec['name']}（手前の端 x {rec['table']['near_x']:.3f}）、コード {a.commit or 'PC の今のコード'}")
        draw(rows, arm, os.path.join(out, f"sweep_{arm}.png"), title)
        c = collections.Counter("○" if r["ok"] else r["mark"] for r in rows)
        print(f"{arm}: {dict(c)}  ({time.time() - t0:.0f} s)", flush=True)
        for ang in ANGLES:
            cc = collections.Counter("○" if r["ok"] else r["mark"] for r in rows if r["angle"] == ang)
            print(f"  {ang:3d} deg: {dict(cc)}", flush=True)


if __name__ == "__main__":
    main()
