"""袋の位置を格子で変えて、slide 把持の計算（potato_slide_solve と、すべらせた先からの potato_slide_rest_solve）を
PC で回し、通る・断られる（理由）を数える。設定の値を入れ替えて比べるため。ロボットは動かさない。

使い方（リポジトリの一番上で）：
  python .local-docs/sim/flow_sweep.py                    # 今の設定
  python .local-docs/sim/flow_sweep.py --variant <名前>   # VARIANTS の案で
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np            # noqa: E402
import slide_sim              # noqa: E402

BAG_XS = np.round(np.arange(0.34, 0.4801, 0.02), 3)
BAG_YS = {"right": np.round(np.arange(-0.25, 0.1001, 0.05), 3), "left": np.round(np.arange(-0.10, 0.2501, 0.05), 3)}

# 案：arm_actions の定数（と、必要なら関数）を差し替える
def _side_x_cap(cap):
    """横の中継点の x を cap 以下にする（地図：y -0.35〜-0.42 は x 0.30 以下なら高さ 25 cm に届く）"""
    def patch(aa):
        orig = aa._sl_side_points
        return lambda table, x, table_z: orig(table, min(float(x), cap), table_z)
    return patch


def _rest_side_x_cap(cap):
    """戻る動き（potato_slide_rest_solve）だけ、横の中継点の x を cap 以下にする（案 A の実装と同じ範囲）"""
    def patch(aa):
        orig_rest, orig_side = aa.potato_slide_rest_solve, aa._sl_side_points

        def rest(robot, table, arm="right"):
            aa._sl_side_points = lambda t, x, tz: orig_side(t, min(float(x), cap), tz)
            try:
                return orig_rest(robot, table, arm)
            finally:
                aa._sl_side_points = orig_side
        return rest
    return patch


VARIANTS = {
    "rest_sidex030": {"potato_slide_rest_solve": _rest_side_x_cap(0.30)},
    "current": {},
    "sidex030": {"_sl_side_points": _side_x_cap(0.30)},
    "sidex028": {"_sl_side_points": _side_x_cap(0.28)},
    "sidex032": {"_sl_side_points": _side_x_cap(0.32)},
    "sidex030_split8": {"_sl_side_points": _side_x_cap(0.30), "POTATO_SL_SPLITS": (1, 2, 4, 8)},
}


def apply_variant(aa, name):
    for k, v in VARIANTS[name].items():
        setattr(aa, k, v(aa) if callable(v) else v)


def reason(msg):
    """断られた理由を短く分類する"""
    m = msg or ""
    if m.startswith("no table in front"):
        return "テーブルが手前に無い"
    if m.startswith("no side point works"):
        return "横の中継点・手前の上に届かない"
    if m.startswith("lower"):
        return "下ろす道"
    if m.startswith("slide"):
        return "すべらせる道"
    if m.startswith("lift"):
        return "持ち上げ"
    if m.startswith("raise"):
        return "持ち上げの途中でテーブルに近い"
    if m.startswith("no way back"):
        return "戻り：横の中継点に届かない"
    if m.startswith("cannot go straight up"):
        return "戻り：真上に上がれない"
    return m[:40]


def sweep(aa, det0, table, raise_deg, arm):
    rows = []
    for bx in BAG_XS:
        for by in BAG_YS[arm]:
            det = dict(det0, x=float(bx), y=float(by))
            robot = slide_sim.FakeRobot()
            out = slide_sim.run(aa, det, table, raise_deg=raise_deg, arm=arm, robot=robot, verbose=False)
            row = {"arm": arm, "bag_x": float(bx), "bag_y": float(by)}
            if "error" in out:
                row.update(grasp="NG", why=reason(out["error"]), msg=out["error"][:300])
            else:
                s = out["solved"]
                row.update(grasp="OK", hover_h=s["check"]["raise"].get("hover_above_table_m"),
                           side=s["check"]["raise"].get("candidate"), route=s["pre_route"])
                q = robot.q()
                if arm == "left":    # 偽のロボットの左腕に、反転した答えを入れる
                    for k in range(7):
                        q[15 + k] = aa._MIRROR_SIGNS[k] * s["joints"]["slide"][-1][k]
                else:
                    q[22:29] = s["joints"]["slide"][-1]
                try:
                    with slide_sim.quiet():
                        rr = aa.potato_slide_rest_solve(slide_sim.FakeRobot(q), table, arm=arm)
                    row.update(back="OK", back_side=rr["check"].get("side_candidate"))
                except RuntimeError as e:
                    row.update(back="NG", back_why=reason(str(e)), back_msg=str(e)[:300])
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="current")
    ap.add_argument("--raise-deg", type=float, default=10.0)
    ap.add_argument("--arms", default="right,left")
    a = ap.parse_args()
    aa = slide_sim.load_arm_actions(None)
    apply_variant(aa, a.variant)
    rec, det, table = slide_sim.bag_and_table(slide_sim.DEFAULT_RECORD)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    allrows = []
    for arm in a.arms.split(","):
        rows = sweep(aa, det, table, a.raise_deg, arm)
        allrows += rows
        c = collections.Counter(r["grasp"] if r["grasp"] == "NG" else ("OK" if r.get("back") == "OK" else "OK/戻りNG")
                                for r in rows)
        why = collections.Counter(r.get("why") or r.get("back_why") for r in rows if r["grasp"] == "NG" or r.get("back") == "NG")
        print(f"[{a.variant}] {arm}: {dict(c)}  理由 {dict(why)}", flush=True)
        # 表：行 = 袋の x、列 = 袋の y。O 通る、B 把持は通るが戻りで断られる、T テーブルが手前に無い、X その他で断られる
        print("     y: " + " ".join(f"{y:+.2f}" for y in BAG_YS[arm]))
        for bx in BAG_XS:
            cells = []
            for by in BAG_YS[arm]:
                r = next(r for r in rows if r["bag_x"] == bx and r["bag_y"] == by)
                cells.append("  O  " if r["grasp"] == "OK" and r.get("back") == "OK" else
                             "  B  " if r["grasp"] == "OK" else "  T  " if r["why"].startswith("テーブル") else "  X  ")
            print(f"x {bx:.2f} " + " ".join(cells))
    json.dump(allrows, open(os.path.join(HERE, "out", f"sweep_{a.variant}_raise{int(a.raise_deg)}.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
