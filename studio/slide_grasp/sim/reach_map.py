"""届く範囲の地図：テーブルの上の位置 (x, y) ごとに、手のひらを slide 把持の向き（plan["rpy"]）に保ったまま
手の基準点 right_hand_tip が届く高さ（テーブル面から）を求める。ロボットは動かさない（PC だけの計算）。

判定は G1 と同じ（arm_actions._sl_solve_pose_once）：IK → 関節の上限で切る → 順運動学で
位置の誤差 ≤ POTATO_SL_MAX_POS_M（1 cm）かつ角度の誤差 ≤ POTATO_SL_MAX_ORI_RAD（約 1.1°）なら「届く」。
空中の点の基準（角度 ≤ POTATO_SL_RAISE_MAX_ORI_RAD、約 20°）でも判定して残す。
IK の出発点：G1 と同じ「持ち上げた姿勢（SpongeGrabbing_1）」と「肩だけ開いた姿勢」、それに 1 段下の高さの答え。
左手は、G1 と同じく左右反転して右手として計算する（y -> -y、テーブルも反転）。

使い方（リポジトリの一番上で）：python .local-docs/sim/reach_map.py   （数分かかる）
出力：.local-docs/sim/out/reach_<arm>_raise<deg>.csv、.png、reach_summary.md
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np            # noqa: E402
import slide_sim              # noqa: E402

OUT = os.path.join(HERE, "out")
XS = np.round(np.arange(0.15, 0.5001, 0.025), 3)
YS = np.round(np.arange(-0.45, 0.4501, 0.05), 3)
HS = np.round(np.arange(0.08, 0.3001, 0.02), 3)


def seeds(aa, robot, arm):
    """G1 の potato_slide_solve と同じ出発点：(q, base)。"""
    from upper_body import arm_positions
    _, base0 = aa._sl_initial(robot, arm)
    a0 = arm_positions.SpongeGrabbingPreparation(base0, dt_total=1.0, dt_action=0.85)
    a1 = arm_positions.SpongeGrabbing_1(a0.target_pos, dt_total=1.0, dt_action=0.85)
    rs = arm_positions.RightShoulderPitchIdx
    q_now = aa._sl_q_now(robot, arm)
    j_ab = aa._sl_abduct_joints(base0)
    return q_now, base0, [aa._sl_with_arm(q_now, a1.target_pos[rs:rs + 7]), aa._sl_with_arm(q_now, j_ab)]


def pose_err(aa, robot, q_seed, base0, xyz, rpy):
    """_sl_solve_pose_once と同じ判定の数値（例外は出さない）：(q, 位置の誤差 m, 角度の誤差 rad)"""
    from upper_body import arm_positions
    rs = arm_positions.RightShoulderPitchIdx
    sol, _ = robot.model_kinematics.solve_right_arm_ik(q_seed, xyz, rpy)
    joints = [float(j) for j in aa._sl_action(base0, sol, 1.0).target_pos[rs:rs + 7]]
    q = aa._sl_with_arm(q_seed, joints)
    _, _, pe, oe = aa.potato_slide_pose_error(robot, q, xyz, rpy)
    return q, pe, oe


def bag_at(x, y):
    """まっすぐ前へすべらせる袋（軸を使わない：長辺/短辺 < 1.2）"""
    return {"x": float(x), "y": float(y), "angle_deg": 0.0, "long_m": 0.15, "short_m": 0.15}


def compute(aa, table, arm, raise_deg):
    robot = slide_sim.FakeRobot()
    q_now, base0, fixed_seeds = seeds(aa, robot, arm)
    strict_pos, strict_ori, loose_ori = aa.POTATO_SL_MAX_POS_M, aa.POTATO_SL_MAX_ORI_RAD, aa.POTATO_SL_RAISE_MAX_ORI_RAD
    rows = []
    for x in XS:
        for y in YS:
            plan = aa.potato_slide_plan(bag_at(x, y), table=table, raise_deg=raise_deg, arm=arm)
            rpy = plan["rpy"]
            tab = plan["table"]                      # 左手なら反転済み
            ym = -y if arm == "left" else y           # 右手として計算する y
            from upper_body import potato_table_edge
            zt = potato_table_edge.plane_z(tab, x, ym)
            prev = None
            for h in HS:
                xyz = [float(x), float(ym), float(zt + h)]
                best, ok_fixed = None, False
                for k, s in enumerate(fixed_seeds + ([prev] if prev is not None else [])):
                    with slide_sim.quiet():
                        q, pe, oe = pose_err(aa, robot, s, base0, xyz, rpy)
                    key = (pe > strict_pos or oe > strict_ori, pe + oe)
                    ok_fixed = ok_fixed or (k < len(fixed_seeds) and not key[0])
                    if best is None or key < best[0]:
                        best = (key, q, pe, oe)
                _, q, pe, oe = best
                ok = pe <= strict_pos and oe <= strict_ori
                prev = q if pe <= strict_pos and oe <= loose_ori else prev
                rows.append({"arm": arm, "raise_deg": raise_deg, "x": float(x), "y": float(y), "h": float(h),
                             "z": round(float(zt + h), 4), "pos_err_m": round(pe, 4), "ori_err_deg": round(float(np.degrees(oe)), 2),
                             "ok": int(ok), "ok_fixed_seed": int(ok_fixed), "ok_air": int(pe <= strict_pos and oe <= loose_ori)})
    return rows


def summarize(rows, key="ok"):
    """(x, y) ごとに：0.08 m（親指を当てる高さ）から上へ続けて届く一番上の高さ（届かなければ nan）"""
    grid = np.full((len(XS), len(YS)), np.nan)
    by = {}
    for r in rows:
        by.setdefault((r["x"], r["y"]), []).append(r)
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            top = np.nan
            for r in sorted(by[(float(x), float(y))], key=lambda r: r["h"]):
                if not r[key]:
                    break
                top = r["h"]
            grid[i, j] = top
    return grid


def draw(grid, title, path, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    fig, ax = plt.subplots(figsize=(9, 6.2))
    levels = list(HS) + [HS[-1] + 0.02]
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.05, 0.95, len(HS))))
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm([l - 0.01 for l in levels], cmap.N)
    m = np.ma.masked_invalid(grid)
    # 横軸 y（左が +y = ロボットの左）、縦軸 x（上が奥）：ロボットの後ろから見た向き
    ax.pcolormesh(YS, XS, m, cmap=cmap, norm=norm, shading="nearest")
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            v = grid[i, j]
            ax.text(y, x, "-" if np.isnan(v) else f"{v*100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="black" if (np.isnan(v) or v > 0.18) else "white")
    ax.invert_xaxis()
    far = table.get("far") or {}
    if "y_min" in far:
        yy = np.array([far["y_min"], far["y_max"]])
        ax.plot(yy, far["a"] + far["b"] * yy, "r-", lw=1.2, label="far edge (measured)")
        ax.plot([far["y_min"]] * 2, [table["near_x"], far["a"] + far["b"] * far["y_min"]], "r:", lw=1)
        ax.plot([far["y_max"]] * 2, [table["near_x"], far["a"] + far["b"] * far["y_max"]], "r:", lw=1)
    ax.axhline(table["near_x"], color="r", ls="--", lw=1.2, label="near edge (measured)")
    ax.set_xlabel("y [m]  (+ = robot's left)")
    ax.set_ylabel("x [m]  (forward)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower left", fontsize=7)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="highest reachable height above table [m]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    aa = slide_sim.load_arm_actions(None)
    _, _, table = slide_sim.bag_and_table(slide_sim.DEFAULT_RECORD)
    summary = {}
    for arm in ("right", "left"):
        for rd in (0.0, 10.0):
            rows = compute(aa, table, arm, rd)
            tag = f"{arm}_raise{int(rd)}"
            with open(os.path.join(OUT, f"reach_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            g, ga, gf = summarize(rows, "ok"), summarize(rows, "ok_air"), summarize(rows, "ok_fixed_seed")
            np.save(os.path.join(OUT, f"reach_{tag}.npy"), np.stack([g, ga, gf]))
            draw(gf, f"{arm} hand, raise_deg {rd:.0f}: same, but the IK started only from the G1's seeds "
                     f"(raised pose / shoulder open)\n'-' = not even 8 cm",os.path.join(OUT, f"reach_{tag}_g1seed.png"), table)
            draw(g, f"{arm} hand, raise_deg {rd:.0f}: highest height (cm above table, 30 = 30 or more) with the palm angle kept\n"
                    f"(pos<=1cm, angle<=1.1deg, from 8 cm up; '-' = not even 8 cm). table: G1 record 30 Oct 20:17, tilt 7.4 deg",
                 os.path.join(OUT, f"reach_{tag}.png"), table)
            summary[tag] = {"grid_cm": np.where(np.isnan(g), -1, np.round(g * 100)).astype(int).tolist(),
                            "g1seed_cm": np.where(np.isnan(gf), -1, np.round(gf * 100)).astype(int).tolist(),
                            "air_cm": np.where(np.isnan(ga), -1, np.round(ga * 100)).astype(int).tolist()}
            print(tag, "done", flush=True)
    json.dump({"xs": XS.tolist(), "ys": YS.tolist(), "hs": HS.tolist(), "maps": summary},
              open(os.path.join(OUT, "reach_maps.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
