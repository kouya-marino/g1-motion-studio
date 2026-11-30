"""side と hover を固定の関節角度にする案（relax L）を、PC で探して比べる。G1 のコードは作業フォルダ
（..\\humanoid-g1-slide-relax）の arm_actions をそのまま読む。ロボットは動かさない。

  python .local-docs/g1sim/fixed_raise.py --cand base      # 今の設定（固定しない）
  python .local-docs/g1sim/fixed_raise.py --cand 0         # 固定の候補 0 番
  python .local-docs/g1sim/fixed_raise.py --summary
結果：out/fixed_<候補>.json（右手。左手は左右対称なので同じ）
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simcore                # noqa: E402
import numpy as np            # noqa: E402

WT = os.path.join(os.path.dirname(simcore.REPO), "humanoid-g1-slide-relax", "upper_body", "arm_actions.py")
RECORD = "pg_20261102_120145_176"     # 今日のテーブル（左手でつかめた回）
RELAX = "A,B,C,D,E,F,J,K"
KW = dict(POTATO_SL_AXIS_MIN_RATIO=1.05, POTATO_SL_OUTWARD_M=0.04)
TOUCH_DZ = 0.07
ANGLES = [0, 45, 90, 135]
XS = [0.31, 0.35, 0.39, 0.43]
YS = [-0.25, -0.18, -0.11, -0.04]          # 右手の側（左手は y の符号を変えた同じ形）
HOVERS = [(x, y, h) for x in (0.26,) for y in (-0.10, -0.16, -0.22) for h in (0.18, 0.22)]   # 手の基準点、テーブルから h


def load():
    spec = importlib.util.spec_from_file_location("aa_wt", WT)
    aa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aa)
    rec = simcore.load_record([p for p in simcore.list_records() if RECORD in p][0])
    return aa, rec


def det_at(rec, ang, x, y):
    return dict(rec["det"], x=x, y=y, angle_deg=float(ang), long_m=0.20, short_m=0.15,
                axis=[math.cos(math.radians(ang)), math.sin(math.radians(ang))], axis_confident=True)


def fixed_pose(aa, rec, hover):
    """固定の side（今の計算で選ばれる side の姿勢）と、hover（その点に手のひらを水平・ひねり 0 で置く姿勢）"""
    with aa.potato_slide_relaxed(RELAX, **KW):
        plan = aa.potato_slide_plan(det_at(rec, 90, 0.37, -0.15), table=rec["table"], raise_deg=10.0, arm="right",
                                    touch_dz=TOUCH_DZ)
        robot = simcore.CaptureRobot()
        with simcore.slide_sim.quiet():
            s = aa.potato_slide_solve(robot, plan)
    j_side = s["joints"]["raise"][1]
    z = plan["z_table_at_lower"] + hover[2]
    rpy0 = aa._matrix_rpy(aa.potato_slide_table_tilt(plan["table"]) @ aa._rpy_matrix(*aa.POTATO_SL_PALM_RPY))
    rs = aa.arm_positions.RightShoulderPitchIdx
    q_side = aa._sl_with_arm(aa._sl_q_now(robot, "right"), j_side)
    sol, _ = robot.model_kinematics.solve_right_arm_ik(q_side, [hover[0], hover[1], z], list(rpy0))
    j_h = [float(v) for v in sol[:7]] if len(sol) == 7 else [float(v) for v in sol[rs:rs + 7]]
    _, _, pe, oe = aa.potato_slide_pose_error(robot, aa._sl_with_arm(q_side, j_h), [hover[0], hover[1], z], rpy0)
    return {"side": j_side, "hover": j_h, "hover_err_cm": round(pe * 100, 2), "hover_ori_err_deg": round(math.degrees(oe), 2)}


def try_case(aa, rec, det, fixed):
    err = None
    for rd in (10.0, 0.0, 20.0):
        extra = dict(KW, POTATO_SL_FIXED_RAISE=fixed) if fixed else KW
        with aa.potato_slide_relaxed(RELAX, **extra):
            plan = aa.potato_slide_plan(det, table=rec["table"], raise_deg=rd, arm="right", touch_dz=TOUCH_DZ)
            try:
                with simcore.slide_sim.quiet():
                    aa.potato_slide_solve(simcore.CaptureRobot(), plan)
                return True, None
            except RuntimeError as e:
                err = err or str(e)
    return False, err[:160]


def run(cand):
    aa, rec = load()
    fixed = None if cand == "base" else fixed_pose(aa, rec, HOVERS[int(cand)])
    rows, t0 = [], time.time()
    for ang in ANGLES:
        for x in XS:
            for y in YS:
                ok, err = try_case(aa, rec, det_at(rec, ang, x, y), fixed)
                rows.append({"angle": ang, "x": x, "y": y, "ok": ok, "err": err})
    out = {"cand": cand, "hover": None if cand == "base" else HOVERS[int(cand)], "fixed": fixed, "rows": rows,
           "ok": sum(r["ok"] for r in rows), "n": len(rows), "s": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, "out", f"fixed_{cand}.json"), "w", encoding="utf-8"))
    print(f"{cand}: {out['ok']}/{out['n']}  hover {out['hover']}  ({out['s']} s)", flush=True)


def summary():
    for f in sorted(glob.glob(os.path.join(HERE, "out", "fixed_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        by = {a: sum(r["ok"] for r in d["rows"] if r["angle"] == a) for a in ANGLES}
        fx = d.get("fixed") or {}
        print(f"{d['cand']:>4}: {d['ok']:3d}/{d['n']}  向き別 {by}  hover {d['hover']}  "
              f"hover の IK のずれ {fx.get('hover_err_cm')} cm / {fx.get('hover_ori_err_deg')}°")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a.cand)
