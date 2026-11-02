"""「hover では手の向きを気にせず、下ろす途中で向きを合わせる」動き方を、シミュレーターの中だけで試す。

g1 の potato_slide_solve（arm_actions.py:2320-2407）の写し。違いは 2 つだけ：
  1. hover（と、そこまでの上げる動き）の手の向きを、袋に合わせたひねり（yaw）の 1 倍・半分・0 の順に試す
     （HOVER_YAW_FRACS）。1 倍で通れば g1 と同じ動き。
  2. ひねりが 1 倍でないときは、下ろす道を 2 つに分ける：
       hover → 合わせる点（下ろす点の ALIGN_DZ 上）：下りながら手の向きを最後の向きへ回す（ALIGN_PIECES 分割）
       合わせる点 → 下ろす点：今までどおり、最後の手の向きのまま、まっすぐ下ろす（_sl_solve_path）
ほかの関数（_sl_solve_pose、_sl_cross、_sl_solve_path など）は g1 の物をそのまま呼ぶ。
"""
import math

import numpy as np

HOVER_YAW_FRACS = (1.0, 0.5, 0.0)   # hover での手のひねり：袋に合わせたひねりの何倍か（順に試す）
ALIGN_DZ = 0.05                     # 手の向きを合わせ終える点：下ろす点のこれだけ上（m）
ALIGN_PIECES = 3                    # hover → 合わせる点を何分割して向きを回すか


def rpy_with_yaw(aa, plan, frac):
    """plan の手の向き（rpy）を、ひねりだけ frac 倍にした物（テーブルの傾き・raise_deg はそのまま）"""
    finger = math.radians(aa.POTATO_SL_FINGER_DEG)
    yaw = math.radians(plan["yaw_deg"]) * frac
    w = (math.cos(finger + yaw), math.sin(finger + yaw))
    r0, p0, y0 = aa.POTATO_SL_PALM_RPY
    level_m = aa._axis_rotation(np.array([w[1], -w[0], 0.0]), math.radians(plan["raise_deg"])) @ \
        aa._rpy_matrix(r0, p0, y0 + aa.POTATO_SL_YAW_SIGN * yaw)
    return [round(float(c), 4) for c in aa._matrix_rpy(aa.potato_slide_table_tilt(plan["table"]) @ level_m)]


def _slerp_rpy(aa, rpy_a, rpy_b, s):
    """2 つの手の向きの間を、回転として s（0〜1）だけ進めた向き"""
    ra, rb = aa._rpy_matrix(*rpy_a), aa._rpy_matrix(*rpy_b)
    r = ra.T @ rb
    ang = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if ang < 1e-9:
        return list(rpy_a)
    k = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(ang))
    return list(aa._matrix_rpy(ra @ aa._axis_rotation(k, ang * s)))


def solve_free(aa, robot, plan, fracs=HOVER_YAW_FRACS):
    """g1 の potato_slide_solve と同じ物を返す（+ check["hover_yaw_frac"]）。全部の候補で断られたら、
    最初の候補（frac 1 = g1 と同じ）の理由で RuntimeError"""
    seen, first = [], None
    for f in fracs:
        rpy_h = rpy_with_yaw(aa, plan, f) if f != 1.0 else plan["rpy"]
        if any(np.allclose(rpy_h, s, atol=1e-3) for s in seen):
            continue
        seen.append(rpy_h)
        try:
            return _solve(aa, robot, dict(plan, points=dict(plan["points"])), rpy_h, f)
        except RuntimeError as e:
            first = first or e
    raise first


def _solve(aa, robot, plan, rpy_h, frac):
    table = plan.get("table") or {}
    if not plan.get("table_plane_used"):
        raise RuntimeError("the table plane was not measured")
    near_x = table.get("near_x")
    if near_x is None:
        raise RuntimeError("the table's near edge was not measured")
    if plan["points"]["lower"][0] < near_x + aa.POTATO_SL_TABLE_MARGIN_M:
        raise RuntimeError(f"no table in front of the bag: the thumb would come down at x {plan['points']['lower'][0]:.3f}")
    ap = aa.arm_positions
    arm = plan.get("arm", "right")
    _, base0 = aa._sl_initial(robot, arm)
    a0 = ap.SpongeGrabbingPreparation(base0, dt_total=1.0, dt_action=0.85)
    a1 = ap.SpongeGrabbing_1(a0.target_pos, dt_total=1.0, dt_action=0.85)
    rs = ap.RightShoulderPitchIdx
    q_now = aa._sl_q_now(robot, arm)
    q_a1 = aa._sl_with_arm(q_now, a1.target_pos[rs:rs + 7])
    pts, rpy = plan["points"], plan["rpy"]
    px, py = pts["hover"][0], pts["hover"][1]
    hovers = [[px, py, round(plan["z_table_at_lower"] + h, 4)] for h in aa.POTATO_SL_HOVER_CANDIDATES]
    tried = []
    j_ab = aa._sl_abduct_joints(base0)
    q_ab, base_ab = aa._sl_with_arm(q_now, j_ab), aa._sl_action(base0, j_ab, 1.0).target_pos
    for i, side, hover in ((i, side, hover) for hover in hovers for i, side in enumerate(plan["side_candidates"])):
        try:
            q_r, j_r, c_r = aa._sl_solve_pose(robot, q_ab, base_ab, side, rpy_h, f"side {i + 1}",
                                              max_ori=aa.POTATO_SL_RAISE_MAX_ORI_RAD, alt_seeds=[(q_a1, a1.target_pos)])
            q_h, j_hs, c_h, cross = aa._sl_cross(robot, q_r, aa._sl_action(base_ab, j_r, 1.0).target_pos,
                                                 side, hover, rpy_h, table, f"side {i + 1}->hover z {hover[2]:.3f}",
                                                 alt_seeds=[(q_a1, a1.target_pos)])
        except RuntimeError as e:
            tried.append(str(e)); continue
        clear = {"now->open": aa._sl_clearance(robot, q_now, q_ab, table),
                 "open->side": aa._sl_clearance(robot, q_ab, q_r, table), "side->hover": cross["clearance_m"]}
        low = [k for k, v in clear.items() if v is not None and v < aa.POTATO_SL_CLEAR_M]
        if low:
            tried.append(f"side {i + 1}: the hand comes too near the table ({low})"); continue
        c_r.update(candidate=i + 1, hover_above_table_m=round(hover[2] - plan["z_table_at_lower"], 3))
        pts["hover"] = hover
        break
    else:
        raise RuntimeError(f"no side point works: {'; '.join(tried) or 'no candidates'}")
    base = base0
    for j in [j_ab, j_r] + j_hs:
        base = aa._sl_action(base, j, 1.0).target_pos
    j_turn, c_turn = [], None
    q_from, from_xyz = q_h, pts["hover"]
    if frac != 1.0:
        # 下りながら手の向きを最後の向きへ回す（合わせる点まで）
        align = [pts["lower"][0], pts["lower"][1], round(pts["lower"][2] + ALIGN_DZ, 4)]
        errs = []
        for k in range(1, ALIGN_PIECES + 1):
            s = k / ALIGN_PIECES
            xyz = [from_xyz[c] + (align[c] - from_xyz[c]) * s for c in range(3)]
            q_from, joints, err = aa._sl_solve_pose(robot, q_from, base, xyz, _slerp_rpy(aa, rpy_h, rpy, s),
                                                    f"turn {k}/{ALIGN_PIECES}")
            j_turn.append(joints); errs.append(err)
            base = aa._sl_action(base, joints, 1.0).target_pos
        c_turn = {"pieces": ALIGN_PIECES, "poses": errs, "align_point": align}
        from_xyz = align
    q_l, j_l, c_l = aa._sl_solve_path(robot, q_from, base, from_xyz, pts["lower"], rpy, "lower")
    base = aa._sl_action(base, j_l[-1], 1.0).target_pos
    q_s, j_s, c_s = aa._sl_solve_path(robot, q_l, base, pts["lower"], pts["slide"], rpy, "slide")
    base = aa._sl_action(base, j_s[-1], 1.0).target_pos
    q_up, j_up, c_up = aa._sl_solve_pose(robot, q_s, base, pts["lift"], rpy, "lift")
    return {"arm": arm, "pre_route": "side",
            "joints": {"raise": [j_ab, j_r], "hover": j_hs, "lower": j_turn + j_l, "slide": j_s, "lift": [j_up]},
            "check": {"raise": c_r, "hover": c_h, "raise_clearance_m": clear, "turn": c_turn, "hover_yaw_frac": frac,
                      "lower": c_l, "slide": c_s, "lift": c_up}}
