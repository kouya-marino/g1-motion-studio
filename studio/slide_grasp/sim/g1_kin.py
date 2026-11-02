"""numpy だけで動く G1 の右腕の計算（pinocchio の代わり）。

upper_body/arm_ik_util.py の ModelKinematics と同じ名前・同じ中身の計算をする：
  tip_pose_rpy(q29)            関節角度（モーター順 29 個）→ 手の基準点 right_hand_tip の (xyz, rpy)
  solve_right_arm_ik(q29, xyz, rpy)  DLS IK（右腕 7 関節だけ、位置と向き）
g1 と同じ前提：骨盤は (0, 0, 0.8)、傾きなし。腰の 3 関節はモーターの値を使う。
right_hand_tip は wrist_yaw 関節から +x 0.15 m（pinocchio の Frame の placement は親の関節から測る）。
"""
import os
import xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "g1_29dof.urdf")
TIP_OFFSET = np.array([0.15, 0.0, 0.0])
BASE_POS = np.array([0.0, 0.0, 0.8])

# 骨盤 -> 右手首の関節（モーター番号）
CHAIN = [("waist_yaw_joint", 12), ("waist_roll_joint", 13), ("waist_pitch_joint", 14),
         ("right_shoulder_pitch_joint", 22), ("right_shoulder_roll_joint", 23), ("right_shoulder_yaw_joint", 24),
         ("right_elbow_joint", 25), ("right_wrist_roll_joint", 26), ("right_wrist_pitch_joint", 27),
         ("right_wrist_yaw_joint", 28)]


def rpy_to_matrix(r, p, y):
    """pinocchio と同じ：R = Rz(y) Ry(p) Rx(r)"""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(R):
    m = np.hypot(R[2, 1], R[2, 2])
    p = np.arctan2(-R[2, 0], m)
    if abs(abs(p) - np.pi / 2) < 1e-6:     # pinocchio と同じ、真上・真下を向いたとき
        return np.array([0.0, p, np.arctan2(-R[0, 1], R[1, 1])])
    return np.array([np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])])


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def axis_rot(axis, a):
    K = _skew(axis)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def log3(R):
    """回転行列 -> 回転ベクトル（pinocchio.log3 と同じ）"""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if np.pi - th < 1e-4:   # 180 度近く
        B = (R + np.eye(3)) / 2
        k = int(np.argmax(np.diag(B)))
        ax = B[:, k] / np.sqrt(max(B[k, k], 1e-12))
        ax = ax * (1 if ax @ v >= 0 else -1)
        return th * ax / np.linalg.norm(ax)
    return th / (2 * np.sin(th)) * v


def log6(R, p):
    """SE3 -> 6 次元 [v, w]（pinocchio.log6 と同じ）"""
    w = log3(R)
    th = np.linalg.norm(w)
    W = _skew(w)
    if th < 1e-6:
        Vinv = np.eye(3) - 0.5 * W + W @ W / 12.0
    else:
        Vinv = np.eye(3) - 0.5 * W + (1 / th ** 2) * (1 - th * np.sin(th) / (2 * (1 - np.cos(th)))) * (W @ W)
    return np.concatenate([Vinv @ p, w])


def _load_chain(path):
    joints = {j.get("name"): j for j in ET.parse(path).getroot().findall("joint")}
    out = []
    for name, motor in CHAIN:
        j = joints[name]
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        out.append((name, motor, rpy_to_matrix(*rpy), xyz, axis / np.linalg.norm(axis)))
    return out


class NumpyKinematics:
    """robot.model_kinematics の代わり（tip_pose_rpy と solve_right_arm_ik だけ）"""

    def __init__(self, urdf=URDF, verbose=False):
        self.chain = _load_chain(urdf)
        self.verbose = verbose

    def _fk(self, q):
        """各関節の (位置, 軸の向き) と手の基準点の (R, p)、ワールド座標"""
        R, p = np.eye(3), BASE_POS.copy()
        axes = []
        for _, motor, Ro, xyz, axis in self.chain:
            p = p + R @ xyz
            R = R @ Ro
            axes.append((p.copy(), R @ axis))
            R = R @ axis_rot(axis, q[motor])
        return axes, R, p + R @ TIP_OFFSET

    def tip_pose_rpy(self, q):
        _, R, p = self._fk(np.asarray(q, dtype=float))
        return p, matrix_to_rpy(R)

    def tip_pose(self, q):
        _, R, p = self._fk(np.asarray(q, dtype=float))
        return R, p

    def solve_right_arm_ik(self, q_dofs_from_motor, target_xyz, target_rpy, iters=150, damping=1e-2, step=0.5):
        """arm_ik_util.solve_right_arm_ik と同じ手順（LOCAL のヤコビアン、log6 の誤差、DLS）"""
        q = np.array(q_dofs_from_motor, dtype=float)
        Rt = rpy_to_matrix(*[float(r) for r in target_rpy])
        pt = np.asarray(target_xyz, dtype=float)
        err = np.ones(6)
        for _ in range(iters):
            axes, R, p = self._fk(q)
            # oMf.actInv(target) = oMf^-1 * target
            err = log6(R.T @ Rt, R.T @ (pt - p))
            if np.linalg.norm(err) < 1e-3:
                break
            Ja = np.zeros((6, 7))
            for k, (o, a) in enumerate(axes[3:]):       # 右腕 7 関節（モーター 22..28）
                Ja[:3, k] = R.T @ np.cross(a, p - o)
                Ja[3:, k] = R.T @ a
            dq = Ja.T @ np.linalg.solve(Ja @ Ja.T + damping * np.eye(6), err)
            q[22:29] += step * dq
        if self.verbose:
            print(f"[ik] pos_err {np.linalg.norm(err[:3]):.4f} m  ori_err {np.linalg.norm(err[3:]):.4f} rad")
        return q[22:29].copy(), float(np.linalg.norm(err))
