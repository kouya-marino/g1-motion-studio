"""G1 の slide 把持の計算（potato_slide_plan / potato_slide_solve / potato_slide_rest_solve）を PC で回す。

ロボットは動かさない。upper_body/arm_actions.py をそのまま読み込み、robot だけ偽物にする：
  robot.low_state.motor_state[i].q   関節角度（既定は休みの姿勢 IdlePosition）
  robot.model_kinematics             g1_kin.NumpyKinematics（pinocchio の代わり）
  robot.get_initial_action()         休みの姿勢

使い方（リポジトリの一番上のフォルダで）：
  python .local-docs/sim/slide_sim.py                       # 成功した回（20:17）の袋とテーブルで計算
  python .local-docs/sim/slide_sim.py --record <記録.json>  # G1 の把持の記録の袋とテーブルで計算
  python .local-docs/sim/slide_sim.py --commit 51a1f84 ...  # その commit の arm_actions.py で計算
"""
import argparse
import contextlib
import importlib.util
import inspect
import io
import json
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
# humanoid-g1 のチェックアウト（G1 の upper_body のコードをそのまま読む）。G1SIM_HUMANOID_REPO で指定。
# 無ければ、このリポジトリ（MotionStudio-G1）と同じ階層の humanoid-g1（studio/slide_grasp/sim から 4 つ上）
REPO = os.path.abspath(os.environ.get("G1SIM_HUMANOID_REPO")
                       or os.path.join(HERE, "..", "..", "..", "..", "humanoid-g1"))
if not os.path.isdir(os.path.join(REPO, "upper_body")):
    raise SystemExit(f"humanoid-g1 not found at {REPO}: set G1SIM_HUMANOID_REPO to its checkout")
sys.path[:0] = [os.path.join(HERE, "stubs"), HERE, REPO, os.path.join(REPO, "upper_body")]
os.chdir(REPO)

import numpy as np            # noqa: E402
import g1_kin                 # noqa: E402

DEFAULT_RECORD = os.path.join(REPO, ".local-docs", "g1_records", "pg_20261030_201759_274.json")


def load_arm_actions(commit=None):
    """upper_body/arm_actions.py（commit を指定すると、その commit の中身）を読み込む。"""
    if commit is None:
        from upper_body import arm_actions
        return arm_actions
    src = subprocess.run(["git", "show", f"{commit}:upper_body/arm_actions.py"], cwd=REPO,
                         capture_output=True, check=True).stdout
    os.makedirs(os.path.join(HERE, "_cache"), exist_ok=True)
    path = os.path.join(HERE, "_cache", f"arm_actions_{commit}.py")
    with open(path, "wb") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"arm_actions_{commit}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeRobot:
    def __init__(self, q29=None, kin=None):
        from upper_body import arm_positions
        self._ap = arm_positions
        if q29 is None:
            q29 = idle_q29()
        self.low_state = types.SimpleNamespace(
            motor_state=[types.SimpleNamespace(q=float(v)) for v in q29],
            imu_state=types.SimpleNamespace(rpy=[0.0, 0.0, 0.0]))
        self.model_kinematics = kin or g1_kin.NumpyKinematics()

    def set_q(self, q29):
        for m, v in zip(self.low_state.motor_state, q29):
            m.q = float(v)

    def q(self):
        return np.array([m.q for m in self.low_state.motor_state])

    def get_initial_action(self):
        return self._ap.IdlePosition()


def idle_q29():
    """休みの姿勢（arm_positions.IdlePosition）をモーター順 29 個に並べる。脚は 0。"""
    from upper_body import arm_positions as ap
    t = ap.IdlePosition().target_pos
    q = np.zeros(29)
    q[15:22] = t[0:7]
    q[22:29] = t[7:14]
    q[12:15] = t[14:17]
    return q


def bag_and_table(record_path):
    d = json.load(open(record_path, encoding="utf-8"))
    det = d["plan"]["det"]
    table = (d.get("slide") or {}).get("plan", {}).get("table") or d["plan"].get("table")
    return d, det, table


@contextlib.contextmanager
def quiet(on=True):
    if not on:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def run(aa, det, table, raise_deg=None, touch_dz=None, arm="right", robot=None, verbose=True):
    robot = robot or FakeRobot()
    kw = {"arm": arm} if "arm" in inspect.signature(aa.potato_slide_plan).parameters else {}
    plan = aa.potato_slide_plan(det, table=table, touch_dz=touch_dz, raise_deg=raise_deg, **kw)
    out = {"plan": plan}
    try:
        with quiet(not verbose):
            out["solved"] = aa.potato_slide_solve(robot, plan)
    except RuntimeError as e:
        out["error"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=DEFAULT_RECORD)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--raise-deg", type=float, default=None)
    ap.add_argument("--touch-dz", type=float, default=None)
    ap.add_argument("--arm", default="right")
    ap.add_argument("--x", type=float, default=None, help="袋の中心 x を置き換える")
    ap.add_argument("--y", type=float, default=None, help="袋の中心 y を置き換える")
    a = ap.parse_args()
    aa = load_arm_actions(a.commit)
    rec, det, table = bag_and_table(a.record)
    det = dict(det)
    if a.x is not None:
        det["x"] = a.x
    if a.y is not None:
        det["y"] = a.y
    rd = a.raise_deg if a.raise_deg is not None else (rec.get("query") or {}).get("raise_deg")
    rd = None if rd is None else float(rd)
    robot = FakeRobot()
    pos, rpy = robot.model_kinematics.tip_pose_rpy(robot.q())
    print(f"at_start (休みの姿勢) tip_xyz {np.round(pos, 4).tolist()} tip_rpy {np.round(rpy, 4).tolist()}")
    out = run(aa, det, table, raise_deg=rd, touch_dz=a.touch_dz, arm=a.arm, robot=robot)
    p = out["plan"]
    print("plan points", json.dumps(p["points"]), "rpy", p["rpy"])
    if "error" in out:
        print("断られる：", out["error"])
    else:
        print("check", json.dumps(out["solved"]["check"], ensure_ascii=False))


if __name__ == "__main__":
    main()
