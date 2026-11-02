"""The Inspire DFQ hand model (fingers.py, config.HANDS_MODEL): extra joints, unchanged arm IK, the finger
mapping with its mimic followers, the hand mass in the CoM, the hand's own collision shape, old sequences,
and the switch back to the hand-less model. No robot needed."""
import glob
import os
import subprocess
import sys

import numpy as np
import pinocchio as pin
import pytest

from studio import balance
from core import collision
from core import config
from studio import editor
from core import fingers
from core import g1_core as gc
from core import scene as scn
from core import sequence as sq

pytestmark = pytest.mark.skipif(not config.HANDS_MODEL, reason="runs with the hand model (MOTION_STUDIO_HANDS=1)")

HOME = {s: np.array(config.HOME[s]) for s in config.SIDES}
URDF_HAND_KG = 0.1918          # the URDF's links of one hand (base 0.1414 + fingers 0.0504)


@pytest.fixture(scope="module")
def cc():
    return collision.CollisionChecker()


@pytest.fixture(scope="module")
def fm():
    return fingers.Fingers()


@pytest.fixture(scope="module")
def models():
    """Full models: hand-less and with hands (hands at config.HAND_MASS_KG)."""
    return gc.load_full_model(config.URDF_NO_HANDS), gc.load_full_model(config.URDF_HANDS)


# ── model ──

def test_model_has_the_24_finger_joints(models, fm):
    old, new = models
    assert old.nq == 29 and new.nq == 29 + 24
    fingers_in_model = [n for n in new.names[1:] if n[:2] in ("L_", "R_")]
    assert sorted(fingers_in_model) == sorted(fm.names) and len(fm.names) == 24
    assert len(fm.limits) == 12 and len(fm.mimic) == 12
    assert not fingers.Fingers(config.URDF_NO_HANDS).present
    assert config.URDF_PATH == config.URDF_HANDS


@pytest.mark.parametrize("side", config.SIDES)
def test_arm_ik_unchanged(models, side):
    """Same arm chain and TCP: FK and IK (fixed targets, fixed starts) give the same numbers."""
    old, new = (gc.ArmKinematics(side, m) for m in models)
    assert list(old.model.names) == list(new.model.names)
    assert np.allclose(old.lower, new.lower) and np.allclose(old.upper, new.upper)
    rng = np.random.default_rng(7)
    for _ in range(20):
        q_true = rng.uniform(old.lower, old.upper)
        target = old.fk(q_true)
        assert np.allclose(target.homogeneous, new.fk(q_true).homogeneous, atol=1e-12)
        start = q_true + rng.uniform(-0.3, 0.3, 7)
        q_old, ok_old = old.solve(target, start)
        q_new, ok_new = new.solve(target, start)
        assert ok_old == ok_new and np.allclose(q_old, q_new, atol=1e-9)


# ── fingers ──

def test_finger_mapping_open_closed_half(fm):
    lo_hi = fm.limits
    for side in config.SIDES:
        p = fingers.PREFIX[side]
        open_, closed, half = fm.angles(side, 1.0), fm.angles(side, 0.0), fm.angles(side, 0.5)
        for f in ("pinky", "ring", "middle", "index"):
            n = f"{p}{f}_proximal_joint"
            assert open_[n] == pytest.approx(lo_hi[n][0]) and closed[n] == pytest.approx(lo_hi[n][1])
            assert half[n] == pytest.approx(sum(lo_hi[n]) / 2)
            # mimic follower (multiplier 1)
            assert open_[f"{p}{f}_intermediate_joint"] == pytest.approx(open_[n])
            assert closed[f"{p}{f}_intermediate_joint"] == pytest.approx(closed[n])
        bend, rot = f"{p}thumb_proximal_pitch_joint", f"{p}thumb_proximal_yaw_joint"
        assert open_[bend] == pytest.approx(-0.1) and closed[bend] == pytest.approx(0.6)
        assert half[bend] == pytest.approx(0.25)
        # rotation register 1000 open, INSPIRE_THUMB_ROTATE_CLOSED (150) closed: across the palm, not fully
        assert open_[rot] == pytest.approx(-0.1)
        assert closed[rot] == pytest.approx(-0.1 + (1 - 150 / 1000) * 1.4)
        assert half[rot] == pytest.approx(-0.1 + (1 - 575 / 1000) * 1.4)
        # thumb mimic followers: intermediate 1.6x, distal 2.4x the bend (URDF <mimic>, not clipped)
        for v, a in ((1.0, open_), (0.0, closed), (0.5, half)):
            assert a[f"{p}thumb_intermediate_joint"] == pytest.approx(1.6 * a[bend])
            assert a[f"{p}thumb_distal_joint"] == pytest.approx(2.4 * a[bend])
        assert len(open_) == 12
    assert fm.angles("right", 2.0) == fm.angles("right", 1.0)      # clipped like the driver


def test_closed_fingers_curl_toward_the_palm(models, fm):
    """Closing moves the index fingertip back toward the wrist and the thumb tip toward the palm's middle."""
    _, m = models
    d = m.createData()
    tips = {}
    for v in (1.0, 0.0):
        q = fm.fill(m, pin.neutral(m), {"right": v})
        pin.framesForwardKinematics(m, d, q)
        wrist = d.oMf[m.getFrameId("right_wrist_yaw_link")]
        tips[v] = {n: wrist.actInv(d.oMf[m.getFrameId(n)]).translation
                   for n in ("R_index_intermediate", "R_thumb_distal", "R_middle_proximal")}
    assert tips[0.0]["R_index_intermediate"][0] < tips[1.0]["R_index_intermediate"][0] - 0.02
    mid = tips[1.0]["R_middle_proximal"]
    assert (np.linalg.norm(tips[0.0]["R_thumb_distal"][1:] - mid[1:])
            < np.linalg.norm(tips[1.0]["R_thumb_distal"][1:] - mid[1:]))


# ── centre of mass ──

def test_hand_mass_scaled_to_the_setting(models):
    old, new = models
    assert config.HAND_MASS_KG == pytest.approx(0.54)
    unscaled = pin.buildModelFromUrdf(config.URDF_HANDS)
    added = pin.computeTotalMass(new) - pin.computeTotalMass(unscaled)
    assert added == pytest.approx(2 * (config.HAND_MASS_KG - URDF_HAND_KG), abs=1e-3)
    # vs the hand-less model: its 0.17 kg rubber-hand stubs are replaced by the hands
    assert pin.computeTotalMass(new) - pin.computeTotalMass(old) == pytest.approx(2 * (0.54 - 0.17), abs=1e-3)
    heavy = fingers.load_model(config.URDF_HANDS, mass=1.0)
    assert pin.computeTotalMass(heavy) - pin.computeTotalMass(new) == pytest.approx(2 * (1.0 - 0.54), abs=1e-9)


def test_com_moves_by_the_hand_mass(cc, fm):
    """Arms reaching forward: the CoM moves by exactly the extra hand mass at the hands' own centre of mass."""
    reach = {"left": np.array([-1.2, 0.2, 0, 0.2, 0, 0, 0]), "right": np.array([-1.2, -0.2, 0, 0.2, 0, 0, 0])}
    light = fingers.load_model(config.URDF_HANDS, mass=URDF_HAND_KG)
    b_heavy = balance.Balance(cc.model, cc.geom, fm)
    b_light = balance.Balance(light, cc.geom, fm)
    c_h, c_l = b_heavy.evaluate(reach)[0], b_light.evaluate(reach)[0]
    m_h, m_l = b_heavy.mass, b_light.mass
    assert c_h[0] > c_l[0] + 0.005                      # heavier hands in front pull the CoM forward
    # m_h c_h - m_l c_l = (extra mass) x (the hands' CoM), which lies at the hands (x > 0.3 m)
    hands_com = (m_h * c_h - m_l * c_l) / (m_h - m_l)
    q = b_heavy.q_full(reach)
    d = cc.model.createData()
    pin.framesForwardKinematics(cc.model, d, q)
    for s in config.SIDES:
        assert d.oMf[cc.model.getFrameId(f"{fingers.PREFIX[s]}hand_base_link")].translation[0] > 0.3
    assert hands_com[0] > 0.3 and abs(hands_com[1]) < 0.02          # both hands, mirrored
    # closing the hands moves the fingers' mass: the CoM changes a little
    assert not np.allclose(b_heavy.evaluate(reach, hands={"left": 0.0, "right": 0.0})[0], c_h)


# ── collision ──

def _hand_down(arms, table, dz, y=-0.20, x=0.35):
    """Right palm centre dz above the table top, hand pointing down (as Plan pick's "above" approach)."""
    a = arms["right"]
    R = pin.utils.rotate("y", np.pi / 2) @ pin.utils.rotate("x", -np.pi / 2)   # wrist +x (the hand) down
    rng = np.random.default_rng(0)
    for start in [a.q_rest] + [rng.uniform(a.lower, a.upper) for _ in range(8)]:
        q, ok = a.solve(pin.SE3(R, np.array([x, y, table.top_z + dz])), start)
        if ok:
            return {"left": HOME["left"], "right": q}
    raise AssertionError("hand-down pose not reachable")


def test_hand_vs_table_uses_the_hand_shape(cc):
    """Hand pointing down 12 cm above the top: the old capsule (2 cm past the palm centre) is clear, the
    open fingers (13 cm past it) touch the table; closed, the fingers curl up and the hand is clear."""
    arms = gc.G1Arms()
    t = scn.Table()
    q = _hand_down(arms, t, 0.12)
    with cc.using_scene(scn.Scene({"table": t})):
        hit_open = cc.check(q, hands={"right": 1.0})
        hit_closed = cc.check(q, hands={"right": 0.0})
    assert hit_open is not None and hit_open.startswith("right hand (") and "the table top" in hit_open
    assert "finger" in hit_open or "thumb" in hit_open
    assert hit_closed is None
    # the capsule (hand-less model) sees nothing at this height
    caps = collision.CollisionChecker(urdf=config.URDF_NO_HANDS)
    with caps.using_scene(scn.Scene({"table": t})):
        assert caps.check(q) is None


def test_hand_mesh_for_the_overlay(cc):
    cc.check(HOME, hands={"right": 0.0})
    v, f = cc.hand_mesh("right")
    assert v.shape[1] == 3 and f.shape[1] == 3 and f.max() < len(v) and len(f) > 100
    d = cc.model.createData()
    pin.framesForwardKinematics(cc.model, d, collision._q_full(cc.model, HOME, cc.fingers, {"right": 0.0}))
    wrist = d.oMf[cc.model.getFrameId("right_wrist_yaw_link")].translation
    assert np.linalg.norm(v - wrist, axis=1).max() < 0.30       # all of it at the hand


def test_inside_one_hand_and_forearm_not_checked(cc):
    for cp in cc.geom.collisionPairs:
        sa, sb = cc._hand_side.get(cp.first), cc._hand_side.get(cp.second)
        assert not (sa is not None and sa == sb)
        for s, other in ((sa, cp.second), (sb, cp.first)):
            if s is not None:
                assert cc._name(other) not in {f"{s}_{x}_link" for x in collision.FOREARM}


def test_sphere_prefilter_gives_the_same_answer(cc):
    """The bounding-sphere pre-filter on hand pairs never changes the answer: compare with every pair
    handed to coal (random arm poses and hand values, plus poses near the body)."""
    arms = gc.G1Arms()
    rng = np.random.default_rng(3)
    poses = [{s: rng.uniform(arms[s].lower, arms[s].upper) for s in config.SIDES} for _ in range(150)]
    poses += [{s: HOME[s] + rng.uniform(-0.6, 0.6, 7) for s in config.SIDES} for _ in range(150)]
    full = pin.GeometryData(cc.geom)
    for req in full.collisionRequests:
        req.security_margin = cc.margin
    n_hit = 0
    for p in poses:
        hands = {s: float(rng.uniform()) for s in config.SIDES}
        got = cc.check(p, hands=hands) is not None
        q = collision._q_full(cc.model, p, cc.fingers, hands)
        pin.updateGeometryPlacements(cc.model, cc.data, cc.geom, full, q)
        want = pin.computeCollisions(cc.geom, full, False)
        assert got == want
        n_hit += want
    assert 0 < n_hit < len(poses)


def test_check_traj_follows_the_hand_values(cc):
    arms = gc.G1Arms()
    t = scn.Table()
    q = _hand_down(arms, t, 0.12)
    tr = {s: np.tile(q[s], (5, 1)) for s in config.SIDES}
    with cc.using_scene(scn.Scene({"table": t})):
        assert cc.check_traj(tr, hands={"right": np.zeros(5)}) == (None, 1.0)      # closed all along
        hit, frac = cc.check_traj(tr, hands={"right": np.array([0, 0, 0, 1.0, 1.0])})
        assert hit is not None and frac == pytest.approx(0.75)                     # opens at sample 3
        assert cc.check_traj(tr)[0] is not None                                      # default: open


# ── old sequences ──

def test_saved_sequences_still_load_and_validate(cc, capsys):
    """Every file in sequences/ validates; its collisions with the hand model are reported, never changed."""
    report = []
    for path in sorted(glob.glob(os.path.join(config.ROOT, "sequences", "*.json"))):
        before = open(path, "rb").read()
        seq = sq.validate_sequence(path)
        problems = sq.safety_problems(seq, cc)
        report.append(f"{os.path.basename(path)}: {'clear' if not problems else '; '.join(problems)}")
        assert open(path, "rb").read() == before
    with capsys.disabled():
        print("\nsaved sequences with the hand model:\n  " + "\n  ".join(report))
    assert report


def test_studio_loads_saved_sequences(cc, tmp_path, monkeypatch):
    """The editor opens every saved sequence that is clear with the hand model (re-checked with the fingers
    at their hand values); one that now collides is refused with that collision, never changed.
    Known (2026-10-28): test_both_arm ends with the left thumb 3 cm inside the right palm (hands stacked
    11 cm apart; the old capsules passed with 2 cm)."""
    import shutil
    for path in glob.glob(os.path.join(config.ROOT, "sequences", "*.json")):
        shutil.copy(path, tmp_path)
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    st = editor.Studio(gc.G1Arms(), cc)
    try:
        refused = {}
        for name in st.saved_names():
            path = os.path.join(str(tmp_path), name + ".json")
            clear = not sq.safety_problems(sq.validate_sequence(path), cc)
            try:
                st.load(name)
                assert clear, f"{name} loaded but its steps collide"
            except editor.StepError as e:
                assert not clear and "collision" in str(e), (name, str(e))
                refused[name] = str(e)
        assert set(refused) <= {"test_both_arm"}, refused
    finally:
        cc.set_scene(scn.Scene())


# ── switch back ──

def test_env_switch_restores_the_handless_model():
    code = ("import warnings; warnings.filterwarnings('ignore');"
            "from core import config, collision, g1_core as gc; from studio import balance;"
            "cc = collision.CollisionChecker();"
            "print(config.HANDS_MODEL, config.URDF_PATH.endswith('g1_29dof_rev_1_0.urdf'), cc.model.nq,"
            " sorted(cc._name(g) for s in config.SIDES for g in cc.hand_parts[s]), cc.fingers.present,"
            " round(balance.Balance(cc.model, cc.geom).mass, 3))")
    env = dict(os.environ, MOTION_STUDIO_HANDS="0")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False True 29 ['left_inspire_hand', 'right_inspire_hand'] False 29.527"
