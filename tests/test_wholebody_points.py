"""Whole body tab, hand points: add / rename / delete / order, go to point, points -> keyframes, saved and
loaded with the file (older files without points still load), and the panel's Points handlers. No robot."""
import json
import os

import numpy as np
import pytest

from core import config
from studio import wholebody as wb
from test_wholebody_arms import ARMS, Ctl, bare_panel, squat


@pytest.fixture(scope="module")
def checker():
    return wb.Checker()


@pytest.fixture
def studio(checker, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WHOLEBODY_DIR", str(tmp_path / "wholebody"))
    return wb.WholeBodyStudio(checker)


def near(studio, pose, side, d):
    """A floor-frame point d (m) from the hand of `side` in `pose`."""
    return studio.hand_ik.hand(pose, side).translation + np.asarray(d, dtype=float)


def test_points_add_rename_delete_order(studio):
    a = studio.add_point((0.3, -0.2, 0.6))
    b = studio.add_point([0.3, -0.1, 0.6])
    c = studio.add_point((0.3, 0.0, 0.6), name="cup")
    assert [p.name for p in studio.points] == ["point1", "point2", "cup"] and a.name == "point1"
    studio.delete_point("point1")
    assert studio.add_point((0.2, 0.0, 0.5)).name == "point1"            # the free name again
    studio.rename_point("point2", "over_table")
    with pytest.raises(wb.WholeBodyError, match="already"):
        studio.rename_point("cup", "over_table")
    with pytest.raises(wb.WholeBodyError, match="letters"):
        studio.rename_point("cup", "bad name!")
    studio.rename_point("cup", "cup")                                    # its own name: fine
    studio.move_point("point1", -1)
    assert [p.name for p in studio.points] == ["over_table", "point1", "cup"]
    with pytest.raises(wb.WholeBodyError, match="already first"):
        studio.move_point("over_table", -1)
    with pytest.raises(wb.WholeBodyError, match="already last"):
        studio.move_point("cup", 1)
    with pytest.raises(wb.WholeBodyError, match="no point"):
        studio.delete_point("nope")
    assert b.name == "over_table" and c.name == "cup"


@pytest.mark.parametrize("xyz, msg", [((0.3, 0.0, -0.1), "z = "), ((0.3, float("nan"), 0.5), "finite"),
                                      (("a", 0, 0), "numbers"), ((0.3, 0.0), "3 finite"), ((3.0, 0, 0.5), "x = ")])
def test_bad_points_refused(studio, xyz, msg):
    with pytest.raises(wb.WholeBodyError, match=msg):
        studio.add_point(xyz)
    assert studio.points == []


def test_go_to_point_in_a_squat(studio, checker):
    p = squat(checker)
    target = near(studio, p, "right", (-0.04, 0.03, 0.02))
    studio.add_point(target)
    q = studio.go_to_point(p, "right", "point1")
    h = studio.hand_ik.hand(q, "right")
    assert np.linalg.norm(h.translation - target) < 1.5e-3
    assert np.allclose(h.rotation, studio.hand_ik.hand(p, "right").rotation, atol=2e-2)   # orientation kept
    assert np.allclose(q.legs["left"], p.legs["left"]) and np.allclose(q.waist, p.waist)
    studio.add_point(near(studio, p, "right", (0.8, 0.0, 0.0)), name="far")
    with pytest.raises(wb.WholeBodyError, match="'far'.*out of reach"):
        studio.go_to_point(p, "right", "far")


def test_points_to_keyframes(studio, checker):
    p = squat(checker)
    pts = [near(studio, p, "left", d) for d in ((-0.03, 0.0, 0.0), (-0.03, 0.0, 0.04), (0.0, -0.03, 0.04))]
    for x in pts:
        studio.add_point(x)
    with pytest.raises(wb.WholeBodyError):           # the first keyframe moves from standing: too short
        studio.points_to_keyframes(p, "left", 0.5)
    assert studio.keyframes == []
    kfs = studio.points_to_keyframes(p, "left", 3.0)
    assert [k.name for k in studio.keyframes] == ["point1", "point2", "point3"] == [k.name for k in kfs]
    for k, x in zip(studio.keyframes, pts):
        assert k.duration == 3.0
        assert np.linalg.norm(studio.hand_ik.hand(k.pose, "left").translation - x) < 1.5e-3
        assert np.allclose(k.pose.legs["right"], p.legs["right"]) and np.allclose(k.pose.arms["right"], ARMS["right"])
    assert studio.problem is None
    assert studio.undo() and studio.keyframes == []                   # one undo step for the lot


def test_points_to_keyframes_all_or_nothing(studio, checker):
    p = squat(checker)
    studio.add_point(near(studio, p, "left", (-0.03, 0.0, 0.0)))
    studio.add_point(near(studio, p, "left", (0.9, 0.0, 0.0)), name="far")
    with pytest.raises(wb.WholeBodyError, match="'far'"):
        studio.points_to_keyframes(p, "left", 3.0)
    assert studio.keyframes == []
    studio.delete_point("far")
    studio.delete_point("point1")
    with pytest.raises(wb.WholeBodyError, match="no points"):
        studio.points_to_keyframes(p, "left", 3.0)


def test_points_saved_and_loaded(studio, checker):
    p = squat(checker)
    studio.add(None, 3.0, p)
    studio.add_point((0.31, -0.2, 0.6))
    studio.add_point((0.3, 0.1, 0.55), name="cup")
    studio.save("pts")
    d = json.load(open(studio.path("pts")))
    assert d["points"] == [{"name": "point1", "xyz": [0.31, -0.2, 0.6]}, {"name": "cup", "xyz": [0.3, 0.1, 0.55]}]
    other = wb.WholeBodyStudio(checker)
    assert other.load("pts") is None
    assert [(q.name, list(q.xyz)) for q in other.points] == [("point1", [0.31, -0.2, 0.6]), ("cup", [0.3, 0.1, 0.55])]


def test_old_file_without_points_loads(studio, checker):
    studio.add(None, 3.0, squat(checker))
    studio.save("old")
    path = studio.path("old")
    d = json.load(open(path))
    del d["points"]
    json.dump(d, open(path, "w"))
    other = wb.WholeBodyStudio(checker)
    other.add_point((0.3, 0.0, 0.5))
    assert other.load("old") is None and other.points == [] and len(other.keyframes) == 1


@pytest.mark.parametrize("pts, msg", [("x", "list"), ([{"name": "a b", "xyz": [0, 0, 0.5]}], "name"),
                                      ([{"name": "a", "xyz": [0, 0]}], "3"),
                                      ([{"name": "a", "xyz": [0, 0, 0.5]}, {"name": "a", "xyz": [0, 0, 0.6]}], "twice"),
                                      ([{"name": "a", "xyz": [0, 0, True]}], "numbers")])
def test_bad_points_in_a_file_refused(studio, checker, pts, msg):
    studio.add(None, 3.0, squat(checker))
    studio.save("bad")
    d = json.load(open(studio.path("bad")))
    d["points"] = pts
    json.dump(d, open(studio.path("bad"), "w"))
    other = wb.WholeBodyStudio(checker)
    with pytest.raises(wb.WholeBodyError, match=msg):
        other.load("bad")
    assert other.keyframes == [] and other.points == []


# ── panel ──

def points_panel(checker):
    pnl = bare_panel(checker)
    pnl.pt_sel, pnl.marker, pnl._pt_nodes = None, None, []
    pnl.pt_side, pnl.pt_xyz, pnl.pt_name = Ctl("right"), Ctl((0.35, -0.2, 0.75)), Ctl("")
    pnl.pt_pick, pnl.pt_rename, pnl.pt_dur, pnl.pt_md = Ctl("(none)", options=[]), Ctl(""), Ctl(3.0), Ctl("")
    pnl.kf_pick, pnl.kf_name, pnl.kf_dur, pnl.list_md = Ctl("(none)", options=[]), Ctl(""), Ctl(2.0), Ctl("")
    pnl._draw_points = lambda: None
    del pnl._changed                                                     # the real list refresh
    return pnl


def test_panel_points_flow(checker):
    pnl = points_panel(checker)
    target = pnl.hand_ik.hand(pnl.pose, "right").translation + np.array([-0.03, 0.02, 0.0])
    pnl.pt_xyz.value = tuple(target)
    pnl._do(pnl._on_add_point)
    assert [p.name for p in pnl.wb.points] == ["point1"] and pnl.pt_sel == "point1"
    assert pnl.pt_pick.options == ["(none)", "point1"] and pnl.pt_pick.value == "point1"
    assert "point1" in pnl.pt_md.content
    pnl._do(pnl._on_go_point)
    assert np.linalg.norm(pnl.hand_ik.hand(pnl.pose, "right").translation - target) < 1.5e-3
    pnl.pt_rename.value = "grasp"
    pnl._do(pnl._on_rename_point)
    assert pnl.pt_sel == "grasp" and pnl.pt_pick.value == "grasp"
    pnl.pt_xyz.value = (0.3, -0.2, -0.5)                                 # under the floor: refused
    pnl._do(pnl._on_add_point)
    assert "z = " in pnl.app.said[-1] and len(pnl.wb.points) == 1
    pnl._do(pnl._on_points_kf)
    assert [k.name for k in pnl.wb.keyframes] == ["grasp"] and pnl.sel == pnl.wb.keyframes[0].id
    pnl._do(lambda: pnl._on_point_order("Delete"))
    assert pnl.wb.points == [] and pnl.pt_sel is None and pnl.pt_md.content == "_no points_"
    pnl._do(pnl._on_go_point)
    assert pnl.app.said[-1] == "select a point first"


def test_panel_marker_to_hand_and_pick(checker):
    pnl = points_panel(checker)
    pnl._do(pnl._on_marker_to_hand)
    assert np.allclose(pnl.pt_xyz.value, pnl.hand_ik.hand(pnl.pose, "right").translation, atol=1e-4)
    pnl.wb.add_point((0.2, 0.1, 0.5))
    pnl.pt_pick.value = "point1"
    pnl._do(pnl._on_pick_point)
    assert pnl.pt_sel == "point1" and np.allclose(pnl.pt_xyz.value, (0.2, 0.1, 0.5))
