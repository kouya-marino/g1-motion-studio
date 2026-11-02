"""Motor temperatures (display only): player.state_dict with a fake LowState (temperatures, voltage, error
words, 2 Hz throttle), the colour bands, the hottest-motor line, the Live joints table column, the error
listing and the 3D tint overlay (with a fake viser scene)."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from core import config
from studio import editor
from studio import motor_temps as mt
from g1 import player
from core import sequence as sq
from test_player import Clock, FakeIO, _measured

EXAMPLE = os.path.join(config.ROOT, "sequences", "example_pick.json")


def fake_lowstate(temps=None, vol=43.0, errors=None):
    """35 motor slots like unitree_hg LowState_: q, temperature [2] (int16), vol, motorstate."""
    temps, errors = temps or {}, errors or {}
    ms = [SimpleNamespace(q=0.01 * i, temperature=list(temps.get(i, (40, 41))), vol=vol + 0.01 * (i % 3),
                          motorstate=errors.get(i, 0)) for i in range(35)]
    return SimpleNamespace(motor_state=ms, imu_state=SimpleNamespace(rpy=[0.0, 0.0, 0.0]))


def fake_io(**kw):
    io = SimpleNamespace(_state=fake_lowstate(**kw))
    io.waist = lambda: np.array([ms.q for ms in io._state.motor_state[12:15]])
    return io


ARMS = {s: np.zeros(7) for s in config.SIDES}


# ── player.state_dict ──

def test_state_dict_carries_temps_voltage_and_only_nonzero_errors():
    io = fake_io(temps={16: (53, 60), 22: (56, 57)}, errors={3: 0x4})
    d = player.state_dict(io, ARMS, now=10.0)
    assert len(d["temp"]) == config.MOTOR_COUNT == 29
    assert d["temp"][16] == [53, 60] and d["temp"][22] == [56, 57] and d["temp"][0] == [40, 41]
    assert len(d["vol"]) == 29 and all(abs(v - 43.0) < 0.05 for v in d["vol"])
    assert d["err"] == {3: 4}
    back = json.loads(json.dumps(d))                          # as the editor receives it (str keys)
    assert mt.parse(back)["err"] == {3: 4}


def test_state_dict_motor_part_is_throttled_to_2_hz():
    io = fake_io()
    got = [player.state_dict(io, ARMS, now=k / 30) for k in range(90)]     # 3 s of 30 Hz lines
    with_temps = [k for k, d in enumerate(got) if "temp" in d]
    assert len(with_temps) == 6                                # every MOTOR_PERIOD = 0.5 s
    assert all("left" in d and "waist" in d for d in got)      # the pose is in every line
    assert all(("vol" in d) == ("err" in d) == ("temp" in d) for d in got)


def test_state_dict_without_motor_fields_never_fails():
    io = SimpleNamespace(_state=SimpleNamespace(motor_state=[SimpleNamespace(q=0.0) for _ in range(35)]))
    io.waist = lambda: np.zeros(3)
    d = player.state_dict(io, ARMS, now=0.0)                   # older fake / no temperature field
    assert "temp" not in d and d["waist"] == [0.0, 0.0, 0.0]


def test_playback_streams_temps_at_2_hz_and_runs_unchanged():
    seq = sq.validate_sequence(EXAMPLE)
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    io._state = fake_lowstate(temps={20: (61, 58)})
    io.waist = lambda: np.zeros(3)
    got, at = [], []
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None,
                      state_out=lambda d: (got.append(d), at.append(clock.t)))
    p.run(seq, _measured(seq))
    p.release()
    t_motor = [t for t, d in zip(at, got) if "temp" in d]
    assert len(t_motor) >= 10
    assert all(player.MOTOR_PERIOD <= dt < player.MOTOR_PERIOD + 0.05 for dt in np.diff(t_motor))   # ~2 Hz
    assert abs(len(t_motor) - (at[-1] - at[0]) / player.MOTOR_PERIOD) <= 2   # over the span of STATE lines
    assert next(d for d in got if "temp" in d)["temp"][20] == [61, 58]
    assert io.writes[-1][2] == 0.0                             # released as always


# ── colour bands, line, errors, table cell ──

@pytest.mark.parametrize("temp,err,want", [
    ((34, 34), 0, mt.OK), ((59, 59), 0, mt.OK), ((60, 40), 0, mt.WARN), ((40, 60), 0, mt.WARN),
    ((74, 74), 0, mt.WARN), ((75, 50), 0, mt.HOT), ((50, 90), 0, mt.HOT), ((30, 30), 0x10, mt.ERR)])
def test_band_uses_the_higher_value_and_errors(temp, err, want):
    assert mt.band(temp, err) == want


def test_limits_in_config():
    assert config.TEMP_WARN_C == 60 and config.TEMP_HOT_C == 75


def _data(temps=None, errors=None, vol=None):
    t = [[34, 34]] * 29
    for i, v in (temps or {}).items():
        t[i] = list(v)
    return {"temp": t, "vol": vol or [43.0] * 29, "err": dict(errors or {})}


def test_motor_labels_follow_lowstate_order():
    assert mt.label(0) == "left hip pitch" and mt.label(6) == "right hip pitch"
    assert mt.label(12) == "waist yaw" and mt.label(14) == "waist pitch"
    assert mt.label(16) == "left shoulder roll" and mt.label(28) == "right wrist yaw"


def test_hottest_line_text():
    d = _data({16: (53, 60), 22: (56, 57)})
    assert mt.hottest_text(d) == "Hottest: left shoulder roll 53/60 °C · 43.0 V · no motor errors"
    assert mt.hottest_text(None) == "Hottest: —"
    d = _data(vol=[42.8] * 28 + [43.1], errors={3: 4})
    assert mt.hottest_text(d).endswith("· 42.8–43.1 V · 1 motor error")
    assert mt.hottest_text(_data(errors={3: 4, 20: 1})).endswith("2 motor errors")


def test_hottest_html_colours_and_lists_errors():
    assert "#" not in mt.hottest_html(_data({16: (53, 59)}))           # below 60: plain
    assert mt.TEXT_COLORS[mt.WARN] in mt.hottest_html(_data({16: (53, 60)}))
    assert mt.TEXT_COLORS[mt.HOT] in mt.hottest_html(_data({16: (53, 75)}))
    h = mt.hottest_html(_data(errors={3: 0x4, 25: 0x80000000}))
    assert "left knee: 0x00000004" in h and "right elbow: 0x80000000" in h
    assert h.index("left knee") < h.index("right elbow")
    assert "—" in mt.hottest_html(None)


def test_error_lines():
    assert mt.error_lines(_data(errors={25: 0x80, 3: 0x4})) == ["left knee: 0x00000004",
                                                               "right elbow: 0x00000080"]
    assert mt.error_lines(_data()) == [] and mt.error_lines(None) == []


def test_temp_cell_markers():
    d = _data({16: (53, 60), 17: (80, 50), 18: (50, 59)})
    assert mt.temp_cell(d, 18) == "50/59"
    assert mt.temp_cell(d, 16) == "🟠 53/60"
    assert mt.temp_cell(d, 17) == "🔴 80/50"
    assert mt.temp_cell(None, 16) == "—"


# ── editor: Live joints table, hottest line, tint (no viser) ──

class Md:
    content = ""


class FakeTint:
    def __init__(self):
        self.calls = []

    def show(self, b):
        self.calls.append(b)

    def hide(self):
        self.calls.append(None)


def _bare_robot_app():
    app = editor.EditorApp.__new__(editor.EditorApp)
    app.joints_md, app.hottest_html = Md(), Md()
    app.show_temps = SimpleNamespace(value=True)
    app.motor_tint, app._motors, app._robot_view = FakeTint(), None, True
    return app


def _parts():
    import pinocchio as pin
    return {n: pin.SE3.Identity() for n in editor.EditorApp.PART_FRAMES}


STATE = {"left": [0.0] * 7, "right": [0.0] * 7, "waist": [0.0, 0.0, 0.0],
         "legs": {"left": [0.0] * 6, "right": [0.0] * 6}}


def test_joints_table_has_a_temperature_column_per_side():
    app = _bare_robot_app()
    app._joints_table(STATE, _parts(), np.zeros(3), force=True)
    assert "| left °C | right °C |" in app.joints_md.content and "—" in app.joints_md.content
    app._show_motors(dict(STATE, **_data({16: (53, 60), 22: (56, 57), 3: (34, 77), 12: (50, 51)})))
    app._joints_table(STATE, _parts(), np.zeros(3), force=True)
    rows = {r.split("|")[1].strip(): [c.strip() for c in r.split("|")[2:-1]]
            for r in app.joints_md.content.splitlines() if r.startswith("| ")}
    assert rows["shoulder roll"][2:] == ["🟠 53/60", "34/34"]
    assert rows["shoulder pitch"][2:] == ["34/34", "56/57"]
    assert rows["knee"][2:] == ["🔴 34/77", "34/34"]
    assert rows["waist yaw"][2] == "50/51" and rows["waist yaw"][3] == ""


def test_show_motors_updates_line_and_tint_only_with_data():
    app = _bare_robot_app()
    app._show_motors(STATE)                                     # a line without the motor part
    assert app.hottest_html.content == "" and app.motor_tint.calls == []
    app._show_motors(dict(STATE, **_data({16: (53, 61)}, errors={3: 4})))
    assert "left shoulder roll 53/61 °C" in app.hottest_html.content and "left knee" in app.hottest_html.content
    b = app.motor_tint.calls[-1]
    assert b[16] == mt.WARN and b[3] == mt.ERR and b[0] == mt.OK
    app.show_temps.value = False                               # the toggle hides the tint
    app._tint_motors()
    assert app.motor_tint.calls[-1] is None
    app.show_temps.value = True
    app._tint_motors()
    assert app.motor_tint.calls[-1][16] == mt.WARN


def test_tint_and_line_reset_when_the_robot_view_ends():
    app = _bare_robot_app()
    app._show_motors(dict(STATE, **_data()))
    app._robot_view = False                                    # what _set_robot_view(False) clears
    app._motors = None
    app.hottest_html.content = mt.hottest_html(None)
    app.motor_tint.hide()
    app._show_motors(dict(STATE, **_data()))                   # a late line after the view ended
    assert app._motors is None and "—" in app.hottest_html.content
    assert app.motor_tint.calls[-1] is None


# ── 3D overlay with a fake viser scene and the real URDF ──

class FakeScene:
    def __init__(self):
        self.nodes = {}

    def add_mesh_simple(self, name, vertices, faces, color, opacity, visible):
        h = SimpleNamespace(name=name, color=color, opacity=opacity, visible=visible, n=len(vertices),
                            sets=0)
        self.nodes[name] = h
        return h


@pytest.fixture(scope="module")
def urdf():
    import yourdfpy
    return yourdfpy.URDF.load(config.URDF_PATH, mesh_dir=config.MESH_DIR,
                              build_collision_scene_graph=False, load_collision_meshes=False)


def test_overlay_built_lazily_under_each_motor_link_and_updates_only_changes(urdf):
    sc = FakeScene()
    ov = mt.TempOverlay(sc, urdf)
    assert ov.hide() == 0 and sc.nodes == {}                   # nothing built while unused
    bands = [mt.OK] * 29
    assert ov.show(bands) == 29
    names = list(sc.nodes)
    assert len(names) >= 29 and all(sc.nodes[n].visible and sc.nodes[n].opacity < 1 for n in names)
    from viser.extras._urdf import _viser_name_from_frame        # where ViserUrdf puts the link's frame
    link = _viser_name_from_frame(urdf.scene, "left_shoulder_roll_link", "/robot/visual")
    assert link.startswith("/robot/visual/waist_yaw_link/") and f"{link}/motor_temp_0" in names
    assert any(n.endswith("/torso_link/motor_temp_0") for n in names)          # waist pitch
    torso = next(n for n in names if n.endswith("/torso_link/motor_temp_0"))
    assert sc.nodes[torso].color == mt.MESH_COLORS[mt.OK]
    assert ov.show(bands) == 0                                 # same bands: nothing sent
    bands[14] = mt.HOT
    assert ov.show(bands) == 1 and sc.nodes[torso].color == mt.MESH_COLORS[mt.HOT]
    assert ov.hide() == 29 and not any(h.visible for h in sc.nodes.values())
    assert len(sc.nodes) == len(names)                         # never re-added
