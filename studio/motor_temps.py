"""Motor temperatures, voltages and error words of the real robot, for the editor's Robot tab and 3D model.

Display only: the data comes from the player's STATE lines (player.motor_info, ~2 Hz) and nothing here
commands the robot, refuses a run or changes playback. The higher of a motor's two temperatures decides
its colour band: green below config.TEMP_WARN_C, orange from it, red from config.TEMP_HOT_C; a motor with
a non-zero error word is red too.
"""
import html
import threading
from typing import Dict, List, Optional

from core import config

# rt/lowstate motor slot -> URDF joint (legs 0-11, waist 12-14, left arm 15-21, right arm 22-28)
MOTOR_JOINTS = tuple([f"{s}_{x}_joint" for s in config.SIDES for x in config.LEG_JOINT_SUFFIXES]
                     + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
                     + [f"{s}_{x}_joint" for s in config.SIDES for x in config.ARM_JOINT_SUFFIXES])
assert len(MOTOR_JOINTS) == config.MOTOR_COUNT
LEG_MOTORS = {"left": list(range(0, 6)), "right": list(range(6, 12))}
WAIST_MOTORS = list(config.WAIST_MOTOR_INDEX)
ARM_MOTORS = config.MOTOR_INDEX

OK, WARN, HOT, ERR = "ok", "warn", "hot", "err"
MESH_COLORS = {OK: (60, 190, 90), WARN: (245, 150, 30), HOT: (230, 40, 40), ERR: (230, 40, 40)}
TEXT_COLORS = {WARN: "#e08000", HOT: "#d42020", ERR: "#d42020"}
MARKERS = {WARN: "🟠", HOT: "🔴"}
NO_DATA = "—"


def label(i: int) -> str:
    """'left shoulder roll' for motor slot i."""
    return MOTOR_JOINTS[i][:-len("_joint")].replace("_", " ")


def parse(state: dict) -> Optional[dict]:
    """The motor part of a STATE dict ({"temp", "vol", "err"} with int error keys), or None if this line
    carries none (it comes only every player.MOTOR_PERIOD)."""
    temp = state.get("temp")
    if not temp:
        return None
    return {"temp": [[int(v) for v in t] for t in temp],
            "vol": [float(v) for v in state.get("vol") or []],
            "err": {int(k): int(v) for k, v in (state.get("err") or {}).items() if int(v)}}


def band(temp, err: int = 0) -> str:
    """Colour band of one motor from its two temperatures (the higher decides) and its error word."""
    if err:
        return ERR
    t = max(temp)
    return HOT if t >= config.TEMP_HOT_C else WARN if t >= config.TEMP_WARN_C else OK


def bands(data: dict) -> List[str]:
    return [band(t, data["err"].get(i, 0)) for i, t in enumerate(data["temp"])]


def temp_cell(data: Optional[dict], i: int) -> str:
    """Live joints table cell: '53/60', with 🟠 / 🔴 past the limits (temperature only)."""
    if data is None or i >= len(data["temp"]):
        return NO_DATA
    t = data["temp"][i]
    mark = MARKERS.get(band(t))
    return f"{mark} {t[0]}/{t[1]}" if mark else f"{t[0]}/{t[1]}"


def hottest(data: dict) -> int:
    """Motor slot with the highest temperature (first one on a tie)."""
    return max(range(len(data["temp"])), key=lambda i: (max(data["temp"][i]), -i))


def voltage_text(vol: List[float]) -> str:
    if not vol:
        return f"{NO_DATA} V"
    lo, hi = min(vol), max(vol)
    return f"{lo:.1f} V" if hi - lo < 0.05 else f"{lo:.1f}–{hi:.1f} V"


def hottest_text(data: Optional[dict]) -> str:
    """Plain text of the hottest-motor line, e.g. 'Hottest: left shoulder roll 53/60 °C · 43.0 V · no motor
    errors'."""
    if data is None:
        return f"Hottest: {NO_DATA}"
    i = hottest(data)
    t = data["temp"][i]
    n = len(data["err"])
    errs = "no motor errors" if n == 0 else f"{n} motor error{'s' if n > 1 else ''}"
    return f"Hottest: {label(i)} {t[0]}/{t[1]} °C · {voltage_text(data['vol'])} · {errs}"


def error_lines(data: Optional[dict]) -> List[str]:
    """'left knee: 0x00000004' for every motor with a non-zero error word, in slot order."""
    if data is None:
        return []
    return [f"{label(i)}: 0x{w:08X}" for i, w in sorted(data["err"].items())]


def hottest_html(data: Optional[dict]) -> str:
    """The hottest-motor line (orange / red past the limits) and the motor errors under it."""
    style = "font-size:0.85em;line-height:1.5;padding:2px 0"
    if data is None:
        return f'<div style="{style}">{html.escape(hottest_text(None))}</div>'
    i = hottest(data)
    t = data["temp"][i]
    hot = html.escape(f"{label(i)} {t[0]}/{t[1]} °C")
    col = TEXT_COLORS.get(band(t))
    if col:
        hot = f'<span style="color:{col};font-weight:600">{hot}</span>'
    n = len(data["err"])
    errs = ("no motor errors" if n == 0 else
            f'<span style="color:{TEXT_COLORS[ERR]};font-weight:600">{n} motor error{"s" if n > 1 else ""}</span>')
    out = f'<div style="{style}">Hottest: {hot} · {html.escape(voltage_text(data["vol"]))} · {errs}'
    for line in error_lines(data):
        out += f'<br><span style="color:{TEXT_COLORS[ERR]}">⚠ {html.escape(line)}</span>'
    return out + "</div>"


def _node_name(scene, frame: str, root: str) -> str:
    """viser node name of a URDF frame, built like viser.extras.ViserUrdf does (root/base/.../frame)."""
    frames = []
    while frame != scene.graph.base_frame:
        frames.append(frame)
        frame = scene.graph.transforms.parents[frame]
    frames.append(root)
    return "/".join(frames[::-1])


class TempOverlay:
    """Tints each motor's link in the 3D model: a translucent coloured copy of the link's visual mesh
    (grown INFLATE along the normals so it does not z-fight), added as a child of the link's frame that
    ViserUrdf moves, so it follows the robot. Built on first use; a node is only touched when its motor's
    band changes."""
    OPACITY = 0.5
    INFLATE = 0.002            # m

    def __init__(self, scene_api, urdf, root: str = "/robot/visual"):
        self._api, self._urdf, self._root = scene_api, urdf, root
        self._nodes: Optional[Dict[int, list]] = None
        self._shown: List[Optional[str]] = [None] * config.MOTOR_COUNT   # band drawn now (None = hidden)
        self._lock = threading.Lock()

    def _build(self) -> None:
        sc = self._urdf.scene
        parents = sc.graph.transforms.parents
        self._nodes = {}
        for i, joint in enumerate(MOTOR_JOINTS):
            self._nodes[i] = []
            j = self._urdf.joint_map.get(joint)
            if j is None:
                continue
            for k, (g, mesh) in enumerate(sorted((g, m) for g, m in sc.geometry.items()
                                                 if parents.get(g) == j.child)):
                m = mesh.copy()
                m.apply_transform(self._urdf.get_transform(g, j.child))
                verts = m.vertices + m.vertex_normals * self.INFLATE
                self._nodes[i].append(self._api.add_mesh_simple(
                    f"{_node_name(sc, j.child, self._root)}/motor_temp_{k}", verts, m.faces,
                    color=MESH_COLORS[OK], opacity=self.OPACITY, visible=False))

    def show(self, motor_bands: Optional[List[Optional[str]]]) -> int:
        """Draw each motor in its band (None hides it; motor_bands None hides all). Returns the number of
        motors whose drawing changed."""
        with self._lock:
            want = list(motor_bands) if motor_bands is not None else [None] * config.MOTOR_COUNT
            want = (want + [None] * config.MOTOR_COUNT)[:config.MOTOR_COUNT]
            if self._nodes is None:
                if all(b is None for b in want):
                    return 0
                self._build()
            changed = 0
            for i, b in enumerate(want):
                if b == self._shown[i]:
                    continue
                for h in self._nodes[i]:
                    if b is not None:
                        h.color = MESH_COLORS[b]
                    h.visible = b is not None
                self._shown[i] = b
                changed += 1
            return changed

    def hide(self) -> int:
        return self.show(None)
