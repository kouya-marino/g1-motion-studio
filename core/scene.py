"""Scene objects around the G1 (no GUI): what the editor draws and what the collision check avoids.

Everything is in the pelvis frame (origin = pelvis, x forward, y left, z up, metres). Scene objects are
described from the floor (a table is "76.5 cm high"); `pelvis_height` (pelvis origin above the floor,
config.PELVIS_HEIGHT, the same value as the editor's floor grid) converts floor heights into pelvis-frame z.

A scene is a small registry of objects, one per key (KINDS). Each object kind provides
- `to_json()` / `from_json(d)` / `validate_json(d)`: its entry under "scene" in a sequence file;
- `obstacles()`: boxes the arms and hands must stay clear of (empty when hidden);
- `visuals()`: boxes the editor draws.
Kinds: the table (an obstacle) and the pick target (drawn by the editor, never an obstacle). To add an
object, write a class with the same methods and add it to KINDS.

Sequence files store the scene under a top-level "scene" key: {"table": {...}, "target": {...}}. Files
without it (older files) have an empty scene: nothing to avoid; files without "target" have no target.
"""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import math

from core import config

Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in the pelvis frame. `label` is how messages name it ("the table top")."""
    name: str                       # node name, unique in the scene ("table/top")
    label: str
    center: Vec3
    size: Vec3


def _clamp(v: float, lo_hi: Tuple[float, float]) -> float:
    lo, hi = lo_hi
    return min(max(float(v), lo), hi)


def _number(d: dict, key: str, where: str, lo_hi: Tuple[float, float]) -> float:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise ValueError(f"{where}.{key} must be a number, got {v!r}")
    lo, hi = lo_hi
    if not lo - 1e-9 <= v <= hi + 1e-9:
        raise ValueError(f"{where}.{key} = {v:g} m is outside {lo:g} .. {hi:g} m")
    return float(v)


@dataclass(frozen=True)
class Table:
    """A table in front of the G1: fixed size (config.TABLE_*), adjustable height, distance and shift.

    height: floor to the TOP surface; edge_x: near edge in front of the pelvis origin; shift_y: table
    centre left (+) / right (-); pelvis_height: pelvis origin above the floor used to place it.
    Only the top slab is an obstacle; the legs are drawn only."""
    KEY = "table"
    LABEL = "the table top"

    enabled: bool = config.TABLE_SHOWN
    height: float = config.TABLE_HEIGHT
    edge_x: float = config.TABLE_EDGE_X
    shift_y: float = config.TABLE_SHIFT_Y
    pelvis_height: float = field(default_factory=lambda: config.PELVIS_HEIGHT)   # the value at creation

    RANGES = {"height": config.TABLE_HEIGHT_RANGE, "edge_x": config.TABLE_EDGE_X_RANGE,
              "shift_y": config.TABLE_SHIFT_Y_RANGE, "pelvis_height": config.PELVIS_HEIGHT_RANGE}

    def clamped(self) -> "Table":
        """The same table with every value inside its range (what the editor's fields allow)."""
        return replace(self, enabled=bool(self.enabled),
                       **{k: _clamp(getattr(self, k), r) for k, r in self.RANGES.items()})

    # ── geometry (pelvis frame) ──
    @property
    def top_z(self) -> float:
        """Top surface, pelvis frame."""
        return self.height - self.pelvis_height

    @property
    def floor_z(self) -> float:
        return -self.pelvis_height

    def top_box(self) -> Box:
        t = config.TABLE_TOP_THICKNESS
        return Box(f"{self.KEY}/top", self.LABEL,
                   (self.edge_x + config.TABLE_DEPTH / 2, self.shift_y, self.top_z - t / 2),
                   (config.TABLE_DEPTH, config.TABLE_WIDTH, t))

    def leg_boxes(self) -> List[Box]:
        bottom = self.top_z - config.TABLE_TOP_THICKNESS            # underside of the top slab
        h = max(bottom - self.floor_z, 1e-3)
        off = config.TABLE_LEG_INSET + config.TABLE_LEG / 2
        xs = (self.edge_x + off, self.edge_x + config.TABLE_DEPTH - off)
        ys = (self.shift_y - config.TABLE_WIDTH / 2 + off, self.shift_y + config.TABLE_WIDTH / 2 - off)
        return [Box(f"{self.KEY}/leg{i}", "a table leg", (x, y, self.floor_z + h / 2),
                    (config.TABLE_LEG, config.TABLE_LEG, h))
                for i, (x, y) in enumerate((x, y) for x in xs for y in ys)]

    def obstacles(self) -> List[Box]:
        return [self.top_box()] if self.enabled else []

    def visuals(self) -> List[Box]:
        return [self.top_box()] + self.leg_boxes() if self.enabled else []

    # ── file ──
    def to_json(self) -> dict:
        return {"enabled": bool(self.enabled), "height": round(float(self.height), 4),
                "edge_x": round(float(self.edge_x), 4), "shift_y": round(float(self.shift_y), 4),
                "pelvis_height": round(float(self.pelvis_height), 4)}

    @classmethod
    def validate_json(cls, d, where: str = "scene.table") -> "Table":
        if not isinstance(d, dict):
            raise ValueError(f"{where} must be an object")
        if not isinstance(d.get("enabled"), bool):
            raise ValueError(f"{where}.enabled must be true or false")
        return cls(enabled=d["enabled"], **{k: _number(d, k, where, r) for k, r in cls.RANGES.items()})

    @classmethod
    def from_json(cls, d) -> "Table":
        return cls.validate_json(d)


def _vector(d: dict, key: str, where: str, ranges) -> Vec3:
    v = d.get(key)
    if not isinstance(v, list) or len(v) != 3:
        raise ValueError(f"{where}.{key} must be a list of 3 numbers, got {v!r}")
    return tuple(_number({f"{key}[{i}]": x}, f"{key}[{i}]", where, r) for i, (x, r) in enumerate(zip(v, ranges)))


@dataclass(frozen=True)
class Target:
    """The object to pick (config.TARGET_TYPES: ball, bottle, chips): a bottle stands upright, the chips bag lies flat.

    size: (depth x, width y, height z) before the yaw (a bottle: diameter, diameter, height; a ball: its
    diameter three times); position: its CENTRE in the pelvis frame = the grasp point; yaw_deg: turn about
    z (0 = facing the G1). Without a position it stands on the default table, TARGET_BEHIND_EDGE behind the
    near edge at y = TARGET_Y. Not an obstacle: the hand closes on it. The editor draws it (with its gizmo),
    so visuals() is empty."""
    KEY = "target"

    kind: str = config.TARGET_TYPE
    size: Optional[Vec3] = None                # None: config.TARGET_SIZES[kind]
    position: Optional[Vec3] = None            # None: on the default table
    yaw_deg: float = 0.0

    def __post_init__(self):
        if self.kind not in config.TARGET_TYPES:
            raise ValueError(f"target type must be one of {', '.join(config.TARGET_TYPES)}, got {self.kind!r}")
        if self.size is None:
            object.__setattr__(self, "size", tuple(config.TARGET_SIZES[self.kind]))
        object.__setattr__(self, "size", self._shaped(tuple(float(v) for v in self.size)))
        if self.position is None:
            t = Table()
            object.__setattr__(self, "position", (t.edge_x + config.TARGET_BEHIND_EDGE, config.TARGET_Y,
                                                  t.top_z + self.size[2] / 2))
        object.__setattr__(self, "position", tuple(float(v) for v in self.position))

    def _shaped(self, size: Vec3) -> Vec3:
        """A ball is as deep and tall as it is wide, a bottle as deep as it is wide (its diameter)."""
        if self.kind == "ball":
            return (size[1], size[1], size[1])
        if self.kind == "bottle":
            return (size[1], size[1], size[2])
        return size

    RANGES = {"size": (config.TARGET_SIZE_RANGE,) * 3,
              "position": (config.TARGET_X_RANGE, config.TARGET_Y_RANGE, config.TARGET_Z_RANGE)}

    @property
    def label(self) -> str:
        return config.TARGET_LABELS[self.kind]

    @property
    def center(self) -> Vec3:
        """The grasp point: middle of the bottle's height, centre of the bag, centre of the ball."""
        return self.position

    @property
    def bottom_z(self) -> float:
        return self.position[2] - self.size[2] / 2

    @property
    def rotation(self):
        """3x3 rotation of the object (yaw about z), as nested lists."""
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

    def with_kind(self, kind: str) -> "Target":
        """Another type at the same spot with that type's default size, its bottom where it was."""
        new = Target(kind, None, self.position, self.yaw_deg)
        x, y, _ = self.position
        return replace(new, position=(x, y, self.bottom_z + new.size[2] / 2))

    def on_table(self, table: Table) -> "Target":
        """The same target standing on the table top (x, y kept)."""
        x, y, _ = self.position
        return replace(self, position=(x, y, table.top_z + self.size[2] / 2))

    def clamped(self) -> "Target":
        return Target(self.kind, tuple(_clamp(v, r) for v, r in zip(self.size, self.RANGES["size"])),
                      tuple(_clamp(v, r) for v, r in zip(self.position, self.RANGES["position"])),
                      _clamp(self.yaw_deg, config.TARGET_YAW_RANGE_DEG))

    def obstacles(self) -> List[Box]:
        return []

    def visuals(self) -> List[Box]:
        return []

    # ── file ──
    def to_json(self) -> dict:
        return {"type": self.kind, "size": [round(float(v), 4) for v in self.size],
                "position": [round(float(v), 4) for v in self.position], "yaw_deg": round(float(self.yaw_deg), 2)}

    @classmethod
    def validate_json(cls, d, where: str = "scene.target") -> "Target":
        if not isinstance(d, dict):
            raise ValueError(f"{where} must be an object")
        if d.get("type") not in config.TARGET_TYPES:
            raise ValueError(f"{where}.type must be one of {', '.join(config.TARGET_TYPES)}, got {d.get('type')!r}")
        lo, hi = config.TARGET_YAW_RANGE_DEG
        yaw = d.get("yaw_deg")
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or yaw != yaw or not lo <= yaw <= hi:
            raise ValueError(f"{where}.yaw_deg must be a number from {lo:g} to {hi:g}, got {yaw!r}")
        return cls(d["type"], _vector(d, "size", where, cls.RANGES["size"]),
                   _vector(d, "position", where, cls.RANGES["position"]), float(yaw))

    @classmethod
    def from_json(cls, d) -> "Target":
        return cls.validate_json(d)


# Registry of scene object kinds: key in the file -> class. Add new kinds here.
KINDS = {Table.KEY: Table, Target.KEY: Target}


@dataclass(frozen=True)
class Scene:
    """The objects around the G1, by key (at most one of each kind for now)."""
    objects: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "Scene":
        """What the editor starts with: the default table (config.TABLE_*) and a target on it."""
        return cls({Table.KEY: Table(), Target.KEY: Target()})

    def get(self, key: str):
        return self.objects.get(key)

    @property
    def table(self) -> Optional[Table]:
        return self.objects.get(Table.KEY)

    @property
    def target(self) -> Optional[Target]:
        return self.objects.get(Target.KEY)

    def with_object(self, obj) -> "Scene":
        """A copy with `obj` added or replaced (by its KEY)."""
        objs = dict(self.objects)
        objs[obj.KEY] = obj
        return Scene(objs)

    def obstacles(self) -> List[Box]:
        return [b for o in self.objects.values() for b in o.obstacles()]

    def visuals(self) -> List[Box]:
        return [b for o in self.objects.values() for b in o.visuals()]

    def key(self) -> tuple:
        """Identifies what the collision check sees (equal keys = same obstacles)."""
        return tuple(self.obstacles())

    def to_json(self) -> dict:
        return {k: o.to_json() for k, o in self.objects.items()}

    @classmethod
    def validate_json(cls, d) -> "Scene":
        """Scene from a file's "scene" entry; ValueError (plain words) if malformed or unknown."""
        if not isinstance(d, dict):
            raise ValueError("scene must be an object")
        objs = {}
        for k, v in d.items():
            if k not in KINDS:
                raise ValueError(f"scene: unknown object {k!r} (known: {', '.join(KINDS)})")
            objs[k] = KINDS[k].validate_json(v, f"scene.{k}")
        return cls(objs)

    from_json = validate_json


def from_sequence(seq: dict) -> Scene:
    """The scene a sequence was made with; a file without "scene" has an empty one."""
    return Scene.validate_json(seq["scene"]) if "scene" in seq else Scene()
