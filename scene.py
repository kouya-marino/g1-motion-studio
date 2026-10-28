"""Scene objects around G1 (no GUI): what the editor draws and what the collision check avoids.

Everything is in the pelvis frame (origin = pelvis, x forward, y left, z up, metres). Scene objects are
described from the floor (a table is "76.5 cm high"); `pelvis_height` (pelvis origin above the floor,
config.SCENE_PELVIS_HEIGHT) converts floor heights into pelvis-frame z.

A scene is a small registry of objects, one per key (KINDS). Each object kind provides
- `to_json()` / `from_json(d)` / `validate_json(d)`: its entry under "scene" in a sequence file;
- `obstacles()`: boxes the arms and hands must stay clear of (empty when hidden);
- `visuals()`: boxes the editor draws.
To add an object (e.g. a pick target), write a class with the same methods and add it to KINDS.

Sequence files store the scene under a top-level "scene" key: {"table": {...}}. Files without it (older
files) have an empty scene: nothing to avoid.
"""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import config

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
    """A table in front of G1: fixed size (config.TABLE_*), adjustable height, distance and shift.

    height: floor to the TOP surface; edge_x: near edge in front of the pelvis origin; shift_y: table
    centre left (+) / right (-); pelvis_height: pelvis origin above the floor used to place it.
    Only the top slab is an obstacle; the legs are drawn only."""
    KEY = "table"
    LABEL = "the table top"

    enabled: bool = config.TABLE_SHOWN
    height: float = config.TABLE_HEIGHT
    edge_x: float = config.TABLE_EDGE_X
    shift_y: float = config.TABLE_SHIFT_Y
    pelvis_height: float = config.SCENE_PELVIS_HEIGHT

    RANGES = {"height": config.TABLE_HEIGHT_RANGE, "edge_x": config.TABLE_EDGE_X_RANGE,
              "shift_y": config.TABLE_SHIFT_Y_RANGE, "pelvis_height": config.SCENE_PELVIS_HEIGHT_RANGE}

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


# Registry of scene object kinds: key in the file -> class. Add new kinds here.
KINDS = {Table.KEY: Table}


@dataclass(frozen=True)
class Scene:
    """The objects around G1, by key (at most one of each kind for now)."""
    objects: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "Scene":
        """What the editor starts with: the default table (config.TABLE_*)."""
        return cls({Table.KEY: Table()})

    def get(self, key: str):
        return self.objects.get(key)

    @property
    def table(self) -> Optional[Table]:
        return self.objects.get(Table.KEY)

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
