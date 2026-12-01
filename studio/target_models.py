"""Textured 3D models for the Build tab's targets (studio/objects/*.glb, studio/objects/README.md), scaled to the
target's size: display only, the collision check keeps the simple shapes. None when a model is missing or
cannot be read (the editor then draws the simple shape)."""
import functools
import os
from typing import Optional, Sequence

import numpy as np

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "objects")
FILES = {"bottle": "bottle.glb", "chips": "chips.glb"}
# Turn about z (deg) that puts the model's long side along the target's size axes (depth x, width y, height z):
# the chips model is longest along x, the chips target along y.
YAW_DEG = {"bottle": 0.0, "chips": 90.0}


@functools.lru_cache(maxsize=None)
def _base(kind: str):
    """The model turned by YAW_DEG, origin at the bottom centre; None if missing or unreadable."""
    name = FILES.get(kind)
    path = os.path.join(DIR, name) if name else ""
    if not name or not os.path.exists(path):
        return None
    try:
        import trimesh
        loaded = trimesh.load(path, force="mesh", process=False)
        mesh = loaded.copy()
        a = np.radians(YAW_DEG.get(kind, 0.0))
        rot = np.eye(4)
        rot[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        mesh.apply_transform(rot)
        lo, hi = mesh.bounds
        mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
        return mesh
    except Exception:
        return None


@functools.lru_cache(maxsize=32)
def fitted(kind: str, size: Sequence[float]):
    """The model scaled to `size` (depth x, width y, height z in m), centred on the origin; None if no model."""
    base = _base(kind)
    if base is None:
        return None
    ext = base.extents
    mesh = base.copy()
    s = np.array(size, dtype=float) / ext
    mesh.apply_scale(s) if np.allclose(s, s[0]) else mesh.apply_transform(np.diag(list(s) + [1.0]))
    mesh.apply_translation([0.0, 0.0, -float(size[2]) / 2])
    return mesh


def available(kind: str) -> Optional[bool]:
    return _base(kind) is not None
