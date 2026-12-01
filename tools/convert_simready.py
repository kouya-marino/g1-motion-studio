"""Convert two NVIDIA SimReady assets (USD) into the editor's target models (glTF binary, studio/objects/).

    pip install usd-core trimesh pillow          # usd-core only for this one-time conversion
    python tools/convert_simready.py SIMREADY_DIR

SIMREADY_DIR holds, from https://huggingface.co/datasets/nvidia/simready-assets (CC BY 4.0):
    food_beverage_bottledWater_b01/simready_usd/{payloads/geometries.usd, Textures/t_bottledWater_white_b01_alb.png}
    food_processed_chips_a01/simready_usd/{payloads/geometries.usd, Textures/t_chips_red_a01_alb.png}

Changes made (CC BY 4.0 asks to indicate them): the meshes are triangulated and written as glTF with only the
colour (albedo) texture, reduced to TEXTURE_PX; the bottle cap is placed on the body as in the asset's base.usda;
the origin is the bottom centre. The editor scales each model to the target's size (scene.Target.size).
"""
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "studio", "objects")
TEXTURE_PX = 512
ASSETS = {
    "bottle": ("food_beverage_bottledWater_b01", "t_bottledWater_white_b01_alb.png",
               {"cap": (0.0, 0.0, 0.2365353703)}),       # base.usda: the cap object's translate
    "chips": ("food_processed_chips_a01", "t_chips_red_a01_alb.png", {}),
}


def read_meshes(path: str, offsets: dict):
    """[(corner positions (n, 3), corner uvs (n, 2), triangles (m, 3))] of every mesh, in metres, z up."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(path)
    assert UsdGeom.GetStageUpAxis(stage) == "Z", "expected a z-up asset"
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
        pts = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3] * unit
        for key, off in offsets.items():
            if key in prim.GetName():
                pts = pts + np.array(off)
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        uv = np.array(st.ComputeFlattened(), dtype=float)
        corner_uv = uv if st.GetInterpolation() == "faceVarying" else uv[idx]
        tris, start = [], 0
        for c in counts:                                   # fan triangulation of each polygon
            for k in range(1, c - 1):
                tris.append((start, start + k, start + k + 1))
            start += c
        out.append((pts[idx], corner_uv, np.array(tris)))
    return out


def convert(simready_dir: str, name: str) -> str:
    import trimesh
    from PIL import Image
    folder, texture, offsets = ASSETS[name]
    base = os.path.join(simready_dir, folder, "simready_usd")
    parts = read_meshes(os.path.join(base, "payloads", "geometries.usd"), offsets)
    v = np.vstack([p[0] for p in parts])
    uv = np.vstack([p[1] for p in parts])
    faces, n = [], 0
    for p in parts:
        faces.append(p[2] + n)
        n += len(p[0])
    faces = np.vstack(faces)
    lo, hi = v.min(0), v.max(0)
    v = v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]          # origin: bottom centre
    img = Image.open(os.path.join(base, "Textures", texture)).convert("RGB")
    img.thumbnail((TEXTURE_PX, TEXTURE_PX))
    mesh = trimesh.Trimesh(v, faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, image=img))
    mesh.merge_vertices(merge_tex=False)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.glb")
    mesh.export(path)
    size = v.max(0) - v.min(0)
    print(f"{path}: {len(mesh.faces)} triangles, {size[0] * 100:.1f} x {size[1] * 100:.1f} x {size[2] * 100:.1f} cm, "
          f"{os.path.getsize(path) / 1024:.0f} KB")
    return path


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    for name in ASSETS:
        convert(args[0], name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
