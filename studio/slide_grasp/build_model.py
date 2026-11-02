"""表示用のロボットモデル models/g1_inspire.urdf を作る（1 回だけ。app.py が無ければ自動で呼ぶ）。

体：models/g1_29dof.urdf（Unitree の公開データ。g1 の URDF と同じ中身であることを確認済み 2026-11-01）
手：models/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf の Inspire ハンド（L_*/R_* の部品）を、
    体の URDF の手首（*_wrist_yaw_link）に付け替える。体の URDF のゴムの手（*_rubber_hand）は外す。
出典：https://github.com/unitreerobotics/unitree_ros  robots/g1_description（BSD-3-Clause）
"""
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
BODY = os.path.join(MODELS, "g1_29dof.urdf")
HAND = os.path.join(MODELS, "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf")
OUT = os.path.join(MODELS, "g1_inspire.urdf")


OUT_LIGHT = os.path.join(MODELS, "g1_inspire_light.urdf")   # 画面の表示用（形を軽くした物）
LIGHT_DIR = "meshes_light"
LIGHT_CELL = 0.003             # この大きさ（m）より細かい凹凸をならす


def _cluster(mesh, cell):
    """形を軽くする：頂点を cell の格子でまとめ、つぶれた三角形を捨てる（表示用。面の向きは元のまま）"""
    import numpy as np
    import trimesh
    q = np.round(mesh.vertices / cell).astype(np.int64)
    u, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cnt = np.bincount(inv)
    v = np.stack([np.bincount(inv, mesh.vertices[:, k]) / cnt for k in range(3)], 1)
    f = inv[mesh.faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return trimesh.Trimesh(v, f[np.sort(first)], process=False)


def build_light(src=OUT, out=OUT_LIGHT):
    """表示用の軽いモデル：meshes/ の形を軽くして meshes_light/ に書き、URDF の参照先を差し替える"""
    import trimesh
    os.makedirs(os.path.join(MODELS, LIGHT_DIR), exist_ok=True)
    tree = ET.parse(src)
    for m in tree.getroot().iter("mesh"):
        fn = m.get("filename")
        dst = os.path.join(MODELS, LIGHT_DIR, os.path.basename(fn))
        if not os.path.exists(dst):
            _cluster(trimesh.load(os.path.join(MODELS, fn), force="mesh"), LIGHT_CELL).export(dst)
        m.set("filename", f"{LIGHT_DIR}/{os.path.basename(fn)}")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def build(out=OUT):
    body = ET.parse(BODY)
    root = body.getroot()
    for el in list(root):
        if el.tag == "joint" and el.get("name") in ("left_hand_palm_joint", "right_hand_palm_joint"):
            root.remove(el)
        if el.tag == "link" and el.get("name") in ("left_rubber_hand", "right_rubber_hand"):
            root.remove(el)
    hand = ET.parse(HAND).getroot()
    for el in hand:
        if el.tag in ("link", "joint") and el.get("name", "")[:2] in ("L_", "R_"):
            root.append(el)
    body.write(out, encoding="utf-8", xml_declaration=True)
    return out


if __name__ == "__main__":
    print(build())
    print(build_light())
