# Robot model (Unitree G1, 29 DOF, rev 1.0)

Copied unchanged from Unitree's `unitree_ros`, `robots/g1_description`:
- repo: https://github.com/unitreerobotics/unitree_ros
- commit: `5994d4faef0a9cadd3287f8de0199a67eeb2a259` (2026-09-30), the copy in the G1's `g1_stack/third_party/unitree_ros`
- license: BSD 3-Clause, Unitree Robotics, kept in `model/LICENSE` (required when redistributing these files)

| File | Used for |
|---|---|
| `g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` | default model, with the G1's Inspire RH56DFQ hands |
| `g1_29dof_rev_1_0.urdf` | hand-less model (`MOTION_STUDIO_HANDS=0`) |
| `meshes/` | only the 61 meshes these two URDFs reference (the full folder has 173, 111 MB) |

`core/config.py` loads the model from here; `MOTION_STUDIO_MODEL_DIR` points it at another g1_description
folder instead. To update: copy the two URDFs from a newer unitree_ros, then copy every `meshes/...` file they
reference (`grep -oh 'filename="[^"]*"' *.urdf`), update the commit above and run the tests.
