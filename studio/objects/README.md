# Target models (3D view only)

`bottle.glb` and `chips.glb` are drawn for the Build tab's water bottle and chips targets, scaled to the target's
size; the collision check keeps the simple shapes (cylinder, box). Without these files the editor draws the simple
shapes.

They are adapted from **NVIDIA SimReady Assets** (https://huggingface.co/datasets/nvidia/simready-assets):
`food_beverage_bottledWater_b01` and `food_processed_chips_a01`, © NVIDIA Corporation, licensed under
**CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).

Changes: converted from USD to glTF with `tools/convert_simready.py` (triangulated, colour texture only, reduced to
512 px, the bottle cap placed on the body, origin at the bottom centre).
