"""reach_map.py の結果（out/reach_*.npy）から図を描き直す（計算はしない）。
使い方：python .local-docs/sim/redraw_maps.py
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np            # noqa: E402
import reach_map as rm        # noqa: E402
import slide_sim              # noqa: E402

_, _, table = slide_sim.bag_and_table(slide_sim.DEFAULT_RECORD)
for path in sorted(glob.glob(os.path.join(HERE, "out", "reach_*_raise*.npy"))):
    tag = os.path.basename(path)[len("reach_"):-len(".npy")]
    arm, rd = tag.split("_raise")
    g = np.load(path)
    rm.draw(g[0], f"{arm} hand, raise_deg {rd}: highest height (cm above table, 30 = 30 or more) with the palm angle kept\n"
                  f"(pos<=1cm, angle<=1.1deg, from 8 cm up; '-' = not even 8 cm). table: G1 record 30 Oct 20:17, tilt 7.4 deg",
            os.path.join(HERE, "out", f"reach_{tag}.png"), table)
    if len(g) > 2:
        rm.draw(g[2], f"{arm} hand, raise_deg {rd}: same, IK started only from the G1's seeds (raised pose / shoulder open)\n"
                      f"(30 = 30 or more; '-' = not even 8 cm)", os.path.join(HERE, "out", f"reach_{tag}_g1seed.png"), table)
    print(tag)
