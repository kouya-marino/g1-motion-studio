"""Slowly open and close ONE Inspire hand so you can confirm port, finger order and direction.

    python g1/hands_test.py --side right            # uses RIGHT_HAND_PORT (config/humanoid-g1.env)
    python g1/hands_test.py --side left --port /dev/serial/by-id/...-if02-port0

Stop the arm server first (Menu -> Modules -> g1-armserver): it owns the same serial ports.
Expected: the hand you named opens fully, closes slowly to a fist (thumb across the palm), then opens.
If the OTHER hand moves, swap LEFT_HAND_PORT / RIGHT_HAND_PORT. If it closes when it should open,
set INSPIRE_OPEN_VALUE / direction in config.py and report it.
"""
if __package__ in (None, ""):   # run as a file (python g1/hands_test.py): make the repo root importable
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import subprocess
import sys
import time

from core import config
from core import hands


def arm_server_active() -> bool:
    r = subprocess.run(["systemctl", "is-active", "--quiet", config.ARM_SERVER_UNIT])
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", choices=config.SIDES, required=True)
    ap.add_argument("--port", help="override the configured port for this side")
    ap.add_argument("--cycles", type=int, default=2)
    args = ap.parse_args()

    if arm_server_active():
        print(f"{config.ARM_SERVER_UNIT} is running and owns the hand ports: stop it first.")
        return 2
    port = args.port or (config.LEFT_HAND_PORT if args.side == "left" else config.RIGHT_HAND_PORT)
    print(f"{args.side} hand on {port}. Keep fingers clear. Press Enter to start (Ctrl+C to quit).")
    input()
    h = hands.Hands(sides=(args.side,), ports={args.side: port})
    try:
        for c in range(args.cycles):
            for v in [1.0 - i / 20 for i in range(21)] + [i / 20 for i in range(21)]:   # open -> closed -> open
                h.set(v, v)
                time.sleep(0.15)
            print(f"cycle {c + 1}/{args.cycles} done")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        h.set(1.0, 1.0)
        h.close()
    if h.errors:
        print("errors:", *h.errors[:5], sep="\n  ")
        return 1
    print(f"Did the {args.side} hand move, open fully and close to a fist? Report port/direction if not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
