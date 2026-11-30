"""The player's checks for a sequence file, on any PC and without the robot: format, speed limit, self-collision
and the table (the same as g1/player.py runs before anything moves; the start offset needs the robot).

    python tools/check_sequence.py sequences/test_both_arm.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import collision, scene  # noqa: E402
from core import sequence as sq  # noqa: E402
from g1 import player  # noqa: E402


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    try:
        seq = player.load_sequence(args[0])
        checker = collision.CollisionChecker()
        checker.set_scene(scene.from_sequence(seq))
        player.preflight(seq, checker)
    except (sq.SequenceError, player.Abort, OSError, ValueError) as e:
        print(f"FAIL: {e}")
        return 1
    total = sum(st["duration"] for st in seq["steps"])
    print(f"OK: {len(seq['steps'])} steps, {total:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
