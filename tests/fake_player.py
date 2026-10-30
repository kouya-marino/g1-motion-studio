"""Stand-in for player.py in editor tests: prints like the player, releases on SIGINT."""
import json
import os
import signal
import sys
import time

args = sys.argv[1:]
if os.environ.get("FAKE_PLAYER_ARGS"):          # tests: which command lines were run
    with open(os.environ["FAKE_PLAYER_ARGS"], "a") as f:
        f.write(json.dumps(args) + "\n")
if "--read-pose" in args:
    print('POSE {"left": [0.1, 0.2, 0, 1.0, 0, 0, 0], "right": [0.1, -0.2, 0, 1.0, 0, 0, 0]}')
    sys.exit(0)
if "--state-burst" in args:                 # many STATE lines as fast as possible, then exit
    for i in range(3000):
        print('STATE {"left": [0, 0, 0, 1, 0, 0, 0], "right": [0, 0, 0, 1, 0, 0, 0], "i": %d}' % i)
    print("burst done", flush=True)
    sys.exit(0)
if "--monitor" in args:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    while True:
        print('STATE {"left": [0, 0, 0, 1, 0, 0, 0], "right": [0, 0, 0, 1, 0, 0, 0], "waist": [0, 0, 0]}', flush=True)
        time.sleep(0.05)
if "--dry-run" in args:
    print("largest joint offset from the measured pose to the first sample: 10.0 deg")
    print("dry run: nothing sent")
    sys.exit(0)


def on_int(*_):
    print("releasing arms over 3 s ...")
    print("released.")
    sys.exit(1)


signal.signal(signal.SIGINT, on_int)
print("step 1/1: test")
if "--stream-state" in args:
    print('STATE {"left": [0, 0, 0, 0.5, 0, 0, 0], "right": [0, 0, 0, 0.5, 0, 0, 0], "waist": [0.01, 0, 0]}', flush=True)
for _ in range(100):
    time.sleep(0.05)
print("done")
