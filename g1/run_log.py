"""Per-tick run log of the player, for measuring tracking and stop timing on the real robot.

Off unless a folder is given (player.py --log-dir DIR, or MOTION_STUDIO_RUN_LOG_DIR). It never changes a run:
every method catches its own errors, the buffer is preallocated and simply stops filling when full, and the file
is written only after the release has finished.

One file per run, DIR/run_<YYYYmmdd_HHMMSS>_<pid>.npz:
  t        float64 [n]   player clock (s); wall time = t - t0 + wall0 (both in `meta`)
  phase    int8    [n]   PHASES index: what the tick belonged to
  weight   float32 [n]   arm_sdk weight sent
  cmd      float32 [n,14] commanded arm joints, left 7 then right 7 (rad)
  meas     float32 [n,14] measured arm joints from rt/lowstate at that tick (NaN when none)
  hand     float32 [n,2] last hand command, left / right (1 open .. 0 closed; NaN without hands)
  events   JSON list of [t, name, text]
  meta     JSON dict: sequence, sha256, speed, hz, t0, wall0, args, dropped ticks, ...
"""
import json
import os
import time
from typing import Optional

import numpy as np

from core import config

PHASES = ["ramp_in", "move_to_start", "step", "hold", "move_back", "release", "other"]
ENV_DIR = "MOTION_STUDIO_RUN_LOG_DIR"
MAX_S = 900.0                       # s of ticks kept (15 min at CONTROL_HZ); later ticks are counted, not kept
NJ = 7                              # arm joints per side


class RunLog:
    def __init__(self, folder: str, now=time.perf_counter, hz: float = config.CONTROL_HZ, max_s: float = MAX_S):
        self.folder, self.now = folder, now
        self.cap = int(max_s * hz) + 1
        self.n = 0
        self.dropped = 0
        self.t = np.zeros(self.cap)
        self.phase = np.zeros(self.cap, np.int8)
        self.weight = np.zeros(self.cap, np.float32)
        self.cmd = np.zeros((self.cap, 2 * NJ), np.float32)
        self.meas = np.full((self.cap, 2 * NJ), np.nan, np.float32)
        self.hand = np.full((self.cap, 2), np.nan, np.float32)
        self.events = []
        self.meta = {"hz": hz, "t0": now(), "wall0": time.time(), "phases": PHASES}
        self.error: Optional[str] = None

    @classmethod
    def from_args(cls, folder: Optional[str], **kw) -> Optional["RunLog"]:
        """A RunLog when a folder is given (argument, else the environment), else None (logging off)."""
        folder = (folder or os.environ.get(ENV_DIR, "")).strip()
        return cls(os.path.expanduser(folder), **kw) if folder else None

    def tick(self, phase: str, q, weight: float, meas=None, hand=None) -> None:
        try:
            if self.n >= self.cap:
                self.dropped += 1
                return
            i = self.n
            self.t[i] = self.now()
            self.phase[i] = PHASES.index(phase) if phase in PHASES else len(PHASES) - 1
            self.weight[i] = weight
            self.cmd[i, :NJ], self.cmd[i, NJ:] = q["left"], q["right"]
            if meas is not None:
                self.meas[i, :NJ], self.meas[i, NJ:] = meas["left"], meas["right"]
            if hand is not None:
                self.hand[i] = hand["left"], hand["right"]
            self.n += 1
        except Exception as e:              # never into the control loop
            self.error = self.error or f"tick: {e}"

    def event(self, name: str, text: str = "") -> None:
        try:
            self.events.append([self.now(), name, str(text)])
        except Exception as e:
            self.error = self.error or f"event: {e}"

    def save(self, **meta) -> Optional[str]:
        """Write the file (after the release). Returns its path, or None if it could not be written."""
        try:
            os.makedirs(self.folder, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.meta["wall0"]))
            path = os.path.join(self.folder, f"run_{stamp}_{os.getpid()}.npz")
            m = dict(self.meta, dropped=self.dropped, error=self.error, **meta)
            n = self.n
            np.savez_compressed(path, t=self.t[:n], phase=self.phase[:n], weight=self.weight[:n],
                                cmd=self.cmd[:n], meas=self.meas[:n], hand=self.hand[:n],
                                events=np.array(json.dumps(self.events)), meta=np.array(json.dumps(m)))
            return path
        except Exception as e:
            self.error = self.error or f"save: {e}"
            return None


def load(path: str) -> dict:
    """A saved run as a dict of arrays plus `events` (list) and `meta` (dict)."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["events"] = json.loads(str(d["events"]))
    d["meta"] = json.loads(str(d["meta"]))
    return d
