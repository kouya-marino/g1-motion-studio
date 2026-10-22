"""Inspire hand driver for the player (G1: serial Modbus through humanoid-g1's inspire_hand).

`set(left, right)` takes 0 (closed) .. 1 (open) per hand and returns at once; a background thread
writes the six finger angles to each hand at up to HAND_HZ, only when the value changed. A Modbus
write takes milliseconds over serial, so it must never run inside the player's control loop.

Finger order (register ANGLE_SET): little, ring, middle, index, thumb_bend, thumb_rotate; 0..1000,
0 = closed. "Closed" keeps the thumb rotated across the palm (INSPIRE_THUMB_ROTATE_CLOSED). VERIFY
direction and ports with hands_test.py before a sequence uses hands.

The arm server (g1-armserver) owns the same serial ports: stop it before using this module.
"""
import os
import sys
import threading
import time
from typing import Dict, Optional

import config

_STEP = 0.01      # a change below this (of 0..1) is not sent again


def _inspire_hand_class():
    root = os.path.abspath(config.HUMANOID_G1_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from inspire_hand.hand import InspireHand     # humanoid-g1/inspire_hand (serial Modbus)
    return InspireHand


def angles_for(value: float):
    """Six register values for an open fraction 0..1."""
    v = min(max(float(value), 0.0), 1.0)
    fingers = [int(round(config.INSPIRE_OPEN_VALUE * v))] * 5
    thumb_rot = int(round(config.INSPIRE_THUMB_ROTATE_CLOSED
                          + (config.INSPIRE_OPEN_VALUE - config.INSPIRE_THUMB_ROTATE_CLOSED) * v))
    return fingers + [thumb_rot]


class Hands:
    """Both hands, or the ones listed in `sides`. `hand_factory(port)` is for tests."""

    def __init__(self, sides=config.SIDES, hand_factory=None,
                 ports: Optional[Dict[str, str]] = None):
        ports = ports or {"left": config.LEFT_HAND_PORT, "right": config.RIGHT_HAND_PORT}
        factory = hand_factory or _inspire_hand_class()
        self.hands = {}
        for s in sides:
            h = factory(port=ports[s])
            h.open()
            self.hands[s] = h
        self._target = {s: None for s in self.hands}
        self._sent = {s: None for s in self.hands}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.errors = []
        self._thread = threading.Thread(target=self._run, name="hands", daemon=True)
        self._thread.start()

    def check(self) -> None:
        """Each hand must answer a register read (raises otherwise). Call before playback."""
        for s, h in self.hands.items():
            angles = h.get_finger_angles()
            if angles is None or len(angles) != 6:
                raise RuntimeError(f"{s} hand did not return its finger angles")

    def set(self, left: float, right: float) -> None:
        with self._lock:
            for s, v in (("left", left), ("right", right)):
                if s in self._target:
                    self._target[s] = min(max(float(v), 0.0), 1.0)

    def _run(self):
        period = 1.0 / config.HAND_HZ
        next_t = time.perf_counter()
        while not self._stop.is_set():
            with self._lock:
                todo = {s: v for s, v in self._target.items()
                        if v is not None and (self._sent[s] is None or abs(v - self._sent[s]) >= _STEP)}
            for s, v in todo.items():
                try:
                    self.hands[s].set_finger_angles(angles_for(v))
                    self._sent[s] = v
                except Exception as e:                # keep the arm loop alive; report at the end
                    self.errors.append(f"{s} hand: {e}")
            next_t += period
            time.sleep(max(0.0, next_t - time.perf_counter()))

    def close(self) -> None:
        """Stop the writer thread (last target is written first) and close the ports."""
        time.sleep(2.0 / config.HAND_HZ)
        self._stop.set()
        self._thread.join(timeout=1.0)
        for h in self.hands.values():
            try:
                h.close()
            except Exception:
                pass
