"""Inspire hand driver for the player (G1: serial Modbus through third_party/inspire_hand).

`set(left, right)` takes 0 (closed) .. 1 (open) per hand and returns at once; a background thread
writes the six finger angles to each hand at up to HAND_HZ, only when the value changed. A Modbus
write takes milliseconds over serial, so it must never run inside the player's control loop.

Finger order (register ANGLE_SET): little, ring, middle, index, thumb_bend, thumb_rotate; 0..1000,
0 = closed. "Closed" keeps the thumb rotated across the palm (INSPIRE_THUMB_ROTATE_CLOSED); a step marked
thumb_first turns the thumb first, then bends (angles_for, thumb_first). VERIFY
direction and ports with hands_test.py before a sequence uses hands.

The arm server (g1-armserver) owns the same serial ports: stop it before using this module.
"""
import threading
import time
from typing import Dict, Optional

from core import config

_STEP = 0.01      # a change below this (of 0..1) is not sent again


def _inspire_hand_class():
    from third_party.inspire_hand.hand import InspireHand     # copy of humanoid-g1's driver (serial Modbus)
    return InspireHand


def thumb_first(value: float, on: bool = True) -> float:
    """A hand value for a "thumb first" motion: the same 0..1 open fraction, negative (the frame-by-frame encoding the
    player, the collision check and the 3D hand pass to angles_for). Files keep 0..1 plus the step's `thumb_first`."""
    v = min(max(abs(float(value)), 0.0), 1.0)
    return -v if on else v


def open_fraction(value: float) -> float:
    """0 closed .. 1 open of a hand value of either kind."""
    return min(max(abs(float(value)), 0.0), 1.0)


def fingers_open(value: float) -> float:
    """How open the fingers are (0 closed .. 1 open) for a hand value of either kind: a thumb-first value keeps the
    fingers open while only the thumb turns (down to INSPIRE_THUMB_FIRST), then they bend."""
    v = open_fraction(value)
    if float(value) >= 0:
        return v
    split = min(max(float(config.INSPIRE_THUMB_FIRST), 0.0), 0.99)
    return min(v / split, 1.0) if split > 0 else v


def angles_for(value: float):
    """Six register values for a hand value: an open fraction 0..1 (fingers and thumb together), or -1..0 for the
    same fraction closed "thumb first" (thumb_first()): from open down to INSPIRE_THUMB_FIRST only the thumb rotation
    moves (to INSPIRE_THUMB_ROTATE_CLOSED, opposed to the fingers), below it the fingers and the thumb bend."""
    first = float(value) < 0
    v = open_fraction(value)
    o, rc = config.INSPIRE_OPEN_VALUE, config.INSPIRE_THUMB_ROTATE_CLOSED
    if not first:
        return [int(round(o * v))] * 5 + [int(round(rc + (o - rc) * v))]
    split = min(max(float(config.INSPIRE_THUMB_FIRST), 0.0), 0.99)
    if v >= split:
        f = (v - split) / (1.0 - split)                 # 1 open .. 0 thumb opposed
        return [o] * 5 + [int(round(rc + (o - rc) * f))]
    bend = v / split if split > 0 else v                # 1 open .. 0 closed
    return [int(round(o * bend))] * 5 + [rc]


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
                    self._target[s] = min(max(float(v), -1.0), 1.0)      # < 0: thumb first (angles_for)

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
