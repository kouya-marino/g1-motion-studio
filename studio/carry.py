"""The target object carried by a hand in Play preview and the live robot view (display only: the target's planned
position never changes). A hand that closes (its value goes below CLOSED) with the palm centre within ATTACH_DIST
of the object picks it up: from then on the object keeps its pose relative to the palm. When that hand opens again
(above OPEN) the object stays where it was put down. reset() puts it back on its target pose."""
from typing import Dict, Optional

import numpy as np
import pinocchio as pin

from core.hands import fingers_open

CLOSED = 0.5            # hand value (1 open .. 0 closed) below which a hand holds
OPEN = 0.5              # above which it lets go
ATTACH_DIST = 0.12      # m, palm centre to object centre (a surface grasp, a palm aimed higher for sag, the sag)


class Carry:
    def __init__(self, attach_dist: float = ATTACH_DIST):
        self.attach_dist = attach_dist
        self.pose: Optional[pin.SE3] = None        # the object's pose now (pelvis frame)
        self.side: Optional[str] = None            # the hand holding it
        self._rel: Optional[pin.SE3] = None        # object in the palm frame while held
        self._last: Dict[str, Optional[float]] = {}

    def reset(self, target_pose: pin.SE3) -> None:
        self.pose, self.side, self._rel, self._last = pin.SE3(target_pose), None, None, {}

    @property
    def moved(self) -> bool:
        return self.side is not None or self._rel is not None

    def update(self, palms: Dict[str, pin.SE3], hands: Optional[Dict[str, Optional[float]]]) -> Optional[pin.SE3]:
        """The object's pose for this frame. palms: {side: palm centre pose}; hands: {side: 0..1} (None: unknown,
        e.g. the live view while no run drives the hands: nothing is picked up or let go)."""
        if self.pose is None:
            return None
        # the fingers decide (a thumb-first value turns only the thumb down to INSPIRE_THUMB_FIRST)
        hands = {s: (None if v is None else fingers_open(v)) for s, v in (hands or {}).items()}
        if self.side is not None:
            h = hands.get(self.side)
            if h is not None and h > OPEN:
                self.side, self._rel = None, None                  # let go: it stays where it is
            else:
                self.pose = palms[self.side] * self._rel
        if self.side is None:
            for side, palm in palms.items():
                h, before = hands.get(side), self._last.get(side)
                closing = h is not None and h < CLOSED and (before is None or before >= CLOSED)
                if closing and np.linalg.norm(palm.translation - self.pose.translation) <= self.attach_dist:
                    self.side, self._rel = side, palm.inverse() * self.pose
                    break
        self._last = {s: hands.get(s) for s in palms}
        return self.pose
