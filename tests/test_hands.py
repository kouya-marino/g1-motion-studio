"""hands.py with a fake driver: angle mapping, rate-limited background writes, no hardware."""
import time

import config
import hands


class FakeHand:
    instances = []

    def __init__(self, port):
        self.port, self.writes, self.opened = port, [], False
        FakeHand.instances.append(self)

    def open(self):
        self.opened = True

    def close(self):
        self.opened = False

    def set_finger_angles(self, angles):
        time.sleep(0.005)                 # serial write takes time; must not block set()
        self.writes.append(list(angles))


def test_angle_mapping():
    assert hands.angles_for(1.0) == [config.INSPIRE_OPEN_VALUE] * 6
    closed = hands.angles_for(0.0)
    assert closed[:5] == [0] * 5 and closed[5] == config.INSPIRE_THUMB_ROTATE_CLOSED
    assert hands.angles_for(2.0) == hands.angles_for(1.0)       # clipped


def test_set_is_non_blocking_and_written_in_background():
    FakeHand.instances.clear()
    h = hands.Hands(hand_factory=FakeHand, ports={"left": "L", "right": "R"})
    t = time.perf_counter()
    for _ in range(100):
        h.set(0.5, 0.0)
    assert time.perf_counter() - t < 0.05                       # never waits for the serial port
    time.sleep(0.2)
    h.close()
    left, right = FakeHand.instances
    assert left.writes and left.writes[-1] == hands.angles_for(0.5)
    assert right.writes[-1] == hands.angles_for(0.0)
    assert len(left.writes) <= 3                                # unchanged value is not resent
    assert not left.opened


def test_only_requested_side():
    FakeHand.instances.clear()
    h = hands.Hands(sides=("right",), hand_factory=FakeHand, ports={"right": "R"})
    h.set(0.0, 0.2)
    time.sleep(0.1)
    h.close()
    assert len(FakeHand.instances) == 1 and FakeHand.instances[0].writes[-1] == hands.angles_for(0.2)
