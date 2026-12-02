"""The object follows the hand that grasps it, stays where it is put down, and is not picked up from afar."""
import numpy as np
import pinocchio as pin
import pytest

from studio.carry import Carry


def palm(x, y, z, yaw=0.0):
    return pin.SE3(pin.utils.rotate("z", yaw), np.array([x, y, z], dtype=float))


@pytest.fixture
def carry():
    c = Carry()
    c.reset(pin.SE3(np.eye(3), np.array([0.35, -0.20, 0.16])))
    return c


def test_grasp_carry_and_put_down(carry):
    p0 = palm(0.35, -0.23, 0.16)                               # at the bottle's right side
    carry.update({"right": p0}, {"right": 1.0})                # open: nothing happens
    carry.update({"right": p0}, {"right": 0.0})                # closes next to it: picked up
    assert carry.side == "right"
    lifted = carry.update({"right": palm(0.35, -0.23, 0.24)}, {"right": 0.0})
    np.testing.assert_allclose(lifted.translation, [0.35, -0.20, 0.24], atol=1e-9)   # follows the palm
    turned = carry.update({"right": palm(0.35, -0.23, 0.24, yaw=0.5)}, {"right": 0.0})
    assert not np.allclose(turned.rotation, np.eye(3))         # turns with the palm
    carry.update({"right": palm(0.35, -0.23, 0.16, yaw=0.5)}, {"right": 0.0})
    put = carry.update({"right": palm(0.35, -0.23, 0.16, yaw=0.5)}, {"right": 1.0})  # opens: let go
    assert carry.side is None
    after = carry.update({"right": palm(0.04, -0.25, 0.16)}, {"right": 1.0})        # backs out: it stays
    np.testing.assert_allclose(after.translation, put.translation)


def test_not_picked_up_from_afar_or_by_a_hand_that_was_already_closed(carry):
    carry.update({"right": palm(0.04, -0.25, 0.16)}, {"right": 0.0})     # closed, far away
    carry.update({"right": palm(0.35, -0.23, 0.16)}, {"right": 0.0})     # arrives closed: no new closing
    assert carry.side is None
    carry.update({"left": palm(0.35, 0.20, 0.16)}, {"left": 0.0})       # the other hand closes far away
    assert carry.side is None


def test_unknown_hands_change_nothing(carry):
    carry.update({"right": palm(0.35, -0.23, 0.16)}, None)
    assert carry.side is None
    carry.update({"right": palm(0.35, -0.23, 0.16)}, {"right": 1.0})
    carry.update({"right": palm(0.35, -0.23, 0.16)}, {"right": 0.0})
    carry.update({"right": palm(0.35, -0.23, 0.30)}, None)               # held, hands unknown: keeps holding
    assert carry.side == "right" and carry.pose.translation[2] == pytest.approx(0.30)


def test_reset_puts_it_back(carry):
    carry.update({"right": palm(0.35, -0.23, 0.16)}, {"right": 1.0})
    carry.update({"right": palm(0.35, -0.23, 0.16)}, {"right": 0.0})
    carry.update({"right": palm(0.35, -0.23, 0.30)}, {"right": 0.0})
    carry.reset(pin.SE3(np.eye(3), np.array([0.35, -0.20, 0.16])))
    assert carry.side is None and carry.pose.translation[2] == pytest.approx(0.16)


def test_thumb_first_values_follow_the_fingers(carry):
    """A thumb-first hand (negative) holds once the fingers close, and lets go when the fingers open again even
    though the thumb is still turned (-INSPIRE_THUMB_FIRST)."""
    from core import config
    p = palm(0.35, -0.23, 0.16)
    carry.update({"right": p}, {"right": -1.0})
    carry.update({"right": p}, {"right": -config.INSPIRE_THUMB_FIRST})     # thumb turned, fingers open
    assert carry.side is None
    carry.update({"right": p}, {"right": -0.0})
    carry.update({"right": p}, {"right": -0.1})
    assert carry.side == "right"
    carry.update({"right": p}, {"right": -config.INSPIRE_THUMB_FIRST})     # fingers open, thumb still turned
    assert carry.side is None
