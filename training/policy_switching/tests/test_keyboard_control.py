import math

import pytest

from policy_switching.training.keyboard_control import (
    HeadingController, HeldVelocityCommandController, control_heading_wxyz,
)


def test_held_translation_and_turn_release_independently():
    controller = HeldVelocityCommandController()
    for _ in range(5):
        forward, turn = controller.update({"W", "A"})
        assert forward == 1.5
    assert (forward, turn) == pytest.approx((1.5, .5))
    assert controller.update({"W"}) == pytest.approx((1.5, 0))
    assert controller.update({"D"}) == pytest.approx((0, -.10))
    assert controller.update(set()) == (0, 0)


def test_translation_reverses_immediately_and_turn_ramps_through_zero():
    controller = HeldVelocityCommandController()
    assert controller.update({"UP", "LEFT"}) == pytest.approx((1.5, .1))
    assert controller.update({"DOWN", "RIGHT"}) == (-1.5, 0)
    assert controller.update({"W", "S", "A", "D"}) == (0, 0)
    for _ in range(100):
        forward, _ = controller.update({"S", "D"})
        assert forward == -1.5
    assert (controller.forward, controller.yaw_request) == (-1.5, -1.0)
    assert controller.update({"SPACE", "W", "A"}) == (0, 0)


@pytest.mark.parametrize("positive, negative", [("W", "S"), ("UP", "DOWN"), ("W", "DOWN"), ("UP", "S")])
def test_fixed_translation_press_hold_release_and_opposing_aliases(positive, negative):
    controller = HeldVelocityCommandController()
    assert controller.update({positive}) == (1.5, 0)
    for _ in range(100):
        assert controller.update({positive}) == (1.5, 0)
    assert controller.update({positive, negative}) == (0, 0)
    assert controller.update({negative}) == (-1.5, 0)
    for _ in range(100):
        assert controller.update({negative}) == (-1.5, 0)
    assert controller.update(set()) == (0, 0)
    assert controller.update({positive}) == (1.5, 0)
    controller.reset()
    assert (controller.forward, controller.yaw_request) == (0, 0)


def test_heading_integrates_turn_request_then_holds_target_with_p_one():
    controller = HeadingController()
    controller.reset(.7)
    for _ in range(50):
        output = controller.update(.7, .5, .02)
    assert controller.target_heading == pytest.approx(1.2)
    assert output == pytest.approx(.5)
    assert controller.update(1.0, 0, .02) == pytest.approx(.2)
    assert controller.target_heading == pytest.approx(1.2)
    assert controller.update(1.2, 0, .02) == pytest.approx(0)
    assert (controller.kp, controller.kd) == (1.0, 0.0)


def test_heading_wrap_uses_shortest_error_and_reset_discards_old_target():
    controller = HeadingController()
    controller.reset(math.pi - .01)
    assert controller.update(-math.pi + .01, 0, .02) == pytest.approx(-.02)
    assert controller.update(0, 0, .02) == 1
    assert controller.update(-.3, 1, .02, stop=True) == 0
    assert controller.target_heading == pytest.approx(-.3)
    controller.reset(2.1)
    assert controller.update(2.1, 0, .02) == 0


def test_control_frame_heading_rotates_usd_minus_y():
    assert control_heading_wxyz((1, 0, 0, 0)) == pytest.approx(-math.pi / 2)
    yaw = .4
    assert control_heading_wxyz((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))) == pytest.approx(yaw - math.pi / 2)
    # 同时包含倾斜的单位四元数，直接按旋转后的局部−Y求预期方向。
    q = (.858795871, .426859667, .063841179, .275173511)
    w, x, y, z = q
    length_squared = sum(value * value for value in q)
    expected = math.atan2(-(w*w - x*x + y*y - z*z), 2 * (w*z - x*y))
    assert length_squared == pytest.approx(1, abs=.02)
    assert control_heading_wxyz(q) == pytest.approx(expected)


@pytest.mark.parametrize("values", [(float("nan"), 0, .02), (0, float("inf"), .02), (0, 0, 0)])
def test_invalid_heading_input_fails(values):
    with pytest.raises(ValueError):
        HeadingController().update(*values)
