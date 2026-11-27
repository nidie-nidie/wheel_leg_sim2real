import json

import numpy as np
import pytest

from policy_switching.contracts import DT, ROOT, SCHEDULE
from policy_switching.controller import Phase
from policy_switching.runner import walking_checks


RECORDING = ROOT / "policy_switching/artifacts/isaac_selected_continuous_verified"


@pytest.fixture(scope="module")
def real_recording():
    names = ("phase", "root_com_position_w", "root_link_pose_w", "origin_w", "wheel_support",
             "nonwheel_support_n", "xy_speed", "total_mass_kg", "root_com_velocity_w", "contact_force_w")
    with np.load(RECORDING / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in names}
    initial = json.loads((RECORDING / "initial_state.json").read_text(encoding="utf-8"))
    wheels = [initial["body_names"].index(name) for name in ("jwheel_left", "jwheel_right")]
    return arrays, wheels


@pytest.mark.parametrize("environment", range(3))
def test_real_chassis_supported_height_segment_is_rejected(real_recording, environment):
    arrays, _ = real_recording
    result = walking_checks(arrays, 3)[environment]
    segment = result["segments"][-1]
    rows = np.flatnonzero(arrays["phase"][:, environment] == Phase.WALK)[950:1000]

    assert segment["steady_height_error_m"] <= .02
    assert not arrays["wheel_support"][rows, environment].any()
    assert arrays["nonwheel_support_n"][rows, environment].mean() > 90
    assert segment["passed"] is False


@pytest.mark.parametrize("environment", range(3))
def test_acceptance_metrics_match_real_contact_and_velocity_readback(real_recording, environment):
    arrays, wheels = real_recording
    result = walking_checks(arrays, 3)[environment]
    walk_rows = np.flatnonzero(arrays["phase"][:, environment] == Phase.WALK)
    start = 0
    for segment, (end_seconds, command) in zip(result["segments"], SCHEDULE):
        end = round(end_seconds / DT)
        rows = walk_rows[start + (end - start) // 2:end]
        upward = np.maximum(arrays["contact_force_w"][rows, environment, :, 2], 0)
        supported = (upward[:, wheels] >= 1).all(axis=1)
        nonwheel = upward.sum(axis=1) - upward[:, wheels].sum(axis=1)
        fraction = nonwheel / (arrays["total_mass_kg"][rows, environment] * 9.81)
        stopped = command[0] == 0 and command[1] == 0
        velocity = arrays["root_com_velocity_w"][rows, environment, :2]
        speed_rms = float(np.sqrt(np.mean(np.sum(velocity ** 2, axis=1)))) if stopped else None

        assert segment["both_wheels_support_fraction"] == pytest.approx(float(supported.mean()))
        assert segment["nonwheel_weight_fraction_mean"] == pytest.approx(float(fraction.mean()))
        if stopped:
            assert segment["stopped_xy_speed_rms_m_s"] == pytest.approx(speed_rms)
        else:
            assert segment["stopped_xy_speed_rms_m_s"] is None
        assert segment["wheel_support_passed"] == bool(supported.mean() >= .95)
        assert segment["nonwheel_support_passed"] == bool(fraction.mean() <= .05)
        assert segment["stopped_speed_passed"] == bool(not stopped or speed_rms <= .1)
        assert segment["passed"] == all(segment[name] for name in (
            "direction_passed", "turning_passed", "height_passed", "wheel_support_passed",
            "nonwheel_support_passed", "stopped_speed_passed"))
        start = end
    assert result["passed"] == all(segment["passed"] for segment in result["segments"])
