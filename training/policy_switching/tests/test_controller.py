from dataclasses import fields, replace
import json

import numpy as np
import pytest

from policy_switching.contracts import DT, ROOT, PhysicalSnapshot
from policy_switching.controller import ControlDecision, Controller, Phase, measurements
from policy_switching.observations import PolicyInputs
from policy_switching.policies import PolicyPair


RECORDING = ROOT / "policy_switching/artifacts/isaac_all_8"
ARRAY_FIELDS = tuple(entry.name for entry in fields(PhysicalSnapshot)
                     if entry.name not in ("frame_id", "physics_step", "time_s", "joint_names", "body_names"))


@pytest.fixture(scope="module")
def recorded():
    with np.load(RECORDING / "transitions.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    initial = json.loads((RECORDING / "initial_state.json").read_text(encoding="utf-8"))
    assert len(arrays["ready"]) >= 212
    return arrays, initial


def _snapshot(recorded, index, environments=(1,)):
    arrays, initial = recorded
    ids = list(environments)
    values = {name: arrays[name][index, ids].copy() for name in ARRAY_FIELDS}
    return PhysicalSnapshot(frame_id=index + 1, physics_step=arrays["physics_step"][index, ids].copy(),
        time_s=arrays["time_s"][index, ids].copy(), joint_names=tuple(initial["joint_names"]),
        body_names=tuple(initial["body_names"]), **values)


def _initial(recorded, environments=(1,)):
    _, initial = recorded
    ids = list(environments)
    values = {name: np.asarray(initial[name])[ids] for name in ARRAY_FIELDS}
    count = len(initial["root_link_pose_w"])
    physics_steps = np.broadcast_to(np.asarray(initial["physics_step"]), (count,))
    times = np.broadcast_to(np.asarray(initial["time_s"]), (count,))
    return PhysicalSnapshot(frame_id=0, physics_step=physics_steps[ids], time_s=times[ids],
        joint_names=tuple(initial["joint_names"]), body_names=tuple(initial["body_names"]), **values)


def _recorded_decision(recorded, index, controller, environments=(1,)):
    arrays, _ = recorded
    ids = list(environments)
    return ControlDecision(index, controller.phase.copy(), arrays["recovery_action"][index, ids].copy(),
        arrays["walking_action"][index, ids].copy(), arrays["action"][index, ids].copy(),
        arrays["transfer_weight"][index, ids].copy(), arrays["command"][index, ids].copy())


def _boundary_step(controller, sample, frame_id=0, duration=DT, reasons=None):
    # 以下仅重编真实快照的时钟以检查数学边界；重复快照不构成真实连续轨迹或物理成功证明。
    before = replace(sample, frame_id=frame_id, physics_step=frame_id * 4, time_s=frame_id * DT)
    after = replace(sample, frame_id=frame_id + 1, physics_step=frame_id * 4 + round(duration / .005),
                    time_s=frame_id * DT + duration)
    action = sample.previous_action.copy()
    decision = ControlDecision(frame_id, controller.phase.copy(), action.copy(), action.copy(),
                               action, np.zeros(len(action)), np.tile([0., 0., .2], (len(action), 1)))
    return controller.commit(before, decision, after,
                             {"failure_reasons": reasons if reasons is not None else [""] * len(action)})


@pytest.fixture(scope="module")
def real_samples(recorded):
    arrays, _ = recorded
    ready_index, ready_env = np.argwhere(arrays["ready"])[0]
    outside = ((arrays["height"] < .12) | (arrays["height"] > .32)
               | (arrays["tilt"] > np.deg2rad(20.)))
    outside_index, outside_env = np.argwhere(outside)[0]
    fallen_index, fallen_env = np.argwhere((arrays["height"] < .1)
                                          | (arrays["tilt"] > np.deg2rad(45.)))[0]
    result = {"ready": _snapshot(recorded, int(ready_index), (int(ready_env),)),
              "outside": _snapshot(recorded, int(outside_index), (int(outside_env),)),
              "fallen": _snapshot(recorded, int(fallen_index), (int(fallen_env),))}
    assert measurements(result["ready"])["ready"][0]
    assert not measurements(result["outside"])["ready"][0]
    assert (measurements(result["fallen"])["height"][0] < .1
            or measurements(result["fallen"])["tilt"][0] > np.deg2rad(45.))
    return result


def test_real_continuous_recording_confirms_50_25_100_counts(recorded):
    arrays, _ = recorded
    controller = Controller(None, 1)
    before = _initial(recorded)
    recovery_hold = standing_hold = 0
    transitions = []
    for index in range(212):
        assert controller.phase[0] == arrays["phase"][index, 1]
        old = Phase(controller.phase[0])
        after = _snapshot(recorded, index)
        ready = bool(measurements(after)["ready"][0])
        if old == Phase.RECOVERY:
            recovery_hold = recovery_hold + 1 if ready else 0
        elif old == Phase.WALK_STAND:
            standing_hold = standing_hold + 1 if ready else 0
        result = controller.commit(before, _recorded_decision(recorded, index, controller),
                                   after, {"failure_reasons": [""]})
        assert controller.phase[0] == arrays["phase_after"][index, 1]
        if result["events"]:
            event = result["events"][0]
            transitions.append((event["frame_id"], event["from"], event["to"], event["phase_steps"]))
            if event["to"] == "TRANSFER":
                assert recovery_hold == 50
                assert controller.hold[0] == 0
            elif event["to"] == "WALK_STAND":
                assert event["phase_steps"] == 25
                assert controller.hold[0] == 0
            elif event["to"] == "WALK":
                assert standing_hold == 100
        before = after
    assert transitions == [(87, "RECOVERY", "TRANSFER", 87),
                           (112, "TRANSFER", "WALK_STAND", 25),
                           (212, "WALK_STAND", "WALK", 100)]


def test_transfer_weights_use_frozen_policies_and_recorded_inputs(recorded):
    arrays, _ = recorded
    controller = Controller(PolicyPair(), 1)
    controller.phase[:] = Phase.TRANSFER
    for age in range(25):
        index = 87 + age
        controller.age[:] = age
        inputs = PolicyInputs(index, arrays["recovery_input"][index, [1]],
                              arrays["walking_input"][index, [1]], arrays["command"][index, [1]])
        decision = controller.act(inputs)
        weight = (age + 1) / 25.
        np.testing.assert_array_equal(decision.weight, [weight])
        np.testing.assert_allclose(decision.action,
            (1. - weight) * decision.recovery.astype(np.float64)
            + weight * decision.walking.astype(np.float64), atol=0, rtol=0)
    np.testing.assert_array_equal(decision.action, decision.walking)


def test_recovery_400_deadline_has_priority_over_50th_ready_frame(real_samples):
    controller = Controller(None, 1)
    controller.age[:] = 399
    controller.hold[:] = 49
    result = _boundary_step(controller, real_samples["ready"])
    assert controller.phase[0] == Phase.FAILED
    assert result["events"][0]["reason"] == "recovery_timeout"
    assert result["events"][0]["phase_steps"] == 400


@pytest.mark.parametrize("hold,expected", [(99, Phase.WALK), (98, Phase.FAILED)])
def test_standing_100th_confirmation_at_250_deadline(real_samples, hold, expected):
    controller = Controller(None, 1)
    controller.phase[:] = Phase.WALK_STAND
    controller.age[:] = 249
    controller.hold[:] = hold
    result = _boundary_step(controller, real_samples["ready"])
    assert controller.phase[0] == expected
    assert result["events"][0]["reason"] == ("" if expected == Phase.WALK else "walking_stand_timeout")


@pytest.mark.parametrize("phase", [Phase.RECOVERY, Phase.TRANSFER, Phase.WALK_STAND, Phase.WALK, Phase.DONE])
def test_substep_fault_precedes_success_deadline_and_partial_period(real_samples, phase):
    controller = Controller(None, 1)
    controller.phase[:] = phase
    controller.age[:] = 399 if phase == Phase.RECOVERY else 24 if phase == Phase.TRANSFER else 249
    controller.hold[:] = 99 if phase == Phase.WALK_STAND else 49
    result = _boundary_step(controller, real_samples["ready"], duration=.005, reasons=["loop_error"])
    assert controller.phase[0] == Phase.FAILED
    assert result["events"][0]["reason"] == "loop_error"


def test_partial_period_without_physics_fault_is_rejected(real_samples):
    with pytest.raises(ValueError, match="20ms"):
        _boundary_step(Controller(None, 1), real_samples["ready"], duration=.005)


def test_partial_batch_fault_locks_peer_before_full_period_check(recorded):
    arrays, _ = recorded
    index = int(np.flatnonzero(arrays["ready"][:, 1] & arrays["ready"][:, 2])[0])
    sample = _snapshot(recorded, index, (1, 2))
    assert measurements(sample)["ready"].all()
    controller = Controller(None, 2)
    controller.hold[:] = 49
    result = _boundary_step(controller, sample, duration=.005, reasons=["motor_effort_limit", ""])
    np.testing.assert_array_equal(controller.phase, [Phase.FAILED, Phase.FAILED])
    assert result["failure_reasons"] == ["motor_effort_limit", "peer_physics_failure"]


def test_bad_posture_counter_remains_continuous_across_transfer_boundary(real_samples):
    controller = Controller(None, 1)
    controller.phase[:] = Phase.TRANSFER
    controller.age[:] = 24
    controller.bad[:] = 8
    first = _boundary_step(controller, real_samples["outside"])
    assert first["events"][0]["to"] == "WALK_STAND"
    assert controller.bad[0] == 9
    assert controller.hold[0] == 0
    second = _boundary_step(controller, real_samples["outside"], frame_id=1)
    assert controller.phase[0] == Phase.FAILED
    assert second["events"][0]["reason"] == "handoff_posture_lost"


def test_valid_posture_breaks_bad_posture_streak(real_samples):
    controller = Controller(None, 1)
    controller.phase[:] = Phase.WALK_STAND
    controller.bad[:] = 9
    result = _boundary_step(controller, real_samples["ready"])
    assert result["events"] == []
    assert controller.bad[0] == 0
    assert controller.hold[0] == 1


@pytest.mark.parametrize("phase", [Phase.WALK, Phase.DONE])
def test_10th_fallen_frame_overrides_walk_completion_or_done(real_samples, phase):
    controller = Controller(None, 1)
    controller.phase[:] = phase
    controller.age[:] = 999
    controller.bad[:] = 9
    result = _boundary_step(controller, real_samples["fallen"])
    assert controller.phase[0] == Phase.FAILED
    assert result["events"][0]["reason"] == "walking_fall"


def test_done_remains_subject_to_posture_monitoring(real_samples):
    controller = Controller(None, 1)
    controller.phase[:] = Phase.DONE
    result = _boundary_step(controller, real_samples["ready"])
    assert result["events"] == []
    assert controller.phase[0] == Phase.DONE
    assert controller.bad[0] == 0
    for frame in range(1, 11):
        result = _boundary_step(controller, real_samples["fallen"], frame_id=frame)
        assert controller.phase[0] == (Phase.DONE if frame < 10 else Phase.FAILED)
    assert result["events"][0]["reason"] == "walking_fall"
