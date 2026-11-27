import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from policy_switching.contracts import RECOVERY_RUN, ROOT, digest
from policy_switching.observations import Histories, frames
from policy_switching.policies import COMMON_PHYSICS_SHA256, COMMON_WALKING_FILES, FILES, PolicyPair, verify_identity
from policy_switching.runner import arguments


VIDEO = ROOT / "policy_switching/artifacts/common_walking_nonwheel60_4096_1000_video_20261123_c"


@pytest.fixture(scope="module")
def policies():
    return PolicyPair(), PolicyPair(walking_profile="common_nonwheel60")


@pytest.fixture(scope="module")
def real_walking():
    path = VIDEO / "trajectory.npz"
    assert digest(path) == "a57841082757b6c0eea57d6cd21da10ee6cfe138f3430f81d7aae1622a3f49f6"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    metadata = json.loads((VIDEO / "physics/physical_readback_00000000.json").read_text(encoding="utf-8"))
    assert len(arrays["action"]) == 1201
    return arrays, tuple(metadata["parameters"]["joint_names"])


def _snapshot(arrays, names, index):
    return SimpleNamespace(frame_id=index, joint_names=names,
        root_link_pose_w=arrays["root_link_state_w"][index, :, :7],
        root_angular_velocity_w=arrays["root_link_state_w"][index, :, 10:13],
        joint_position=arrays["joint_position_rad"][index],
        joint_velocity=arrays["joint_velocity_rad_s"][index],
        previous_action=arrays["action"][index])


def test_default_policy_preserves_training_source(policies):
    source, common = policies
    expected = verify_identity()
    assert source.walking_profile == "source"
    assert {name: source.identity[name] for name in expected} == expected
    assert str(FILES["walking"][0]) == source.identity["walking"]["path"]
    assert common.identity["walking_profile"] == "common_nonwheel60"
    assert common.identity["walking"]["sha256"] == COMMON_WALKING_FILES["walking"][1]
    assert common.identity["walking_checkpoint"]["sha256"] == COMMON_WALKING_FILES["walking_checkpoint"][1]
    assert common.identity["walking_deployment"]["sha256"] == COMMON_WALKING_FILES["walking_deployment"][1]
    assert common.identity["recovery"] == expected["recovery"]
    assert common.identity["walking_contract"]["completed_updates"] == 1000
    assert common.identity["walking_contract"]["world_model"] is False
    assert all(not parameter.requires_grad for model in (common.recovery, common.walking) for parameter in model.parameters())


def test_cli_selects_current_model_with_explicit_source_option():
    parser = arguments()
    assert parser.parse_args(["--output", "policy_switching/artifacts/argument_validation"]).walking_profile == "common_nonwheel60"
    assert parser.parse_args(["--output", "policy_switching/artifacts/argument_validation", "--walking-profile", "source"]).walking_profile == "source"
    with pytest.raises(ValueError, match="未知行走策略配置"):
        PolicyPair(walking_profile="unknown")


def test_full_training_checkpoint_matches_deployment_in_training_runtime():
    deployment = json.loads(COMMON_WALKING_FILES["walking_deployment"][0].read_text(encoding="utf-8"))
    payload = torch.load(COMMON_WALKING_FILES["walking_checkpoint"][0], map_location="cpu", weights_only=False)
    assert payload["schema_version"] == "common_walking_checkpoint_v1"
    assert payload["protocol"] == "common_walking_v1"
    assert payload["counters"]["completed_updates"] == 1000
    assert payload["counters"]["control_steps"] == 24000
    assert payload["pending_rollout_steps"] == 0
    assert payload["world_model"] is False
    assert payload["replay_saved"] is False
    assert payload["metadata"] == deployment["training_metadata"]
    assert payload["config"] == deployment["training_config"]
    assert payload["physics_identity_sha256"] == COMMON_PHYSICS_SHA256


def test_current_model_matches_real_recorded_actions(policies, real_walking):
    source, common = policies
    arrays, _ = real_walking
    inputs = torch.from_numpy(arrays["actor_input_history"][1:, 0].copy())
    expected = arrays["action"][1:, 0]
    with torch.inference_mode():
        current = common.walking(inputs).numpy()
        historical = source.walking(inputs).numpy()
    np.testing.assert_allclose(current, expected, atol=3e-6, rtol=0)
    assert float(np.sqrt(np.mean((historical - expected) ** 2))) > .5
    with np.load(RECOVERY_RUN / "video_1400_final/transitions.npz", allow_pickle=False) as recording:
        recovery_input = torch.from_numpy(recording["policy_observation"][:8].reshape(-1, 110).copy())
    with torch.inference_mode():
        torch.testing.assert_close(source.recovery(recovery_input), common.recovery(recovery_input), atol=0, rtol=0)


def test_current_recorded_frames_and_history_match_switch_interface(real_walking):
    arrays, names = real_walking
    histories = Histories()
    for index in range(1200):
        snapshot = _snapshot(arrays, names, index)
        command = arrays["command"][index + 1]
        _, frame = frames(snapshot, command)
        expected = arrays["actor_input_history"][index + 1]
        np.testing.assert_allclose(frame, expected[:, -25:], atol=2e-6, rtol=0)
        inputs = histories.observe(snapshot, command)
        np.testing.assert_allclose(inputs.walking, expected, atol=2e-6, rtol=0)
        assert histories.observe(snapshot, command) is inputs
