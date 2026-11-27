from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from .contracts import RECOVERY_RUN, REFERENCE, ROOT, WALKING_RUN, digest


FILES = {
    "recovery": (RECOVERY_RUN / "training/model_1400.pt", "d17e5f55c4a4658acde1fd348d0d6c60b7ebb7683ab2b07bb512244f4dbb6e9d"),
    "walking_checkpoint": (WALKING_RUN / "checkpoints/final.pt", "44d3a5d84c25e5b7f48c6b88945f8a56ec7394c6b7dd6ee0cf0e0ec55402a24f"),
    "walking": (WALKING_RUN / "export_final/actor.ts", "c061c3ddb0a0b83d72b1325a64f7f2fa2ddaea10671646d6c7af0b62b6f5bbc1"),
}

WALKING_PROFILES = ("source", "common_nonwheel60")
COMMON_WALKING_RUN = ROOT / "policy_switching/artifacts/common_walking_nonwheel60_4096_1000_20261122_a"
COMMON_WALKING_FILES = {
    "walking_checkpoint": (COMMON_WALKING_RUN / "checkpoints/final.pt", "cfdd38f663c79c6aa6946f9ba1ef1652abef55b303585b00e37dad25796e6340"),
    "walking": (COMMON_WALKING_RUN / "export_final_verified2/actor.ts", "271753c1364ae7ab26ce8b8abd5f8671926ccc6cf0d23601ecac46eae87d4691"),
    "walking_deployment": (COMMON_WALKING_RUN / "export_final_verified2/deployment.json", "7576028450c7f0ab02f90870089f2f9e222f4907440e0dacafbd86853b095521"),
    "walking_training_readback": (COMMON_WALKING_RUN / "physical_readback_00024000.json", "410a6fe4218e9cf7ee90fe9b8956f439ecb64e1cbd0dad0e91d4baa45980cf5e"),
    "walking_training_audit": (COMMON_WALKING_RUN / "physical_audit_update_001000.json", "53a4687699f61502db67e7a2f53f91cfbfd1f50f2802bd8ebb798b65fea7bb8d"),
}
COMMON_PHYSICS_SHA256 = "2d7bcac2ec08894dae2f3e57c3817563a33f1e79dbc4d7f50daf96b61f9ffbe6"


def verify_identity():
    result = {}
    for name, (path, expected) in FILES.items():
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"固定策略SHA256不同：{path}")
        result[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}
    manifest = RECOVERY_RUN / "deployment_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for row in data["files"]:
        path = (RECOVERY_RUN / row["path"]).resolve()
        if (not path.is_relative_to(RECOVERY_RUN) or path.stat().st_size != row["bytes"]
                or digest(path) != row["sha256"].lower()):
            raise ValueError(f"冻结训练依赖不同：{path}")
    result["dependency_manifest"] = {"path": str(manifest), "sha256": digest(manifest), "verified_files": len(data["files"])}
    return result


def verify_common_walking(source_identity):
    result = {}
    for name, (path, expected) in COMMON_WALKING_FILES.items():
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"共同物理行走文件SHA256不同：{path}")
        result[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": actual}
    deployment = json.loads(COMMON_WALKING_FILES["walking_deployment"][0].read_text(encoding="utf-8"))
    expected_fields = {"schema_version": "CommonWalkingCheckpointExportV1", "completed_updates": 1000,
        "input_shape": ["N", 125], "output_shape": ["N", 6], "loaded_parameter_tensors": 20,
        "action_processing": "unclipped_deterministic_mean", "world_model": False,
        "physics_identity_sha256": COMMON_PHYSICS_SHA256}
    if any(deployment[key] != value for key, value in expected_fields.items()):
        raise ValueError("共同物理行走部署维度、更新次数或动作契约不同")
    for name, prefix in (("walking", "actor"), ("walking_checkpoint", "checkpoint")):
        path_key = "actor_path" if prefix == "actor" else "checkpoint"
        if (Path(deployment[path_key]).resolve() != COMMON_WALKING_FILES[name][0]
                or deployment[f"{prefix}_sha256"] != result[name]["sha256"]
                or deployment[f"{prefix}_bytes"] != result[name]["bytes"]):
            raise ValueError("共同物理行走部署路径、大小或SHA256不同")
    for name, path_key, hash_key in (
            ("walking_training_readback", "physical_readback", "physical_readback_file_sha256"),
            ("walking_training_audit", "physical_audit", "physical_audit_sha256")):
        if (Path(deployment[path_key]).resolve() != COMMON_WALKING_FILES[name][0]
                or deployment[hash_key] != result[name]["sha256"]):
            raise ValueError("共同物理行走训练物理来源不同")
    metadata = deployment["training_metadata"]
    expected_metadata = {"protocol": "common_walking_v1", "num_envs": 4096, "dt": .02,
        "physics_dt": .005, "decimation": 4, "frame_dim": 25, "velocity_target_dim": 3,
        "action_dim": 6, "train_world_model": False, "observation_noise": False,
        "parameters_sha256": COMMON_PHYSICS_SHA256}
    if (any(metadata[key] != value for key, value in expected_metadata.items())
            or metadata["reference"] != REFERENCE.tolist()
            or metadata["source"]["policies"] != source_identity
            or metadata["reward_contract"]["raw_action_history"] != "unclipped_policy_sample"
            or metadata["reward_contract"]["nonwheel_support_penalty"]["weight_per_second"] != 60.):
        raise ValueError("共同物理行走训练观测、参考角或原始动作约定不同")
    audit = json.loads(COMMON_WALKING_FILES["walking_training_audit"][0].read_text(encoding="utf-8"))
    readback = json.loads(COMMON_WALKING_FILES["walking_training_readback"][0].read_text(encoding="utf-8"))
    if (audit["parameters_unchanged"] is not True or audit["control_steps"] != 24000
            or audit["physics_steps"] != 96000 or audit["parameters_sha256"] != COMMON_PHYSICS_SHA256
            or Path(audit["readback_path"]).resolve() != COMMON_WALKING_FILES["walking_training_readback"][0]
            or readback["parameters_sha256"] != COMMON_PHYSICS_SHA256):
        raise ValueError("共同物理行走训练物理读回与审计不同")
    result["walking_contract"] = {**expected_fields, "reference": metadata["reference"],
        "frame_dim": metadata["frame_dim"], "history_frames": 5, "control_frame": "ControlFrameV1",
        "raw_action_history": metadata["reward_contract"]["raw_action_history"],
        "physics_scope": "training_distribution_identity_actual_switch_parameters_from_recovery"}
    return result


class PolicyPair:
    def __init__(self, device="cpu", walking_profile="source"):
        if walking_profile not in WALKING_PROFILES:
            raise ValueError(f"未知行走策略配置：{walking_profile}")
        self.identity = verify_identity()
        if walking_profile == "common_nonwheel60":
            self.identity.update(verify_common_walking(self.identity))
        self.identity["walking_profile"] = walking_profile
        self.walking_profile = walking_profile
        self.device = torch.device(device)
        payload = torch.load(FILES["recovery"][0], map_location="cpu", weights_only=False)
        if (payload["schema_version"] != "MultiPoseRecoveryCheckpointV2" or payload["completed_updates"] != 1400
                or payload["identity"]["world_model"] is not False
                or payload["identity"]["deployment_manifest_sha256"].lower() != self.identity["dependency_manifest"]["sha256"]):
            raise ValueError("恢复策略身份不符")
        self.recovery = nn.Sequential(nn.Linear(110, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                      nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 6))
        state = payload["model_state_dict"]
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise ValueError("恢复权重包含非有限值")
        self.recovery.load_state_dict({name.removeprefix("actor."): value for name, value in state.items() if name.startswith("actor.")}, strict=True)
        self.walking = torch.jit.load(self.identity["walking"]["path"], map_location=self.device)
        for model in (self.recovery, self.walking):
            model.to(self.device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            if not all(torch.isfinite(value).all() for value in model.parameters()):
                raise ValueError("推理参数包含非有限值")

    @torch.inference_mode()
    def act(self, recovery_input, walking_input):
        values = []
        for model, obs, dimension in ((self.recovery, recovery_input, 110), (self.walking, walking_input, 125)):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            if obs.ndim != 2 or obs.shape[-1] != dimension or not torch.isfinite(obs).all():
                raise ValueError("策略历史输入形状或数值无效")
            output = model(obs)
            if output.shape != (len(obs), 6) or not torch.isfinite(output).all():
                raise ValueError("策略输出必须为有限六维动作")
            values.append(output.cpu().numpy().copy())
        return tuple(values)
