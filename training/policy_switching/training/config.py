import json
import hashlib
import os
import sys
from pathlib import Path

from policy_switching.contracts import ROOT
from .sources import WORKSPACE_PROFILE, source_profile, training_source_identity, validate_source_config


PPO = {
    "num_learning_epochs": 5, "num_mini_batches": 8,
    "learning_rate": .001, "clip_param": .2, "gamma": .99, "lam": .95,
    "entropy_coef": .01, "value_loss_coef": 1., "max_grad_norm": 1.,
    "desired_kl": .01,
}


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    from .mit_gate import validate_control_selection

    validate_control_selection(config)
    config.setdefault("motor_transmission", "none")
    if config["motor_transmission"] not in ("none", "chassis_mapped_ideal", "chassis_mapped_legacy_pace", "chassis_mit_velocity"):
        raise ValueError("未知传动模式")
    if config["motor_transmission"] != "none":
        gate_path = config.get("mapped_gate")
        if not gate_path:
            raise ValueError("mapped正式训练必须提供已通过的物理门禁报告")
        gate_path = Path(gate_path)
        if not gate_path.is_absolute():
            gate_path = ROOT / gate_path
        if not gate_path.is_file():
            raise ValueError("mapped物理门禁报告不存在")
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        is_mit = config["motor_transmission"] == "chassis_mit_velocity"
        if is_mit:
            from .mit_gate import validate_mit_gate

            validate_mit_gate(config, gate, "walking")
        if not is_mit and (gate.get("schema_version") != "MappedEnvironmentPreflightV1"
                or gate.get("accepted") is not True
                or gate.get("motor_transmission") != config["motor_transmission"]
                or gate.get("finite") is not True
                or float(gate.get("maximum_virtual_work_residual_w", float("inf"))) > 1e-3
                or float(gate.get("maximum_loop_error_m", float("inf"))) > .005
                or int(gate.get("control_steps", 0)) < 20):
            raise ValueError("mapped物理门禁报告未通过或与配置传动模式不一致")
        expected_gate_sha = config.get("mapped_gate_sha256")
        if expected_gate_sha and hashlib.sha256(gate_path.read_bytes()).hexdigest() != expected_gate_sha:
            raise ValueError("mapped物理门禁文件摘要与配置不一致")
        expected_geometry_sha = config.get("mapped_geometry_sha256")
        actual_geometry_sha = gate.get("metadata", {}).get("transmission_geometry", {}).get("model_sha256")
        if not is_mit and expected_geometry_sha and actual_geometry_sha != expected_geometry_sha:
            raise ValueError("mapped门禁几何摘要与配置不一致")
        if not is_mit and source_profile(config) == WORKSPACE_PROFILE:
            metadata = gate.get("metadata", {})
            if (metadata.get("source", {}).get("policies") != training_source_identity(config)
                    or metadata.get("pace_contract", {}).get("model_sha256") != config.get("pace_model_sha256")
                    or metadata.get("mapped_response_profile", "legacy") != config.get("mapped_response_profile", "legacy")
                    or gate.get("physical_failure_terminations") != 0):
                raise ValueError("mapped物理门禁必须使用当前工作区源码和指定新PACE模型")
    if config["protocol"] != "common_walking_v1":
        raise ValueError("训练通信版本不匹配")
    if config["num_envs"] < 8 or config["num_envs"] % 8:
        raise ValueError("环境数量必须为至少8个且可被8整除")
    if config["rollout_steps"] != 24 or config["episode_steps"] != 500 or config["warmup_steps"] != 100:
        raise ValueError("行走采样和回合时序与设计不符")
    if config["ppo"] != PPO or config["init_noise_std"] != 1.:
        raise ValueError("PPO参数必须采用已审查的原行走配置")
    if config["train_world_model"] or config["updates"] <= 0:
        raise ValueError("本次为纯真实PPO训练，更新次数必须为正数")
    if not config["endpoint"].startswith("tcp://127.0.0.1:"):
        raise ValueError("物理服务仅允许监听本机")
    if config["checkpoint_interval_updates"] <= 0 or config["timeout_ms"] <= 0:
        raise ValueError("保存间隔和通信期限必须为正数")
    validate_source_config(config)
    return config


def runtime_paths():
    from university_reproduction.paths import runtime_path

    return {role: runtime_path(role) for role in ("physics", "learner")}
