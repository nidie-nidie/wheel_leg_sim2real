import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from tensordict import TensorDict

from policy_switching.contracts import FROZEN, write_json
from .config import runtime_paths
from .sources import (FROZEN_PROFILE, WORKSPACE_PROFILE, load_training_physics_source,
                      source_profile, training_source_identity, use_training_sources)


def main():
    parser = argparse.ArgumentParser(description="CPU检查行走源码选择、PACE实际消费与新网络初始化")
    parser.add_argument("--profile", choices=(WORKSPACE_PROFILE, FROZEN_PROFILE), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    name = ("common_walking_mapped_pace_4096_1000_20261124.json" if args.profile == WORKSPACE_PROFILE
            else "common_walking_mapped_4096_1000_20261123.json")
    config = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    if source_profile(config) != args.profile:
        raise ValueError("验证配置选择了其他源码")
    use_training_sources(config)
    from .learner import initialize_policy, policy_dependencies
    from .reward_commands import dependency_identity, reward_contract
    from .mapped_control import DEFAULT_GEOMETRY, TorchMappedController, TorchTransmissionGeometry
    from supermimic_isaac import pace_response
    import importlib
    if config.get("mapped_response_profile", "legacy") == "actual_motor_proxy_20261124":
        pace_response = importlib.import_module("supermimic_isaac.actual_motor_response")

    identity = training_source_identity(config)
    policy, history, initialization = initialize_policy(torch.device("cpu"), fresh=True, config=config)
    with torch.no_grad():
        action = policy(TensorDict({"history": history.reshape(-1, 5, 25)}, batch_size=[len(history)]))
    if (action.shape != (64, 6) or not torch.isfinite(action).all()
            or initialization["loaded_parameter_tensors"] != 0
            or initialization["source_identity"] != identity):
        raise ValueError("新Actor初始化或来源身份无效")
    dependencies = policy_dependencies(config)
    modules = (dependencies.policy, dependencies.ppo, dependencies.cenet, pace_response)
    paths = {module.__name__: str(Path(module.__file__).resolve()) for module in modules}
    if args.profile == WORKSPACE_PROFILE:
        if any(Path(path).is_relative_to(FROZEN) for path in paths.values()):
            raise ValueError("新配置加载了旧冻结模块")
        original, physics_identity = load_training_physics_source(config)
        if original["motor_transmission"] != "none" or original["initialization"] != {"mode": "fresh", "source_updates": 0}:
            raise ValueError("内部环境施力职责或初始化声明不符")
        if "policy_switching.backends.isaac" in sys.modules:
            raise ValueError("新训练不应导入旧检查点录制帮助入口")
        pose = json.loads(Path(original["pose_path"]).read_text(encoding="utf-8"))
        q = torch.tensor([pose["joint_positions"]], dtype=torch.float32)
        geometry = TorchTransmissionGeometry(DEFAULT_GEOMETRY, device="cpu")
        controller = TorchMappedController(geometry, torch.tensor([[120., 120., 120., 120., 0., 0.]]),
            torch.tensor([[4., 4., 4., 4., .6, .6]]), torch.tensor([[18., 18., 18., 18., 2.42, 2.42]]), "cpu",
            response_profile=config.get("mapped_response_profile", "legacy"))
        controller.prime(q, pose["joint_names"])
        effort = controller.compute(torch.zeros((1, 6)), q, torch.zeros_like(q), pose["joint_names"])
        if not torch.isfinite(effort).all() or pace_response.MODEL_SHA256 != config["pace_model_sha256"]:
            raise ValueError("实际映射控制器未使用指定的新PACE模型")
        mapped = {"motor_effort_nm": effort.tolist(), "steps": controller.steps,
                  "response_model_sha256": pace_response.MODEL_SHA256}
    else:
        if any(not Path(path).is_relative_to(FROZEN) for path in paths.values()):
            raise ValueError("旧配置源码来源发生变化")
        physics_identity, mapped = None, None
    other = {"source_profile": FROZEN_PROFILE if args.profile == WORKSPACE_PROFILE else WORKSPACE_PROFILE}
    rejected_mixing = False
    try:
        use_training_sources(other)
    except ValueError:
        rejected_mixing = True
    if not rejected_mixing:
        raise ValueError("同进程混合源码没有被拒绝")
    report = {"passed": True, "source_profile": args.profile, "isaac_started": False,
              "module_paths": paths, "pace_contract": (pace_response.actual_motor_response_contract()
                  if config.get("mapped_response_profile", "legacy") == "actual_motor_proxy_20261124"
                  else pace_response.pace_contract()),
              "source_identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
              "source_file_count": len(identity.get("source_files_sha256", {})),
              "physics_source": physics_identity, "mapped_control_cpu": mapped,
              "fresh_parameter_tensors_loaded": initialization["loaded_parameter_tensors"],
              "action_shape": list(action.shape), "mixed_sources_rejected": rejected_mixing,
              "walking_dependencies": dependency_identity(), "reward_schema": reward_contract("serial_position.v1")["schema"],
              "runtime_paths": {key: str(path) for key, path in runtime_paths().items()}}
    write_json(args.output.resolve(), report)
    print(json.dumps({key: report[key] for key in ("passed", "source_profile", "source_file_count",
                      "fresh_parameter_tensors_loaded", "action_shape", "mixed_sources_rejected")}), flush=True)


if __name__ == "__main__":
    main()
