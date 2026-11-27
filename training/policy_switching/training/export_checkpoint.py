import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from policy_switching.contracts import digest, write_json
from .learner import (SCHEMA, PROTOCOL, RESUME_SEMANTICS, SEED_TRAJECTORY,
                      PolicyDeviceContext, DeploymentActor, DreamWaQPolicyAdapter,
                      require_finite)


def main():
    parser = argparse.ArgumentParser(description="导出共同物理行走检查点的确定性Actor")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
    sidecar = json.loads(checkpoint.with_suffix(".sha256.json").read_text(encoding="utf-8"))
    source_sha = digest(checkpoint)
    if sidecar != {"file": checkpoint.name, "bytes": checkpoint.stat().st_size, "sha256": source_sha}:
        raise ValueError("检查点实际大小或SHA256与存档记录不同")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (payload["schema_version"] != SCHEMA or payload["protocol"] != PROTOCOL
            or payload["resume_semantics"] != RESUME_SEMANTICS
            or payload["pending_rollout_steps"] != 0 or payload["world_model"]
            or payload["replay_saved"] or payload["counters"]["completed_updates"] != args.update):
        raise ValueError("检查点版本、更新计数或纯真实PPO身份不同")
    implementation = payload["metadata"]["source"]["implementation"].values()
    dependencies = payload["metadata"]["source"]["walking_dependencies"]["files"]
    for record in (*implementation, *dependencies):
        if digest(record["path"]) != record["sha256"]:
            raise ValueError(f"训练来源已改变：{record['path']}")
    source_files = payload["sources"]
    if digest(Path(__file__).with_name("learner.py")) != source_files["learner_entry_sha256"]:
        raise ValueError("学习器来源与检查点不同")
    if digest(Path(__file__).with_name("config.py")) != source_files["config_module_sha256"]:
        raise ValueError("训练配置校验模块与检查点不同")
    audit_path = checkpoint.parents[1] / f"physical_audit_update_{args.update:06d}.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    readback_path = Path(audit["readback_path"]).resolve()
    if (readback_path.parent != checkpoint.parents[1] or not audit["parameters_unchanged"]
            or audit["parameters_sha256"] != payload["physics_identity_sha256"]
            or audit["physics_steps"] != audit["control_steps"] * 4):
        raise ValueError("该更新物理审计来源或计数不同")
    readback = json.loads(readback_path.read_text(encoding="utf-8"))
    if readback["parameters_sha256"] != payload["physics_identity_sha256"]:
        raise ValueError("检查点和实际物理读回身份不同")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    policy = DreamWaQPolicyAdapter(PolicyDeviceContext(torch.device("cpu")), auxiliary_batch_size=1).eval()
    parameters = payload["modules"]["policy"]
    if len(parameters) != 20 or set(parameters) != set(policy.state_dict()):
        raise ValueError("检查点必须包含严格匹配的20个Actor/CENet参数张量")
    require_finite(parameters, "导出Actor/CENet")
    policy.load_state_dict(parameters, strict=True)
    with np.load(SEED_TRAJECTORY, allow_pickle=False) as archive:
        real = archive["walking_input"].reshape(-1, 125).copy()
    if real.shape != (3048, 125) or real.dtype != np.float32 or not np.isfinite(real).all():
        raise ValueError("导出必须使用3048条真实五帧历史")
    history = torch.from_numpy(real)
    model = DeploymentActor(policy).eval()
    actor_path = output / "actor.ts"
    with torch.inference_mode():
        reference = policy(TensorDict({"history": history.reshape(-1, 5, 25)}, batch_size=[len(history)]))
        traced = torch.jit.trace(model, history[:64], check_trace=True)
        traced.save(str(actor_path))
        actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
        actual = actor(history)
        error = float((actual - reference).abs().max())
    if not torch.isfinite(actual).all() or not np.isfinite(error) or error >= 1e-6:
        raise ValueError(f"检查点导出真实历史最大误差过大：{error}")
    report = {"schema_version": "CommonWalkingCheckpointExportV1", "completed_updates": args.update,
        "checkpoint": str(checkpoint), "checkpoint_sha256": source_sha,
        "checkpoint_bytes": checkpoint.stat().st_size, "actor_path": str(actor_path),
        "actor_sha256": digest(actor_path), "actor_bytes": actor_path.stat().st_size,
        "real_history_path": str(SEED_TRAJECTORY), "real_history_sha256": digest(SEED_TRAJECTORY),
        "real_history_count": len(history), "max_absolute_error": error,
        "input_shape": ["N", 125], "output_shape": ["N", 6], "loaded_parameter_tensors": len(parameters),
        "action_processing": "unclipped_deterministic_mean", "world_model": False,
        "physical_readback": str(readback_path), "physical_readback_file_sha256": digest(readback_path),
        "physical_audit": str(audit_path), "physical_audit_sha256": digest(audit_path),
        "physics_identity_sha256": payload["physics_identity_sha256"],
        "training_config": payload["config"], "training_metadata": payload["metadata"],
        "export_entry_sha256": digest(Path(__file__))}
    write_json(output / "deployment.json", report)
    print(json.dumps({key: report[key] for key in ("completed_updates", "checkpoint_sha256", "actor_sha256",
                                                "real_history_count", "max_absolute_error")}), flush=True)


if __name__ == "__main__":
    main()
