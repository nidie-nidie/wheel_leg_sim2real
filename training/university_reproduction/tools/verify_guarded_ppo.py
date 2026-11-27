from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from university_reproduction.recovery.guarded_ppo import GuardedPPO, GuardedRolloutStorage


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_identity(value):
    # torch封存保留tuple；JSON按照标准写为array，使用相同JSON语义严格比较完整身份。
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def equal(left, right, name, tolerance=1e-5):
    if left.shape != right.shape or not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("真实数值核验形状或有限性失败：" + name)
    error = float((left.double() - right.double()).abs().amax())
    if error > tolerance:
        raise ValueError(f"{name}误差{error}超过{tolerance}")
    return error


def storage_from_sample(payload, cls):
    data = payload["sample"]
    steps, count = data["rewards"].shape[:2]
    observation = TensorDict({key: value[0].clone() for key, value in data["observations"].items()},
        batch_size=[count])
    storage = cls("rl", count, steps, observation, [6], "cpu")
    for step in range(steps):
        transition = RolloutStorage.Transition()
        transition.observations = TensorDict({key: value[step] for key, value in data["observations"].items()},
            batch_size=[count])
        for target, source in (("actions", "actions"), ("rewards", "rewards"), ("dones", "dones"),
                ("values", "values"), ("actions_log_prob", "actions_log_prob"),
                ("action_mean", "mu"), ("action_sigma", "sigma")):
            setattr(transition, target, data[source][step])
        if isinstance(storage, GuardedRolloutStorage):
            storage.set_learning_valid(data["learning_valid"][step, :, 0])
        storage.add_transitions(transition)
    if isinstance(storage, GuardedRolloutStorage) and not torch.equal(storage.learning_valid, data["learning_valid"]):
        raise ValueError("真实逐步有效位未完整进入storage")
    return storage


def reference_returns(payload):
    data = payload["sample"]
    rewards, values, dones, valid = (data[key].double() for key in ("rewards", "values", "dones", "learning_valid"))
    steps, count = rewards.shape[:2]
    advantage = torch.zeros_like(values)
    gamma, lam = payload["gamma"], payload["lam"]
    # 独立前向求和每段TD残差，遇到真实done或无效转移结束。
    for env in range(count):
        for start in range(steps):
            if not bool(valid[start, env]):
                continue
            factor = 1.
            for end in range(start, steps):
                if not bool(valid[end, env]):
                    break
                following = data["last_values"][env].double() if end == steps - 1 else values[end + 1, env]
                delta = rewards[end, env] + (1. - dones[end, env]) * gamma * following - values[end, env]
                advantage[start, env] += factor * delta
                if bool(dones[end, env]):
                    break
                factor *= gamma * lam
    returns = advantage + values
    if payload["normalize_advantage"]:
        selected = advantage[valid.bool()]
        advantage[valid.bool()] = (selected - selected.mean()) / (selected.std() + 1e-8)
    return returns, advantage


def verify_batches(storage, payload):
    batches, epochs = (payload["algorithm"][key] for key in ("num_mini_batches", "num_learning_epochs"))
    valid_ids = storage.learning_valid.flatten().nonzero().flatten()
    seen = []
    sizes = []
    for index, batch in enumerate(storage.mini_batch_generator(batches, epochs)):
        ids = storage.last_batch_indices.clone()
        if not storage.learning_valid.flatten()[ids].all():
            raise ValueError("mini-batch包含物理无效样本")
        equal(batch[0]["policy"], storage.observations["policy"].flatten(0, 1)[ids], "batch真实观测", 0.)
        equal(batch[1], storage.actions.flatten(0, 1)[ids], "batch真实动作", 0.)
        seen.append(ids)
        sizes.append(ids.numel())
        if (index + 1) % batches == 0:
            actual = torch.cat(seen).sort().values
            if not torch.equal(actual, valid_ids):
                raise ValueError("每个epoch未完整且唯一使用全部有效样本")
            seen.clear()
    if seen or len(sizes) != epochs * batches or max(sizes) - min(sizes) > 1:
        raise ValueError("有效mini-batch数量或均分大小无效")
    return {"epochs": epochs, "batches": len(sizes), "minimum_batch": min(sizes), "maximum_batch": max(sizes),
        "valid_samples_per_epoch": valid_ids.numel()}


def make_policy(payload):
    data = payload["sample"]
    count = data["rewards"].shape[1]
    obs = TensorDict({key: value[0] for key, value in data["observations"].items()}, batch_size=[count])
    config = deepcopy(payload["policy_config"])
    if config.pop("class_name", "ActorCritic") != "ActorCritic":
        raise ValueError("真实rollout没有使用ActorCritic")
    policy = ActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, 6, **config)
    policy.load_state_dict(payload["policy_state"], strict=True)
    return policy


def verify_adam(payload):
    policy = make_policy(payload)
    algorithm = GuardedPPO(policy, device="cpu", **payload["algorithm"])
    algorithm.storage = storage_from_sample(payload, GuardedRolloutStorage)
    algorithm.storage.compute_returns(payload["sample"]["last_values"], payload["gamma"], payload["lam"],
        payload["normalize_advantage"])
    algorithm.last_learning_counts = {"learning_valid_count": int(algorithm.storage.learning_valid.sum()),
        "learning_excluded_count": int((~algorithm.storage.learning_valid).sum())}
    algorithm.optimizer.load_state_dict(payload["optimizer_state"])
    before = {key: value.clone() for key, value in policy.state_dict().items()}
    gradients = []

    def inspect_gradient(optimizer, args, kwargs):
        rows = [parameter.grad for group in optimizer.param_groups for parameter in group["params"] if parameter.grad is not None]
        if not rows or any(not torch.isfinite(row).all() for row in rows):
            raise FloatingPointError("实际PPO梯度缺失或包含非有限数值")
        gradients.append(float(torch.stack([row.norm() for row in rows]).norm()))

    hook = algorithm.optimizer.register_step_pre_hook(inspect_gradient)
    losses = algorithm.update()
    hook.remove()
    expected = payload["algorithm"]["num_learning_epochs"] * payload["algorithm"]["num_mini_batches"]
    changed = any(not torch.equal(value, before[key]) for key, value in policy.state_dict().items())
    if (len(gradients) != expected or not changed or not all(torch.isfinite(torch.tensor(value)) for value in losses.values())
            or any(not torch.isfinite(value).all() for value in policy.state_dict().values())):
        raise ValueError("真实RSL/Adam更新次数、参数变化或有限性核验失败")
    return {"optimizer_steps": len(gradients), "parameter_changed": changed,
        "gradient_norm_min": min(gradients), "gradient_norm_max": max(gradients), "losses": losses}


def verify(path):
    index = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if index["bytes"] != path.stat().st_size or index["sha256"] != digest(path):
        raise ValueError("真实rollout大小或SHA256核验失败")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload["schema"] != "UniversityGuardedRealRolloutV1"
            or payload["data_source"] != "production_rsl_storage_after_real_isaac_control_steps"
            or canonical_identity(payload["identity"]) != canonical_identity(index["identity"])):
        raise ValueError("输入缺少真实Isaac采集身份")
    data = payload["sample"]
    if ((~data["learning_valid"]) & ~data["dones"].bool()).any():
        raise ValueError("无效真实转移未终止对应回合")
    storage = storage_from_sample(payload, GuardedRolloutStorage)
    storage.compute_returns(data["last_values"], payload["gamma"], payload["lam"], payload["normalize_advantage"])
    returns, advantages = reference_returns(payload)
    errors = {"returns": equal(storage.returns, returns, "独立GAE returns", 2e-4),
        "advantages": equal(storage.advantages, advantages, "独立GAE优势", 2e-4)}
    invalid = ~storage.learning_valid
    if invalid.any():
        errors["invalid_advantages"] = equal(storage.advantages[invalid], torch.zeros_like(storage.advantages[invalid]),
            "无效优势", 0.)
        errors["invalid_returns"] = equal(storage.returns[invalid], storage.values[invalid], "无效return", 0.)
    else:
        original = storage_from_sample(payload, RolloutStorage)
        original.compute_returns(data["last_values"], payload["gamma"], payload["lam"], payload["normalize_advantage"])
        errors["original_returns"] = equal(storage.returns, original.returns, "原RSL returns", 0.)
        errors["original_advantages"] = equal(storage.advantages, original.advantages, "原RSL优势", 0.)
        rng = torch.get_rng_state()
        expected = list(original.mini_batch_generator(payload["algorithm"]["num_mini_batches"], 1))
        torch.set_rng_state(rng)
        actual = list(storage.mini_batch_generator(payload["algorithm"]["num_mini_batches"], 1))
        for left, right in zip(actual, expected, strict=True):
            for name, a, b in (("原RSL policy batch", left[0]["policy"], right[0]["policy"]),
                    ("原RSL action batch", left[1], right[1])):
                equal(a, b, name, 0.)
    return {"path": str(path.resolve()), "sha256": index["sha256"], "source_rollout": payload["source_rollout"],
        "identity_canonical_sha256": hashlib.sha256(canonical_identity(payload["identity"]).encode("utf-8")).hexdigest(),
        "source_counts": payload["source_counts"], "real_invalid_branch_covered": bool(invalid.any()),
        "sample_environments": data["rewards"].shape[1], "sample_steps": data["rewards"].shape[0],
        "errors": errors, "batching": verify_batches(storage, payload), "adam": verify_adam(payload)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    records = [verify(path.resolve()) for path in args.rollout]
    report = {"schema": "UniversityGuardedRealRolloutVerificationV1", "records": records,
        "real_invalid_branch_covered": any(row["real_invalid_branch_covered"] for row in records),
        "scope": "真实Isaac采集样本的CPU RSL数值与Adam验证；物理重置由独立Isaac报告证明"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
