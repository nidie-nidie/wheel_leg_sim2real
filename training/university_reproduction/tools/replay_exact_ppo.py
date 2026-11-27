from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import random
import traceback
from types import MethodType

import numpy as np
import torch

from university_reproduction.tools.acceleration_trace import cpu, seal, write_json
from university_reproduction.tools.exact_ppo_observer import rng_state, tensor_digest


UPDATES = tuple(range(217, 221))
FAULT_SHA = "26af2fef496fb92b3073b24c26f58caa625c356279475d36c22ca3866ab0a807"


def arguments():
    parser = argparse.ArgumentParser(description="封存真实8192环境PPO的GAE核验与原库独立CUDA重放；不创建仿真")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--replay", action="store_true", help="GPU空闲后调用原PPO四次独立更新，严格逐位比较")
    return parser.parse_args()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def exact(actual, expected, name):
    if torch.is_tensor(actual) or torch.is_tensor(expected):
        if not torch.is_tensor(actual) or not torch.is_tensor(expected) or actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError("张量类型或形状不同：" + name)
        actual, expected = actual.detach().cpu(), expected.detach().cpu()
        if not torch.equal(actual, expected):
            error = float((actual.double() - expected.double()).abs().max()) if actual.numel() else 0.
            raise ValueError(f"逐位差异：{name}，最大绝对误差={error}")
    elif isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or not isinstance(expected, np.ndarray) or not np.array_equal(actual, expected):
            raise ValueError("NumPy状态不同：" + name)
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError("字典字段不同：" + name)
        for key in expected:
            exact(actual[key], expected[key], name + "/" + str(key))
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise ValueError("序列字段不同：" + name)
        for index, item in enumerate(expected):
            exact(actual[index], item, name + "/" + str(index))
    elif actual != expected:
        raise ValueError(f"数值不同：{name}，实际={actual!r}，封存={expected!r}")


def error(actual, expected):
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("误差比较包含形状或有限性问题")
    return {"exact": torch.equal(actual, expected), "max_abs": float((actual.double() - expected.double()).abs().max())}


def bounded(actual, expected, tolerance, name):
    result = error(actual, expected)
    result.update(tolerance=float(tolerance), passed=result["max_abs"] <= tolerance)
    if not result["passed"]:
        raise ValueError(f"{name}误差{result['max_abs']}超过float32核验界限{tolerance}")
    return result


def statistics(value):
    value = value.detach().double().reshape(-1).cpu()
    if not len(value):
        return {"count": 0}
    if not torch.isfinite(value).all():
        raise ValueError("统计含非有限数值")
    q = torch.quantile(value, torch.tensor([.01, .05, .5, .95, .99], dtype=torch.float64))
    return {"count": len(value), "mean": float(value.mean()), "min": float(value.min()), "max": float(value.max()),
            "p01": float(q[0]), "p05": float(q[1]), "p50": float(q[2]), "p95": float(q[3]), "p99": float(q[4]),
            "positive_fraction": float((value > 0).double().mean())}


def validate_source(run):
    completion = read(run / "exact_ppo/observer_completion.json")
    result, manifest = read(run / "diagnostic_result.json"), read(run / "diagnostic_manifest.json")
    if (completion["outcome"] != "completed" or result["outcome"] != "completed"
            or completion["completed_updates"] != 221 or completion["exact_source_controls"] != 5295
            or completion["matched_original_updates"] != list(range(25, 201, 25))
            or completion["captured_policy_updates"] != list(range(216, 221))
            or completion["captured_ppo_updates"] != list(UPDATES)
            or result["first_fault"]["sha256"] != FAULT_SHA
            or not result["production_identity_unchanged"] or not result["original_files_unchanged"]):
        raise ValueError("真实诊断或逐位来源比较未完整通过")
    records = completion["files"] + completion["sources"] + manifest["observer_sources"] + [manifest["protocol"], result["first_fault"]]
    for record in records:
        if seal(record["path"]) != record:
            raise ValueError("真实来源大小/SHA改变：" + record["path"])
    files = {Path(row["path"]).resolve(): row for row in completion["files"]}
    for number in UPDATES:
        needed = [f"updates/{number:06d}/{part}.pt" for part in ("rollout", "before", "after", "permutation", "reward_components")]
        needed += [f"updates/{number:06d}/minibatches/{index:02d}.pt" for index in range(40)]
        for relative in needed:
            if (run / "exact_ppo" / relative).resolve() not in files:
                raise ValueError("PPO封存文件缺失：" + relative)
    return read(run / "diagnostic_config.json"), completion, [seal(run / name) for name in
        ("diagnostic_result.json", "diagnostic_manifest.json", "diagnostic_config.json", "exact_ppo/observer_completion.json")]


def load_update(run, number):
    root = run / f"exact_ppo/updates/{number:06d}"
    return {name: torch.load(root / f"{name}.pt", map_location="cpu", weights_only=False)
            for name in ("rollout", "before", "after", "permutation", "reward_components")}


def cpu_gae(rollout):
    values, rewards, dones = rollout["values"], rollout["rewards"], rollout["dones"]
    inputs = rollout["last_return_inputs"]
    advantage, returns = 0, torch.empty_like(values)
    for step in reversed(range(24)):
        following = inputs["last_values"] if step == 23 else values[step + 1]
        valid = 1. - dones[step].float()
        delta = rewards[step] + valid * inputs["gamma"] * following - values[step]
        advantage = delta + valid * inputs["gamma"] * inputs["lam"] * advantage
        returns[step] = advantage + values[step]
    raw = returns - values
    normalized = (raw - raw.mean()) / (raw.std() + 1e-8) if inputs["normalize_advantage"] else raw
    eps = torch.finfo(torch.float32).eps
    scale = max(1., float(values.abs().max()), float(rewards.abs().max()), float(returns.abs().max()), float(raw.abs().max()))
    # 24次递推按每步8次基本运算留出累计舍入余量；CUDA重放另行要求逐位相同。
    recurrence_tolerance = (8 * 24 + 4) * eps * scale
    reduction_depth = math.ceil(math.log2(raw.numel()))
    normalization_tolerance = (4 * reduction_depth + 16) * eps * max(1., float(normalized.abs().max()))
    return {"returns": bounded(returns, rollout["returns"], recurrence_tolerance, "独立CPU returns"),
            "raw_gae": bounded(raw, rollout["raw_gae"], recurrence_tolerance + 2 * eps * scale, "独立CPU raw GAE"),
            "advantages": bounded(normalized, rollout["advantages"], normalization_tolerance, "独立CPU advantages"),
            "float32_tolerance_basis": {"epsilon": eps, "recurrence_operation_budget": 8 * 24 + 4,
                "operand_scale": scale, "normalization_reduction_depth": reduction_depth,
                "scope": "CPU跨设备诊断的舍入检查，原CUDA逐位比较没有使用该容差"},
            "terminal_count": int(dones.sum()),
            "last_transition_terminal_count": int(dones[-1].sum()), "gamma": inputs["gamma"], "lam": inputs["lam"],
            "normalize_advantage": inputs["normalize_advantage"],
            "terminal_semantics": "done乘以零同时消除下一状态价值和后续回合GAE；24步采集边界使用实际lastV"}


def reward_and_advantage(number, data):
    rollout, rows = data["rollout"], data["reward_components"]["rows"]
    if len(rows) != 24 or rollout["source_policy_updates"] != number - 1:
        raise ValueError("rollout权重版本或奖励行数不同")
    reward_sum_error, reward_sum_tolerance = 0., 0.
    reward_terms = {}
    focus = []
    failure_bits = {}
    for index, row in enumerate(rows):
        if row["storage_step"] != index or row["control_step"] != (number - 1) * 24 + index + 1:
            raise ValueError("奖励/storage控制时钟不同")
        exact(row["reward"].reshape(-1, 1), rollout["rewards"][index], "真实reward进入storage")
        exact(row["done"].reshape(-1, 1).bool(), rollout["dones"][index].bool(), "真实done进入storage")
        terms = row["reward_terms"]
        base = [value for name, value in terms.items() if name not in ("potential", "joint_limit_buffer", "nonwheel_support")]
        reconstructed = torch.stack(base).sum(0) + terms["joint_limit_buffer"] + terms["nonwheel_support"]
        eps = torch.finfo(torch.float32).eps
        addition_count = len(base) + 3
        gamma = addition_count * eps / (1. - addition_count * eps)
        magnitude = torch.stack(base + [terms["joint_limit_buffer"], terms["nonwheel_support"]]).abs().double().sum(0)
        tolerance = 2 * gamma * max(1., float(magnitude.max()))
        checked_reward = bounded(reconstructed, row["reward"], tolerance, "CPU真实奖励分项加和")
        reward_sum_error = max(reward_sum_error, checked_reward["max_abs"])
        reward_sum_tolerance = max(reward_sum_tolerance, tolerance)
        for name, value in terms.items():
            reward_terms.setdefault(name, []).append(value)
        for name, mask in row["physical_failure_masks"].items():
            failure_bits[name] = failure_bits.get(name, 0) + int(mask.sum())
        focus.append({"control_step": row["control_step"], "source_policy_updates": number - 1,
            "left_mean_target_rad_s": float(25 * rollout["mu"][index, 523, 4]),
            "right_mean_target_rad_s": float(-25 * rollout["mu"][index, 523, 5]),
            "left_sample_target_rad_s": float(25 * rollout["actions"][index, 523, 4]),
            "right_sample_target_rad_s": float(-25 * rollout["actions"][index, 523, 5]),
            "old_sigma": rollout["sigma"][index, 523].tolist(),
            "value": float(rollout["values"][index, 523, 0]), "return": float(rollout["returns"][index, 523, 0]),
            "raw_gae": float(rollout["raw_gae"][index, 523, 0]), "advantage": float(rollout["advantages"][index, 523, 0]),
            "done": bool(rollout["dones"][index, 523, 0]), "failure_reason": int(row["failure_reasons"][523]),
            "reward_terms": {key: float(value[523]) for key, value in terms.items()}})
    mean_targets = rollout["mu"][..., 4:] * torch.tensor([25., -25.])
    sample_targets = rollout["actions"][..., 4:] * torch.tensor([25., -25.])
    sigma = rollout["sigma"]
    if not torch.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError("真实高斯策略sigma无效")
    logprob_terms = -((rollout["actions"] - rollout["mu"]) ** 2) / (2 * sigma ** 2) - sigma.log() - math.log(math.sqrt(2 * math.pi))
    logprob = logprob_terms.sum(-1, keepdim=True)
    logprob_tolerance = (2 * math.ceil(math.log2(6)) + 16) * torch.finfo(torch.float32).eps * max(1., float(logprob_terms.abs().double().sum(-1).max()))
    logprob_check = bounded(logprob, rollout["actions_log_prob"], logprob_tolerance, "独立六维高斯联合logprob")
    high_mean = mean_targets.abs().amax(-1) > 100.
    high_sample = sample_targets.abs().amax(-1) > 100.
    frames = rollout["observations"]["policy"].reshape(24, 8192, 5, 22)
    clipped = frames[:, :, -1, 14:16].abs().amax(-1) >= 5.
    advantage = rollout["advantages"].squeeze(-1)
    score = advantage[..., None] * (sample_targets - mean_targets) / (625 * sigma[..., 4:] ** 2)
    scores = {}
    for side, column in (("left", 0), ("right", 1)):
        scores[side] = {"all": statistics(score[..., column]),
            "positive_high_mean_target": statistics(score[..., column][mean_targets[..., column] > 100.]),
            "negative_high_mean_target": statistics(score[..., column][mean_targets[..., column] < -100.]),
            "positive_high_sample_target": statistics(score[..., column][sample_targets[..., column] > 100.]),
            "negative_high_sample_target": statistics(score[..., column][sample_targets[..., column] < -100.])}
    for index, row in enumerate(focus):
        row["old_policy_physical_mean_score_times_advantage"] = score[index, 523].tolist()
    return {"update": number, "rollout_source_policy_updates": number - 1,
        "control_start": (number - 1) * 24 + 1, "control_end": number * 24,
        "recorded_reward_and_done_equal_storage": True, "cpu_reward_component_sum_max_abs": reward_sum_error,
        "cpu_reward_component_sum_tolerance": reward_sum_tolerance, "cpu_reward_component_sum_passed": True,
        "independent_gaussian_joint_logprob": logprob_check,
        "physical_mean_score_times_advantage": scores,
        "score_definition": "advantage*(physical_sample_target-physical_mean_target)/(625*sigma_action^2)，旧策略处物理均值坐标的局部score关联；未包含后续ratio/clipping或共享网络权重效应",
        "reward_terms": {name: statistics(torch.stack(values)) for name, values in reward_terms.items()},
        "physical_failure_samples": failure_bits, "mean_target_rad_s": statistics(mean_targets),
        "sample_target_rad_s": statistics(sample_targets), "advantages": statistics(advantage),
        "high_mean_target_advantages": statistics(advantage[high_mean]),
        "high_sample_target_advantages": statistics(advantage[high_sample]),
        "clipped_wheel_observation_advantages": statistics(advantage[clipped]),
        "done_advantages": statistics(advantage[rollout["dones"].squeeze(-1).bool()]), "focus": focus,
        "limitations": ["100rad/s用于描述观测量程，未用作实物安全阈值", "全量观测已裁剪，无法恢复量程外真实速度或实际力矩饱和",
                        "正优势关联不能单独证明某个奖励训练出了轮速正反馈", "controls5281至5295属于221rollout，未参与217至220更新"]}


def restore_rng(saved):
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    torch.cuda.set_rng_state_all(saved["cuda"])


def replay_update(run, config, number, data, device):
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic

    rollout, before, after = data["rollout"], data["before"], data["after"]
    observation = {key: value[0].to(device) for key, value in rollout["observations"].items()}
    policy_config, algorithm_config = deepcopy(config["legacy"]["ppo"]["policy"]), deepcopy(config["legacy"]["ppo"]["algorithm"])
    policy_config.pop("class_name", None)
    algorithm_config.pop("class_name", None)
    policy = ActorCritic(observation, {"policy": ["policy"], "critic": ["critic"]}, 6, **policy_config).to(device)
    algorithm = PPO(policy, device=device, **algorithm_config)
    algorithm.init_storage("rl", 8192, 24, observation, [6])
    policy.load_state_dict(before["policy"], strict=True)
    algorithm.optimizer.load_state_dict(before["optimizer"])
    algorithm.learning_rate = before["learning_rate"]
    policy.train()
    storage = algorithm.storage
    for key, value in rollout["observations"].items():
        storage.observations[key].copy_(value.to(device))
    for name in ("rewards", "actions", "dones", "values", "actions_log_prob", "mu", "sigma", "returns", "advantages"):
        getattr(storage, name).copy_(rollout[name].to(device))
    storage.step = 24
    inputs = rollout["last_return_inputs"]
    with torch.inference_mode():
        value = policy.evaluate({key: item.to(device) for key, item in inputs["last_observation"].items()})
        exact(value, inputs["last_values"], f"update{number}/实际lastV")
        storage.compute_returns(inputs["last_values"].to(device), inputs["gamma"], inputs["lam"], inputs["normalize_advantage"])
        exact(storage.returns, rollout["returns"], f"update{number}/原returns")
        exact(storage.advantages, rollout["advantages"], f"update{number}/原advantages")
    records = [torch.load(run / f"exact_ppo/updates/{number:06d}/minibatches/{index:02d}.pt", map_location="cpu", weights_only=False)
               for index in range(40)]
    yielded, stepped, current = 0, 0, None
    original_generator = storage.mini_batch_generator

    def generator(owner, batches, epochs=8):
        nonlocal yielded, current
        original = original_generator(batches, epochs)
        for batch in original:
            values = original.gi_frame.f_locals
            saved = records[yielded]["pre"]
            exact(values["indices"], data["permutation"], "原CUDA randperm")
            exact(values["batch_idx"], saved["indices"], "原minibatch索引")
            exact((values["epoch"], values["i"]), (saved["epoch"], saved["minibatch"]), "原epoch/minibatch")
            current = yielded
            yielded += 1
            yield batch

    def pre_step(optimizer, args, kwargs):
        if current != stepped:
            raise ValueError("原Adam step与minibatch对应失败")
        saved = records[stepped]["pre"]
        exact({name: cpu(parameter.grad) for name, parameter in policy.named_parameters()}, saved["gradients"], f"update{number}/batch{stepped}/clipped_grad")
        exact([{key: cpu(value) for key, value in group.items() if key != "params"} for group in optimizer.param_groups],
              saved["parameter_groups"], "原Adam参数组")
        exact({name: cpu(optimizer.state.get(parameter, {}).get("step")) for name, parameter in policy.named_parameters()},
              saved["optimizer_steps"], "原Adam计数")
        exact(rng_state(), saved["rng"], "原Adam前完整RNG")

    def post_step(optimizer, args, kwargs):
        nonlocal stepped, current
        saved = records[stepped]
        exact(tensor_digest(policy.state_dict()), saved["post_policy_sha256"], "原Adam后网络tensor摘要")
        exact(cpu(optimizer.state_dict()), saved["post_optimizer"], "原Adam后状态")
        exact(rng_state(), saved["post_rng"], "原Adam后完整RNG")
        stepped += 1
        current = None

    storage.mini_batch_generator = MethodType(generator, storage)
    handles = [algorithm.optimizer.register_step_pre_hook(pre_step), algorithm.optimizer.register_step_post_hook(post_step)]
    try:
        # 构造和全部复制完成后恢复真实update之前的随机状态。
        restore_rng(before["rng"])
        losses = algorithm.update()
        exact(cpu(policy.state_dict()), after["policy"], f"update{number}/最终网络")
        exact(cpu(algorithm.optimizer.state_dict()), after["optimizer"], f"update{number}/最终Adam")
        exact(algorithm.learning_rate, after["learning_rate"], "原最终learning_rate")
        exact(losses, after["losses"], "原PPO losses")
        exact(rng_state(), after["rng"], "原PPO后完整RNG")
        if yielded != 40 or stepped != 40 or storage.step != 0:
            raise ValueError("原40次更新或clear未完成")
    finally:
        storage.mini_batch_generator = original_generator
        for handle in handles:
            handle.remove()
    return {"update": number, "passed": True, "bitwise_exact": True, "actual_minibatches": yielded,
            "actual_adam_steps": stepped, "returns_exact": True, "last_value_exact": True,
            "all_clipped_gradients_exact": True, "all_adam_states_exact": True,
            "all_rng_states_exact": True, "final_policy_sha256": tensor_digest(after["policy"]), "losses": losses}


def execute(args):
    args.run, args.output = args.run.resolve(), args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    config, completion, sources = validate_source(args.run)
    if args.replay and (args.device != "cuda:0" or not torch.cuda.is_available() or "5070 Ti" not in torch.cuda.get_device_name(0)):
        raise ValueError("逐位原PPO重放要求空闲的同一5070 Ti CUDA设备")
    if not args.replay and args.device != "cpu":
        raise ValueError("CPU证据核验使用cpu；CUDA模式需显式指定--replay")
    args.output.mkdir(parents=True)
    report = {"schema": "ExactPPOReplayAnalysisV1", "source": str(args.run), "diagnostic_only": True,
        "formal_training": False, "real_transition_source": True, "simulation_created": False,
        "source_evidence": sources, "analyzer": seal(Path(__file__)), "device": args.device,
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "rsl-rl-lib", "tensordict")},
        "cpu_updates": [], "cuda_replay_updates": [], "source_recorded_runtime_flags": None}
    if importlib.metadata.version("rsl-rl-lib") != "3.1.2":
        raise ValueError("原rsl版本改变")
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    from rsl_rl.storage import RolloutStorage

    report["library_sources"] = [seal(inspect.getfile(item)) for item in (PPO, ActorCritic, RolloutStorage)]
    report["actual_runtime_flags"] = {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    try:
        for number in UPDATES:
            data = load_update(args.run, number)
            summary = reward_and_advantage(number, data)
            summary["independent_cpu_gae"] = cpu_gae(data["rollout"])
            report["cpu_updates"].append(summary)
            if args.replay:
                report["cuda_replay_updates"].append(replay_update(args.run, config, number, data, args.device))
            write_json(args.output / f"update_{number:06d}.json", {"cpu": summary,
                "cuda_replay": report["cuda_replay_updates"][-1] if args.replay else None})
            del data
        report["completed"] = True
        report["all_cuda_updates_bitwise_exact"] = args.replay and len(report["cuda_replay_updates"]) == 4
        write_json(args.output / "analysis.json", report)
        lines = ["# 真实PPO独立证据核验", "", f"来源：{args.run}", f"模式：{'原CUDA PPO逐位重放' if args.replay else 'CPU GAE/奖励/优势核验'}", "",
                 "四次rollout使用原真实转移，未创建仿真。", ""]
        for item in report["cpu_updates"]:
            lines.append(f"- 更新{item['update']}：真实策略版本{item['rollout_source_policy_updates']}，控制步{item['control_start']}至{item['control_end']}；CPU returns误差{item['independent_cpu_gae']['returns']['max_abs']:.9g}，奖励加和误差{item['cpu_reward_component_sum_max_abs']:.9g}。")
        lines.extend(["", "正优势、目标增长和奖励分布的关系属于观察证据，具体训练因果需准确权重分解及训练消融支持。", "controls5281至5295属于221rollout，未参与本次分析的217至220更新。"])
        (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    except BaseException as failure:
        report["completed"] = False
        report["failure"] = {"type": type(failure).__name__, "message": str(failure), "traceback": traceback.format_exc()}
        write_json(args.output / "failure.json", report)
        raise


if __name__ == "__main__":
    execute(arguments())
