from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from types import MethodType
import traceback

import numpy as np
import torch

from university_reproduction.tools.acceleration_trace import cpu, rng_digest, seal, write_json


FOCUS = 523
FIRST_UPDATE, LAST_UPDATE = 217, 220


def rng_state():
    return {"python": random.getstate(), "numpy": deepcopy(np.random.get_state()),
            "torch": torch.get_rng_state().clone(), "cuda": [v.clone() for v in torch.cuda.get_rng_state_all()]}


def tensor_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode("utf-8"))
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def same(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.equal(actual, expected):
        error = None if actual.shape != expected.shape else float((actual.double() - expected.double()).abs().max())
        raise ValueError(f"精确重演不同：{name}，最大差异={error}")


class ExactPPOObserver:
    def __init__(self, output, source, expected_values, expected_clocks, source_files):
        self.output, self.source = Path(output), Path(source)
        self.output.mkdir()
        self.expected, self.expected_clocks = expected_values, expected_clocks
        self.sources = source_files
        self.direct = self.runner = None
        self.files, self.rows, self.rewards = [], [], []
        self.pending, self.last_returns, self.active_update = None, None, None
        self.batch_number, self.permutation = 0, None
        self.counts = {name: 0 for name in ("act", "compute", "process_env_step", "returns", "update", "yield", "optimizer_pre", "optimizer_post", "checkpoint")}
        self.exact_controls = 0
        self.original_updates = []
        self.captured_policies, self.captured_updates = [], []
        self.restore_methods, self.optimizer_hooks = [], []

    def save(self, relative, value):
        path = self.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            torch.save(cpu(value), stream)
        record = seal(path)
        self.files.append(record)
        return record

    def observed(self, label, callback):
        before = rng_digest()
        try:
            result = callback()
            if before != rng_digest():
                raise RuntimeError("观察器改变随机状态：" + label)
            return result
        except BaseException as error:
            path = self.output / "observer_failure.json"
            if not path.exists():
                write_json(path, {"label": label, "error": type(error).__name__, "message": str(error),
                                  "traceback": traceback.format_exc()})
            raise

    def attach_environment(self, direct):
        self.direct = direct
        source = json.loads((self.source / "environment/service_metadata.json").read_text(encoding="utf-8"))
        if direct.metadata()["parameters_sha256"] != source["parameters_sha256"]:
            raise ValueError("从零初始化的随机物理参数与原训练不同")
        write_json(self.output / "initial_physics.json", {"parameters_sha256": direct.metadata()["parameters_sha256"],
            "source": seal(self.source / "environment/service_metadata.json"),
            "joint_names": list(direct.backend.joint_names), "actual_axis_names": list(direct.backend.active_names)})
        original = direct.backend.response.compute
        self.restore_methods.append((direct.backend.response, "compute", original))

        def compute(response, targets, position, velocity):
            self.counts["compute"] += 1
            if direct.backend.physics_steps % 4 == 0:
                self.observed("control_input", lambda: self.control_input(targets))
            return original(targets, position, velocity)

        direct.backend.response.compute = MethodType(compute, direct.backend.response)

    def control_input(self, targets):
        direct, backend = self.direct, self.direct.backend
        if self.pending is None:
            raise ValueError("真实物理控制没有对应的原Actor采样")
        control = backend.control_steps + 1
        row = {**self.pending, "target": cpu(targets[FOCUS]),
            "pre_joint_velocity": cpu(direct.robot.data.joint_vel[FOCUS]),
            "reset_generation": cpu(backend._reset_generation[FOCUS]),
            "pose_id": cpu(direct.pose_ids[FOCUS]), "episode_steps_before": cpu(direct.episode_length_buf[FOCUS]),
            "control_step": control, "physics_step": backend.physics_steps + 1}
        if control <= len(self.expected_clocks["current_control_step"]):
            index = control - 1
            if int(self.expected_clocks["current_control_step"][index]) != control or int(self.expected_clocks["physics_step"][index]) != row["physics_step"]:
                raise ValueError("原focus真实时钟不同")
            for name in self.expected:
                if name == "actor_distribution_valid":
                    if not self.expected[name][index].all():
                        raise ValueError("原focus分布无效")
                else:
                    same(row[name], self.expected[name][index], f"control={control}/{name}")
            self.exact_controls += 1
        self.rows.append(row)
        self.pending = None
        if len(self.rows) == 128:
            self.flush_focus()

    def flush_focus(self):
        if self.rows:
            start, end = self.rows[0]["control_step"], self.rows[-1]["control_step"]
            self.save(f"focus/controls_{start:06d}_{end:06d}.pt", {"schema": "ExactPolicyControlInputsV1", "rows": self.rows})
            self.rows = []

    def training_state(self):
        runner = self.runner
        return {"policy": cpu(runner.policy.state_dict()), "optimizer": cpu(runner.algorithm.optimizer.state_dict()),
            "learning_rate": runner.algorithm.learning_rate, "rng": rng_state(),
            "completed_updates": runner.completed_updates, "control_step": self.direct.backend.control_steps,
            "physics_step": self.direct.backend.physics_steps}

    def attach_runner(self, runner, initial_model_sha):
        self.runner = runner
        algorithm, storage = runner.algorithm, runner.algorithm.storage
        if tensor_digest(runner.policy.state_dict()) != initial_model_sha:
            raise ValueError("从零Actor/Critic/标准差与原初始化不同")
        if runner.policy.is_recurrent or algorithm.rnd or algorithm.symmetry or algorithm.is_multi_gpu:
            raise ValueError("诊断要求原单卡普通前馈PPO")
        if (algorithm.num_mini_batches, algorithm.num_learning_epochs, storage.num_envs, storage.num_transitions_per_env) != (8, 5, 8192, 24):
            raise ValueError("原PPO存储或40次优化合同不同")
        self.save("initial_training_state.pt", self.training_state())
        originals = {name: getattr(algorithm, name) for name in ("act", "process_env_step", "update")}
        original_returns, original_generator = storage.compute_returns, storage.mini_batch_generator
        self.restore_methods.extend((algorithm, name, method) for name, method in originals.items())
        self.restore_methods.extend(((storage, "compute_returns", original_returns),
                                     (storage, "mini_batch_generator", original_generator)))

        def act(owner, observation):
            self.counts["act"] += 1
            action = originals["act"](observation)

            def capture():
                if self.pending is not None:
                    raise ValueError("前一个原Actor采样尚未进入物理控制")
                self.pending = {"actor_input_history": cpu(observation["policy"][FOCUS]),
                    "actor_mean": cpu(runner.policy.action_mean[FOCUS]), "actor_std": cpu(runner.policy.action_std[FOCUS]),
                    "action": cpu(action[FOCUS])}

            self.observed("act_after", capture)
            return action

        def process(owner, observation, rewards, dones, extras):
            self.counts["process_env_step"] += 1

            def capture():
                update = runner.completed_updates + 1
                if 216 <= update <= 220:
                    fields = ("reward_terms", "success", "failure", "failure_reasons", "pose_ids", "physical_failure_masks")
                    self.rewards.append(cpu({"update": update, "storage_step": storage.step,
                        "control_step": self.direct.backend.control_steps, "reward": rewards, "done": dones,
                        **{key: extras[key] for key in fields}}))

            self.observed("reward_before_storage", capture)
            return originals["process_env_step"](observation, rewards, dones, extras)

        def returns(owner, last_values, gamma, lam, normalize_advantage=True):
            self.counts["returns"] += 1
            if FIRST_UPDATE <= runner.completed_updates + 1 <= LAST_UPDATE:
                self.observed("actual_last_values", lambda: self.capture_last_values(last_values, gamma, lam, normalize_advantage))
            return original_returns(last_values, gamma, lam, normalize_advantage)

        def generator(owner, num_mini_batches, num_epochs=8):
            original = original_generator(num_mini_batches, num_epochs)
            for batch in original:
                if self.active_update is not None:
                    self.observed("actual_minibatch", lambda: self.capture_batch(original, batch))
                yield batch

        def update(owner):
            self.counts["update"] += 1
            number = runner.completed_updates + 1
            self.observed("update_before", lambda: self.before_update(number))
            result = originals["update"]()
            self.observed("update_after", lambda: self.after_update(number, result))
            return result

        algorithm.act, algorithm.process_env_step, algorithm.update = (MethodType(act, algorithm), MethodType(process, algorithm), MethodType(update, algorithm))
        storage.compute_returns, storage.mini_batch_generator = MethodType(returns, storage), MethodType(generator, storage)
        self.optimizer_hooks = [algorithm.optimizer.register_step_pre_hook(self.optimizer_pre),
                                algorithm.optimizer.register_step_post_hook(self.optimizer_post)]

    def capture_last_values(self, last_values, gamma, lam, normalize_advantage):
        self.last_returns = {"last_values": cpu(last_values), "last_observation": cpu(self.runner._observation),
            "gamma": gamma, "lam": lam, "normalize_advantage": normalize_advantage}

    def before_update(self, number):
        self.active_update = number if FIRST_UPDATE <= number <= LAST_UPDATE else None
        if 216 <= number <= 220:
            if len(self.rewards) != 24 or any(row["update"] != number or row["storage_step"] != index for index, row in enumerate(self.rewards)):
                raise ValueError("全部环境奖励记录未覆盖完整原24步rollout")
            self.save(f"updates/{number:06d}/reward_components.pt", {"schema": "ExactPPORewardComponentsV1", "rows": self.rewards})
            self.rewards = []
        if self.active_update is None:
            return
        storage = self.runner.algorithm.storage
        if storage.step != 24 or self.last_returns is None:
            raise ValueError("原storage或lastV覆盖不足")
        names = ("rewards", "actions", "dones", "values", "actions_log_prob", "mu", "sigma", "returns", "advantages")
        payload = {name: cpu(getattr(storage, name)) for name in names}
        payload["observations"] = {key: cpu(value) for key, value in storage.observations.items()}
        payload.update(schema="ExactPPORolloutV1", update=number, source_policy_updates=number - 1,
            layout="time_then_environment", last_return_inputs=self.last_returns,
            raw_gae=cpu(storage.returns - storage.values),
            normalize_advantage_per_mini_batch=self.runner.algorithm.normalize_advantage_per_mini_batch)
        self.save(f"updates/{number:06d}/rollout.pt", payload)
        self.save(f"updates/{number:06d}/before.pt", self.training_state())
        self.batch_number, self.permutation = 0, None
        self.current_batch = None
        self.last_returns = None

    def capture_batch(self, original, batch):
        frame = original.gi_frame
        if frame is None or frame.f_code.co_name != "mini_batch_generator":
            raise ValueError("原minibatch生成器实现不同")
        values = frame.f_locals
        indices, batch_idx = values["indices"], values["batch_idx"]
        epoch, index = values["epoch"], values["i"]
        if (epoch, index) != divmod(self.batch_number, 8) or len(batch) != 10:
            raise ValueError("原40次minibatch顺序不同")
        if self.permutation is None:
            self.permutation = cpu(indices)
            self.save(f"updates/{self.active_update:06d}/permutation.pt", self.permutation)
        same(cpu(indices), self.permutation, "五个epoch使用原同一排列")
        expected = self.permutation[index * 24576:(index + 1) * 24576]
        same(cpu(batch_idx), expected, "原minibatch实际索引")
        for key, tensor in batch[0].items():
            same(tensor, values["observations"][key][batch_idx], "原观测minibatch/" + key)
        for item, name in zip(batch[1:8], ("actions", "values", "advantages", "returns", "old_actions_log_prob", "old_mu", "old_sigma")):
            same(item, values[name][batch_idx], "原minibatch/" + name)
        if batch[8] != (None, None) or batch[9] is not None:
            raise ValueError("原前馈minibatch隐藏状态不同")
        self.current_batch = {"index": self.batch_number, "epoch": epoch, "minibatch": index,
            "indices": cpu(batch_idx), "storage_correspondence_exact": True}
        self.batch_number += 1
        self.counts["yield"] += 1

    def optimizer_pre(self, optimizer, args, kwargs):
        if self.active_update is None:
            return

        def capture():
            self.counts["optimizer_pre"] += 1
            if self.current_batch is None:
                raise ValueError("真实Adam没有对应的原minibatch")
            self.pre_step = {**self.current_batch,
                "gradients": {name: cpu(p.grad) for name, p in self.runner.policy.named_parameters()},
                "parameter_groups": [{key: cpu(value) for key, value in group.items() if key != "params"}
                                     for group in optimizer.param_groups],
                "optimizer_steps": {name: cpu(optimizer.state.get(p, {}).get("step"))
                    for name, p in self.runner.policy.named_parameters()}, "rng": rng_state()}

        self.observed("optimizer_pre", capture)

    def optimizer_post(self, optimizer, args, kwargs):
        if self.active_update is None:
            return

        def capture():
            self.counts["optimizer_post"] += 1
            state = self.training_state()
            self.save(f"updates/{self.active_update:06d}/minibatches/{self.current_batch['index']:02d}.pt",
                {"schema": "ExactPPOOptimizerStepV1", "pre": self.pre_step,
                 "post_policy_sha256": tensor_digest(state["policy"]),
                 "post_optimizer": state["optimizer"], "post_rng": state["rng"]})
            self.pre_step = self.current_batch = None

        self.observed("optimizer_post", capture)

    def after_update(self, number, result):
        if self.active_update is not None:
            if self.batch_number != 40 or self.current_batch is not None:
                raise ValueError("原40次Adam优化证据不完整")
            self.save(f"updates/{number:06d}/after.pt", {**self.training_state(), "completed_update_after_original_update": number, "losses": result})
            self.captured_updates.append(number)
        if 216 <= number <= 220:
            self.save(f"policies/update_{number:06d}.pt", {**self.training_state(), "completed_update_after_original_update": number})
            self.captured_policies.append(number)
        self.active_update = None

    def checkpoint(self, record, runner):
        self.counts["checkpoint"] += 1
        number = runner.completed_updates
        path = self.source / f"checkpoint_{number:06d}.pt"
        if path.exists():
            source_record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if path.stat().st_size != source_record["bytes"] or seal(path)["sha256"] != source_record["sha256"]:
                raise ValueError("原检查点封存改变")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            expected = payload["runner"]["model_state_dict"]
            actual = cpu(runner.policy.state_dict())
            if set(actual) != set(expected):
                raise ValueError("原网络state_dict字段不同")
            for name, value in actual.items():
                same(value, expected[name], f"checkpoint{number}/{name}")
            if record["model_sha256"] != source_record["model_sha256"]:
                raise ValueError("每25更新原存档模型摘要不同")
            self.original_updates.append(number)

    def finalize(self, outcome):
        self.flush_focus()
        if outcome == "completed":
            if self.exact_controls != 5295 or self.original_updates != list(range(25, 201, 25)):
                raise ValueError("原5295输入或八个真实检查点比较未完整通过")
            if self.captured_policies != list(range(216, 221)) or self.captured_updates != list(range(217, 221)):
                raise ValueError("真实故障前策略或PPO更新覆盖不足")
            if self.runner.completed_updates != 221 or self.pending is not None or self.rewards:
                raise ValueError("诊断预算或末端记录不完整")
            if any(self.counts[name] != 160 for name in ("yield", "optimizer_pre", "optimizer_post")):
                raise ValueError("四次PPO的160次真实Adam优化覆盖不足")
        report = {"schema": "ExactPPOObserverCompletionV1", "outcome": outcome, "diagnostic_only": True,
            "exact_source_controls": self.exact_controls, "matched_original_updates": self.original_updates,
            "calls": self.counts, "files": self.files, "sources": self.sources,
            "captured_policy_updates": self.captured_policies, "captured_ppo_updates": self.captured_updates,
            "completed_updates": None if self.runner is None else self.runner.completed_updates}
        write_json(self.output / "observer_completion.json", report)
        return report

    def detach(self):
        for handle in self.optimizer_hooks:
            handle.remove()
        for owner, name, original in reversed(self.restore_methods):
            setattr(owner, name, original)
        self.optimizer_hooks, self.restore_methods = [], []


@contextmanager
def observe_worker(observer, initial_model_sha):
    from policy_switching.training.sources import WORKSPACE_PROFILE, use_training_sources

    use_training_sources({"source_profile": WORKSPACE_PROFILE})
    from recovery.ppo_runner import RecoveryPPORunner
    from university_reproduction.recovery.environment import ComparisonRecoveryEnvironment
    from university_reproduction.recovery import worker

    environment_init, runner_init, checkpoint = ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__, worker.save_checkpoint

    def initialize_environment(direct, *args, **kwargs):
        environment_init(direct, *args, **kwargs)
        observer.observed("environment_init", lambda: observer.attach_environment(direct))

    def initialize_runner(runner, *args, **kwargs):
        runner_init(runner, *args, **kwargs)
        observer.observed("runner_init", lambda: observer.attach_runner(runner, initial_model_sha))

    def save_checkpoint(runner, config, output):
        result = checkpoint(runner, config, output)
        observer.observed("checkpoint_compare", lambda: observer.checkpoint(result, runner))
        return result

    ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__, worker.save_checkpoint = initialize_environment, initialize_runner, save_checkpoint
    try:
        yield observer
    finally:
        ComparisonRecoveryEnvironment.__init__, RecoveryPPORunner.__init__, worker.save_checkpoint = environment_init, runner_init, checkpoint
        observer.detach()
