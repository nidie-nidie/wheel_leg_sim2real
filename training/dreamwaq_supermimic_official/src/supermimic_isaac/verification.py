from __future__ import annotations

import hashlib
import math
from dataclasses import fields
from pathlib import Path

import torch
from tensordict import TensorDict

from supermimic.representations import GenCoordRepresentation

from .artifacts import export_policy, write_json
from .policy import AuxiliaryBatch, auxiliary_batch_from_replay
from .task import actor_observation, append_history, standing_reward, termination


def _auxiliary_reference(policy, batch: AuxiliaryBatch) -> dict[str, torch.Tensor]:
    encoding = policy.cenet.encode(batch.history)
    z = policy.cenet.sample_context(encoding.context_mu, encoding.context_logvar, batch.epsilon)
    prediction = policy.cenet.decode(z, encoding.estimated_velocity, batch.action)
    return {
        "cenet_velocity": (encoding.estimated_velocity - batch.velocity_target).square().mean(),
        "cenet_reconstruction": (
            (prediction - batch.next_proprio).square() * batch.reconstruction_mask
        ).sum() / (batch.reconstruction_mask.sum() * 16).clamp_min(1),
        "cenet_kl": -.5 * (
            1. + encoding.context_logvar - encoding.context_mu.square() - encoding.context_logvar.exp()
        ).mean(),
    }


def _real_batches(runner):
    cfg = runner.world_model_learner.cfg
    return (runner.replay_buffer.sample(cfg.horizon, cfg.batch_size) for _ in range(cfg.num_batches))


def _finite_parameters(runner) -> None:
    for name in ("dynamics", "representation", "policy", "critic"):
        for value in getattr(runner, name).state_dict().values():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise FloatingPointError(f"学习验证发现非有限参数：{name}")


def _tensor_digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _periodic_reference(state: torch.Tensor) -> torch.Tensor:
    q = state[..., 10:36]
    phase = torch.stack((q[..., 4].sin(), q[..., 4].cos(), q[..., 5].sin(), q[..., 5].cos()), -1)
    return torch.cat((state[..., :10], q[..., :4], q[..., 6:], phase, state[..., 36:]), -1)


def _decoded_reference(state: torch.Tensor) -> torch.Tensor:
    left = torch.atan2(state[..., 34:35], state[..., 35:36])
    right = torch.atan2(state[..., 36:37], state[..., 37:38])
    return torch.cat((state[..., :10], state[..., 10:14], left, right,
                      state[..., 14:34], state[..., 38:]), -1)


def _official_equivalence(runner) -> dict:
    data = runner.replay_buffer.sample(8, 32)
    state, action, context = data["state"], data["action"], data["sim_ctx"][:, 0]
    representation = runner.representation
    original = GenCoordRepresentation(26, runner.task.q_reference)
    original.dt, original.substep_coeff = runner.task.dt, 5. / 8.
    dynamics = runner.dynamics
    with torch.no_grad():
        # 官方TorchScript函数完成预热后再比较两条计算路径。
        for _ in range(6):
            warm_rep = representation.represent(state)
            runner.world_model_learner._rollout(warm_rep[:, 0], action, state[:, 0, :7], context)
        represented = representation.represent(state)
        direct = original.represent(state)
        direct_encoded = _periodic_reference(direct)
        torch.testing.assert_close(represented, direct_encoded, atol=0., rtol=0.)
        predicted_representations, predicted_auxiliary = runner.world_model_learner._rollout(
            represented[:, 0], action, state[:, 0, :7], context
        )
        direct_rep, direct_aux = direct_encoded[:, 0], state[:, 0, :7]
        direct_predictions, direct_auxiliary = [], []
        for step in range(7):
            prediction = dynamics.mlp(torch.cat((
                dynamics.state_normalizer(direct_rep),
                dynamics.action_normalizer(dynamics.proc(action[:, step])), context,
            ), dim=-1))
            direct_aux, following = original.apply_prediction(
                direct_aux, _decoded_reference(direct_rep), prediction, runner.task.dt,
            )
            direct_rep = _periodic_reference(following)
            direct_predictions.append(direct_rep)
            direct_auxiliary.append(direct_aux)
        direct_predictions = torch.stack(direct_predictions, 1)
        direct_auxiliary = torch.stack(direct_auxiliary, 1)
        torch.testing.assert_close(predicted_representations, direct_predictions, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(predicted_auxiliary, direct_auxiliary, atol=1e-6, rtol=1e-6)
        actual_loss, actual_groups = runner.world_model_learner._compute_losses(
            predicted_representations, predicted_auxiliary, represented[:, 1:], state[:, 1:, :7],
        )
        predicted_blocks = original.loss_blocks(_decoded_reference(direct_predictions), direct_auxiliary)
        true_blocks = original.loss_blocks(direct[:, 1:], state[:, 1:, :7])
        for blocks, encoded in ((predicted_blocks, direct_predictions), (true_blocks, direct_encoded[:, 1:])):
            blocks["joint_pos"] = encoded[..., 10:34]
            blocks["wheel_phase"] = encoded[..., 34:38]
        squared = {name: (predicted_blocks[name] - true_blocks[name]).square() for name in predicted_blocks}
        direct_groups = torch.stack([value.mean() for value in squared.values()])
        weights = runner.world_model_learner.loss_group_weights
        direct_loss = sum(value.sum() * weights[name] for name, value in squared.items()) / sum(
            value.numel() for value in squared.values()
        )
        torch.testing.assert_close(actual_groups, direct_groups, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(actual_loss, direct_loss, atol=1e-6, rtol=1e-6)
        full = representation.reconstruct_full_state(
            representation.extract_aux_state(state), represented,
        )
        keep = [index for index in range(65) if index not in (11, 12)]
        torch.testing.assert_close(full[..., keep], state[..., keep], atol=2e-5, rtol=2e-5)
        full_phase = torch.stack((full[..., 11:13].sin(), full[..., 11:13].cos()), -1)
        state_phase = torch.stack((state[..., 11:13].sin(), state[..., 11:13].cos()), -1)
        torch.testing.assert_close(full_phase, state_phase, atol=2e-6, rtol=2e-6)
        assert representation.rep_state_dim == 64 and dynamics.state_normalizer._mean.shape[-1] == 64
        assert runner.critic[0].in_features == 78
    return {
        "real_windows": 32, "records_per_window": 8, "predicted_steps": 7, "jit_warmup_calls": 6,
        "representation_max_error": (represented - direct_encoded).abs().max().item(),
        "integrator_max_error": (predicted_representations - direct_predictions).abs().max().item(),
        "auxiliary_max_error": (predicted_auxiliary - direct_auxiliary).abs().max().item(),
        "loss_error": (actual_loss - direct_loss).abs().item(),
        "reconstruction_max_error": (full[..., keep] - state[..., keep]).abs().max().item(),
        "wheel_phase_reconstruction_max_error": (full_phase - state_phase).abs().max().item(),
        "representation_dim": 64, "critic_dim": 78, "periodic_wheel_loss": True,
    }


def _gradient_checks(runner) -> dict:
    real, _ = runner.replay_buffer.sample_causal(5, 1)
    current = real[:, -1]
    state = current["state"].detach()
    history = real["actor_obs"].detach()
    representation = runner.representation
    rep = representation.represent(state).detach()
    auxiliary = representation.extract_aux_state(state).detach()
    center = current["action"].detach()
    epsilon = .002

    def objective(action, include_control):
        next_aux, next_rep = runner.dynamics(rep, action, auxiliary, current["sim_ctx"])
        full = representation.reconstruct_full_state(next_aux, next_rep)
        if not include_control:
            return full[:, :3].sum() + .01 * full[:, 33:39].sum()
        observation = actor_observation(full, current["command"], action, runner.task)
        following = append_history(history, observation)
        actor_output = runner.policy(TensorDict({"history": following}, batch_size=[1]))
        reward = standing_reward(full, action, current["prev_action"], runner.task)
        return 100. * reward.sum() + 2. * actor_output.sum() + .25 * observation[:, :19].sum()

    checks = {}
    for name, include_control in (("dynamics", False), ("dynamics_reward_observation_cenet_actor", True)):
        action = center.clone().requires_grad_(True)
        analytic = torch.autograd.grad(objective(action, include_control), action)[0]
        finite = torch.empty_like(analytic)
        with torch.no_grad():
            for column in range(6):
                plus, minus = center.clone(), center.clone()
                plus[:, column] += epsilon
                minus[:, column] -= epsilon
                finite[:, column] = (
                    objective(plus, include_control) - objective(minus, include_control)
                ) / (2. * epsilon)
        if not torch.isfinite(analytic).all() or not torch.isfinite(finite).all():
            raise FloatingPointError(f"{name}反传或有限差分非有限")
        error = (analytic - finite).abs()
        if not (error <= .002 + .05 * finite.abs()).all():
            raise AssertionError(f"{name}有限差分不一致：analytic={analytic.tolist()}, finite={finite.tolist()}")
        checks[name] = {
            "analytic": analytic.squeeze(0).tolist(), "finite_difference": finite.squeeze(0).tolist(),
            "max_absolute_error": error.max().item(), "epsilon": epsilon,
            "gradient_nonzero": bool((analytic.abs() > 1e-10).any()),
        }

    angles = state.new_tensor([0., math.pi, .65 - .0001, .65 + .0001], requires_grad=True)
    mathematical_states = state.expand(4, 65).clone()
    quaternion = torch.stack((torch.cos(angles / 2), torch.sin(angles / 2),
                              torch.zeros_like(angles), torch.zeros_like(angles)), dim=-1)
    mathematical_states = torch.cat((
        mathematical_states[:, :2], mathematical_states.new_full((4, 1), .2),
        quaternion, mathematical_states[:, 7:],
    ), dim=-1)
    episode_step = torch.full((4,), 30, device=runner.device, dtype=torch.int64)
    probability = termination(mathematical_states, episode_step, runner.task, soft=True)
    derivative = torch.autograd.grad(probability.sum(), angles)[0]
    if not torch.isfinite(derivative).all() or not probability[2] < probability[3]:
        raise AssertionError("正立、倒立或阈值附近的软终止不合法")
    grace_probability = termination(mathematical_states, episode_step * 0, runner.task, soft=True)
    if (grace_probability != 0).any():
        raise AssertionError("宽限期内存在软物理终止")
    checks["termination_deterministic_math"] = {
        "angles": angles.detach().tolist(), "probability": probability.detach().tolist(),
        "derivative": derivative.detach().tolist(), "all_finite": True,
        "deterministic_math_only": True,
    }
    return checks


def verify_learning(runner, output_dir: Path) -> dict:
    if runner.device.type != "cuda":
        raise RuntimeError("学习工程验收必须使用真实CUDA")
    if runner.replay_buffer.num_transitions < 8:
        raise ValueError("真实Replay不足8步，不能验证官方窗口")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "complete": False, "quality_acceptance": False, "task_signature": runner.task.task_signature,
        "real_control_steps": dict(runner.counters), "verification_extra_updates": {
            "world_model": 0, "actor": 0, "critic": 0,
        },
    }
    destination = output_dir / "learning_verification.json"
    write_json(destination, report)
    for _ in range(4):
        if (runner.world_model_learner._captured_update._graph is not None
                and runner.policy_learner._captured_update._graph is not None):
            break
        runner.world_model_learner.update(_real_batches(runner))
        runner.policy.prepare_auxiliary(auxiliary_batch_from_replay(
            runner.replay_buffer, runner.policy.auxiliary_batch_size,
        ))
        runner.policy_learner.update()
        report["verification_extra_updates"]["world_model"] += 10
        report["verification_extra_updates"]["actor"] += 1
        report["verification_extra_updates"]["critic"] += 20
    if (runner.world_model_learner._captured_update._graph is None
            or runner.policy_learner._captured_update._graph is None):
        raise AssertionError("官方CUDA Graph未完成捕获")
    report["official_cuda_graphs_captured"] = True
    report["official_equivalence"] = _official_equivalence(runner)
    report["gradient_checks"] = _gradient_checks(runner)
    write_json(destination, report)

    policy = runner.policy
    buffer_pointers = {field.name: getattr(policy, "_aux_" + field.name).data_ptr() for field in fields(AuxiliaryBatch)}
    std_pointers = [normalizer._std.data_ptr() for normalizer in runner.dynamics.normalizers()]
    previous_digest = None
    rounds = []
    for round_index in range(2):
        batch = auxiliary_batch_from_replay(runner.replay_buffer, policy.auxiliary_batch_size)
        batch_digest = _tensor_digest(batch.history)
        if batch_digest == previous_digest:
            raise AssertionError("两次辅助监督必须来自不同真实采样批量")
        previous_digest = batch_digest
        window = runner.replay_buffer.sample(8, 32)
        runner.world_model_learner.update_normalization(window["state"], window["action"])
        runner.world_model_learner.update(_real_batches(runner))
        with torch.no_grad():
            expected = {name: value.clone() for name, value in _auxiliary_reference(policy, batch).items()}
            policy.prepare_auxiliary(batch)
            accumulated = sum(policy.auxiliary_loss() for _ in range(32))
            expected_total = sum(expected.values())
            torch.testing.assert_close(accumulated, expected_total, atol=2e-6, rtol=2e-5)
        policy.prepare_auxiliary(batch)
        before_weight = policy.cenet.encoder[0].weight.detach().clone()
        observed = runner.policy_learner.update()
        torch.cuda.synchronize(runner.device)
        errors, actual = {}, {}
        for name, reference in expected.items():
            actual[name] = observed["Policy/" + name].detach().clone()
            torch.testing.assert_close(actual[name], reference, atol=2e-5, rtol=2e-4)
            errors[name] = (actual[name] - reference).abs().item()
        if buffer_pointers != {field.name: getattr(policy, "_aux_" + field.name).data_ptr() for field in fields(AuxiliaryBatch)}:
            raise AssertionError("CUDA Graph辅助输入缓冲地址变化")
        if std_pointers != [normalizer._std.data_ptr() for normalizer in runner.dynamics.normalizers()]:
            raise AssertionError("CUDA Graph归一化标准差缓冲地址变化")
        parameter_change = (policy.cenet.encoder[0].weight.detach() - before_weight).abs().max().item()
        if not parameter_change > 0:
            raise AssertionError("真实辅助监督更新未改变CENet参数")
        _finite_parameters(runner)
        rounds.append({
            "round": round_index, "batch_history_sha256": batch_digest,
            "batch_size": batch.history.shape[0], "cuda_graph_replay": True,
            "reference": {name: value.item() for name, value in expected.items()},
            "observed": {name: value.item() for name, value in actual.items()},
            "absolute_errors": errors, "accumulated_auxiliary_error": (accumulated - expected_total).abs().item(),
            "cenet_max_parameter_change": parameter_change,
            "buffer_addresses_unchanged": True, "normalizer_addresses_unchanged": True,
        })
        report["verification_extra_updates"]["world_model"] += 10
        report["verification_extra_updates"]["actor"] += 1
        report["verification_extra_updates"]["critic"] += 20
        report["auxiliary_cuda_replay"] = rounds
        write_json(destination, report)
    report["policy_export"] = export_policy(
        output_dir / "actor.ts", policy, runner.task, runner.last_history[:32].flatten(1),
    )
    report["complete"] = True
    write_json(destination, report)
    return report
