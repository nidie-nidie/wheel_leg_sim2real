import torch

from wheelleg_dreamwaq.kinematics.virtual_leg import virtual_leg_from_body_vector, wrap_to_pi
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.randomization import WheelLegRandomizationRuntime


def sample_serial_references(*, count, q_nominal, hard_limits, geometry, profile, generator, device):
    nominal = q_nominal.to(device=device, dtype=torch.float32)
    limits = hard_limits.to(device=device, dtype=torch.float32)
    if nominal.shape != (4,) or limits.shape != (4, 2) or count < 1:
        raise ValueError("串联参考要求四个标称角和四对真实限位")
    nominal_vectors = geometry.wheel_vectors(nominal[None])
    nominal_length, nominal_phi = virtual_leg_from_body_vector(nominal_vectors)
    result = nominal.repeat(count, 1)
    unresolved = torch.arange(count, device=device)
    candidates_total = 0
    rejected = {key: 0 for key in ("non_finite", "hard_limit", "fk_invalid", "length_delta",
                                   "phi0_delta", "lr_phi0_delta")}
    attempts = 0
    for attempt in range(1, profile.joint_reference_resample_limit + 1):
        if unresolved.numel() == 0:
            break
        attempts = attempt
        offsets = torch.rand((len(unresolved), 4), generator=generator, device="cpu")
        low, high = profile.leg_reference_offset_range_rad
        candidates = nominal + (low + offsets * (high - low)).to(device)
        vectors = geometry.wheel_vectors(candidates)
        length, phi = virtual_leg_from_body_vector(vectors)
        checks = {
            "non_finite": torch.isfinite(candidates).all(-1) & torch.isfinite(vectors).all(dim=(-2, -1)),
            "hard_limit": ((candidates >= limits[:, 0]) & (candidates <= limits[:, 1])).all(-1),
            "fk_invalid": (length > .05).all(-1),
            "length_delta": ((length - nominal_length).abs() <= profile.max_leg_length_delta_m).all(-1),
            "phi0_delta": (wrap_to_pi(phi - nominal_phi).abs() <= profile.max_leg_phi0_delta_rad).all(-1),
            "lr_phi0_delta": wrap_to_pi(phi[:, 0] - phi[:, 1]).abs() <= profile.max_lr_phi0_delta_rad,
        }
        accepted = torch.ones(len(unresolved), device=device, dtype=torch.bool)
        for key, valid in checks.items():
            rejected[key] += int((~valid).sum())
            accepted &= valid
        candidates_total += len(candidates)
        result[unresolved[accepted]] = candidates[accepted]
        unresolved = unresolved[~accepted]
    if unresolved.numel():
        raise ValueError(f"串联参考采样未满足真实几何条件：env={unresolved[:8].tolist()}, rejected={rejected}")
    return result, {"version": "usd_serial_reference.v1", "candidate_count": candidates_total,
                    "accepted_count": count, "acceptance_rate": count / candidates_total,
                    "max_attempts": attempts, "rejection_counts": rejected}


class SerialRandomizationRuntime(WheelLegRandomizationRuntime):
    def __init__(self, *, profile, master_seed, device, num_envs, robot, controlled_joint_ids,
                 leg_joint_ids, wheel_body_ids, q_nominal, geometry, actuator_profile=None):
        if not profile.enabled:
            raise ValueError("串联实验要求显式启用随机化")
        self.profile, self.master_seed = profile, int(master_seed)
        self.device, self.num_envs = torch.device(device), int(num_envs)
        self.robot = robot
        self.actuator_profile = actuator_profile
        self.controlled_joint_ids = list(controlled_joint_ids)
        self.leg_joint_ids = list(leg_joint_ids)
        self.wheel_body_ids = list(wheel_body_ids)
        self._generators = self._create_generators()
        self.q_reference, reference_audit = sample_serial_references(
            count=self.num_envs, q_nominal=q_nominal,
            hard_limits=robot.data.joint_pos_limits[0, self.leg_joint_ids], geometry=geometry,
            profile=profile, generator=self._generators["joint_reference_rng"], device=self.device)
        self.reference_offset = self.q_reference - q_nominal.to(self.device)
        self._sample_process_parameters()
        self._apply_wheel_materials()
        self._apply_actuator_parameters()
        self._audit = self._build_audit(reference_audit)

    def _apply_actuator_parameters(self):
        if self.actuator_profile is None:
            return super()._apply_actuator_parameters()
        from .pace_actuator import ProvisionalPaceActuator
        from .pace_response import PACE_PROFILE

        if self.actuator_profile != PACE_PROFILE:
            raise ValueError("未知串联执行器配置")
        zeros = torch.zeros_like(self.realized_stiffness)
        self.robot.write_joint_stiffness_to_sim(zeros, joint_ids=self.controlled_joint_ids)
        self.robot.write_joint_damping_to_sim(zeros, joint_ids=self.controlled_joint_ids)
        self.robot.write_joint_effort_limit_to_sim(self.realized_effort_limit, joint_ids=self.controlled_joint_ids)
        canonical = {joint_id: index for index, joint_id in enumerate(self.controlled_joint_ids)}
        for name in ("legs", "wheels"):
            actuator = self.robot.actuators[name]
            if not isinstance(actuator, ProvisionalPaceActuator):
                raise TypeError("PACE配置必须使用明确的显式响应执行器")
            columns = [canonical[self.robot.joint_names.index(joint)] for joint in actuator.joint_names]
            actuator.stiffness.copy_(self.realized_stiffness[:, columns])
            actuator.damping.copy_(self.realized_damping[:, columns])
            actuator.effort_limit.copy_(self.realized_effort_limit[:, columns])
            actuator.effort_limit_sim.copy_(self.realized_effort_limit[:, columns])
