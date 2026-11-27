from dataclasses import asdict, replace
import math

import torch

from wheelleg_dreamwaq.kinematics.virtual_leg import load_usd_anchor_audit, offset_geometry_from_audit
from wheelleg_dreamwaq.schemas.randomization import FUDAN_STYLE_DOMAIN_RANDOMIZATION_V1, RandomizationProfileV1
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.observations import ActorObservationNoiseV1
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.randomization import WheelLegRandomizationRuntime


PROFILE = "wheel_only_701.v1"
RANDOMIZED_TORQUE_PROFILE = "wheel_only_701.v2"


class _RandomizationDataAdapter:
    def __init__(self, robot):
        self.robot = robot

    def __getattr__(self, name):
        return getattr(self.robot.data, name)

    @property
    def joint_pos_limits(self):
        data = self.robot.data
        return data.joint_pos_limits if hasattr(data, "joint_pos_limits") else data.joint_limits

    @property
    def joint_effort_limits(self):
        data = self.robot.data
        if hasattr(data, "joint_effort_limits"):
            return data.joint_effort_limits
        return self.robot.root_physx_view.get_dof_max_forces().to(data.device)


class RandomizationRobotAdapter:
    def __init__(self, robot):
        self.robot = robot
        self.data = _RandomizationDataAdapter(robot)

    def __getattr__(self, name):
        return getattr(self.robot, name)


def profile_enabled(config: dict) -> bool:
    value = config.get("baseline701_profile")
    if value is not None and value not in (PROFILE, RANDOMIZED_TORQUE_PROFILE):
        raise ValueError("未知701训练配置档")
    return value is not None


def configured_leg_reference(config: dict) -> tuple[float, float, float, float] | None:
    if "leg_reference" not in config:
        return None
    value = config["leg_reference"]
    if (not profile_enabled(config) or not isinstance(value, list) or len(value) != 4
            or any(type(angle) not in (int, float) or not math.isfinite(angle) for angle in value)):
        raise ValueError("腿参考必须为701配置中的四个有限角度")
    return tuple(float(angle) for angle in value)


def nominal_effort_limits(profile: str) -> tuple[float, float]:
    if profile == PROFILE:
        return 20., 2.42
    if profile == RANDOMIZED_TORQUE_PROFILE:
        return 18., 2.42
    raise ValueError("未知701训练配置档")


def randomization_profile(profile: str = PROFILE) -> RandomizationProfileV1:
    nominal_effort_limits(profile)
    bounds = (.95, 1.05) if profile == RANDOMIZED_TORQUE_PROFILE else (1., 1.)
    return replace(FUDAN_STYLE_DOMAIN_RANDOMIZATION_V1, effort_limit_scale_range=bounds)


def create_randomization(env) -> WheelLegRandomizationRuntime:
    audit = load_usd_anchor_audit()
    geometries = tuple(offset_geometry_from_audit(audit["legs"][side]) for side in ("left", "right"))
    wheel_bodies, _ = env.robot.find_bodies(["jwheel_left", "jwheel_right"], preserve_order=True)
    arguments = dict(
        profile=randomization_profile(env.cfg.baseline701_profile), master_seed=env.cfg.seed, device=env.device,
        num_envs=env.num_envs, robot=RandomizationRobotAdapter(env.robot), controlled_joint_ids=env._control_joint_ids,
        leg_joint_ids=env._leg_joint_ids, wheel_body_ids=wheel_bodies,
        q_nominal=env._q_reference[env._control_state_indices[:4]],
    )
    if env.cfg.control_profile is not None:
        from .serial_randomization import SerialRandomizationRuntime

        runtime = SerialRandomizationRuntime(**arguments, geometry=env.serial_geometry,
                                             actuator_profile=getattr(env.cfg, "actuator_profile", None))
    else:
        runtime = WheelLegRandomizationRuntime(**arguments, geometries=geometries, soft_leg_limit=.95)
    indices = env._control_joint_ids
    explicit = getattr(env.cfg, "actuator_profile", None) is not None
    for actual, expected in (
        (env.robot.root_physx_view.get_dof_stiffnesses()[:, indices],
         torch.zeros_like(runtime.realized_stiffness) if explicit else runtime.realized_stiffness),
        (env.robot.root_physx_view.get_dof_dampings()[:, indices],
         torch.zeros_like(runtime.realized_damping) if explicit else runtime.realized_damping),
        (env.robot.root_physx_view.get_dof_max_forces()[:, indices], runtime.realized_effort_limit),
    ):
        if not torch.allclose(actual.to(expected.device), expected, atol=1e-5, rtol=0):
            raise RuntimeError("PhysX实际PD或力矩上限与随机化结果不符")
    materials = env.robot.root_physx_view.get_material_properties()
    for start, end in runtime.wheel_shape_spans:
        expected = runtime.wheel_friction[:, None, None].expand(-1, end - start, 2)
        if not torch.equal(materials[:, start:end, :2], expected):
            raise RuntimeError("PhysX实际双轮摩擦与随机化结果不符")
    return runtime


def randomization_contract(runtime: WheelLegRandomizationRuntime, profile: str = PROFILE) -> dict:
    if runtime.profile != randomization_profile(profile):
        raise ValueError("随机化运行时与配置档不符")
    result = {"version": profile, "profile": asdict(runtime.profile),
            "environment_leg_reference": runtime.q_reference.cpu().tolist(),
            "wheel_friction": runtime.wheel_friction.cpu().tolist(),
            "actor_noise_rng": "learner_torch_rng_checkpointed",
            "kp_scale": runtime.kp_scale.cpu().tolist(), "kd_scale": runtime.kd_scale.cpu().tolist(),
            "effort_limit_scale_range": list(runtime.profile.effort_limit_scale_range),
            "effort_limit_scale": runtime.effort_limit_scale.cpu().tolist(),
            "realized_effort_limit": runtime.realized_effort_limit.cpu().tolist(),
            "realized_stiffness": runtime.realized_stiffness.cpu().tolist(),
            "realized_damping": runtime.realized_damping.cpu().tolist(),
            "physx_readback_verified": True}
    if runtime.audit["closed_chain_sampling"].get("version") == "usd_serial_reference.v1":
        result["reference_sampling"] = runtime.audit["closed_chain_sampling"]
    if getattr(runtime, "actuator_profile", None) is not None:
        result["actuator_profile"] = runtime.actuator_profile
        result["gain_application"] = "explicit_software_pd_native_physx_zero"
    return result


def sample_actor_noise(count: int, device) -> ActorObservationNoiseV1:
    profile = randomization_profile()

    def noise(width, magnitude):
        return (torch.rand((count, width), device=device) * 2. - 1.) * magnitude

    return ActorObservationNoiseV1(
        noise(3, profile.angular_velocity_noise_rad_s), noise(3, profile.projected_gravity_noise),
        noise(4, profile.leg_position_noise_rad), noise(6, profile.joint_velocity_noise_rad_s),
    )
