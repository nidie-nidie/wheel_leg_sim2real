from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from supermimic_isaac.control_profile import SERIAL_JOINTS, SERIAL_REFERENCE
from supermimic_isaac.asset_profile import PROFILE, profile_asset_path
from supermimic_isaac.pace_actuator import ProvisionalPaceActuatorCfg
from wheelleg_dreamwaq.assets.wheelleg import WHEELLEG_CFG
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.env_cfg import GroundPlaneCfg

from .contracts import RecoveryContractV2
from .single_pose_rewards import default_nonwheel_support_penalty_config


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SINGLE_POSE_VERSION = "single_pose.v2"
JOINTS = tuple(SERIAL_JOINTS)
REFERENCE = tuple(SERIAL_REFERENCE)
EFFORT_LIMITS = (18.0, 18.0, 18.0, 18.0, 2.42, 2.42)


def load_pose(path: str | Path) -> dict:
    pose = json.loads(Path(path).read_text(encoding="utf-8"))
    if pose.get("schema_version") != "SinglePoseRecoveryStateV1":
        raise ValueError("单姿态重置文件版本无效")
    names = pose["joint_names"]
    if len(names) != 26 or len(set(names)) != 26 or not set(JOINTS) <= set(names):
        raise ValueError("单姿态必须保存全部26关节及六个主动关节")
    if len(pose["body_names"]) != 27 or len(set(pose["body_names"])) != 27 or "base_link" not in pose["body_names"]:
        raise ValueError("单姿态必须保存全部27刚体")
    body_poses = pose["body_poses_xyzw"]
    if (len(body_poses) != 27 or any(len(row) != 7 for row in body_poses)
            or not all(math.isfinite(value) for row in body_poses for value in row)):
        raise ValueError("单姿态完整刚体位姿必须为27×7有限数值")
    for key in ("joint_positions", "joint_velocities"):
        if len(pose[key]) != 26 or not all(math.isfinite(v) for v in pose[key]):
            raise ValueError(f"单姿态 {key} 维度或数值无效")
    root = pose["root_state_wxyz"]
    if len(root) != 13 or not all(math.isfinite(v) for v in root):
        raise ValueError("单姿态根状态必须为13个有限数值")
    if abs(sum(v * v for v in root[3:7]) - 1.0) > 1e-5:
        raise ValueError("单姿态根状态四元数必须为单位WXYZ")
    if max(abs(v) for v in [*root[7:], *pose["joint_velocities"]]) > 1e-8:
        raise ValueError("本任务初态必须来自实际静置状态")
    if (pose.get("history_source") != "reset_padding_current_physical_observation"
            or pose.get("prior_action_count") != 0 or len(pose["source_sha256"]) != 64):
        raise ValueError("单姿态源身份或历史初始化声明无效")
    return pose


@configclass
class SinglePoseEnvCfg(DirectRLEnvCfg):
    seed = 42011
    decimation = 4
    episode_length_s = 8.0
    is_finite_horizon = True
    action_space = 6
    observation_space = 110
    state_space = 34
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4, device="cuda:0")
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8, env_spacing=2.0, replicate_physics=True)
    robot_cfg = WHEELLEG_CFG.copy()
    ground = GroundPlaneCfg()
    config: dict = {}


def build_single_pose_cfg(config: dict, *, gate_config: dict | None = None) -> SinglePoseEnvCfg:
    if config.get("schema_version") != "SinglePoseRecoveryConfigV2" or config.get("world_model") is not False:
        raise ValueError("单姿态配置必须明确使用真实仿真PPO")
    if config.get("nonwheel_support_penalty") != default_nonwheel_support_penalty_config():
        raise ValueError("单姿态非轮承重惩罚配置与任务版本不同")
    mit_control = config.get("mapped_response_profile") == "actual_mit_velocity_20261124"
    expected_actuator_profile = "actual_mit_velocity_20261124" if mit_control else "pace_provisional_serial.v1"
    if (config.get("control_profile") != "serial_position.v1"
            or config.get("actuator_profile") != expected_actuator_profile
            or config.get("asset_profile") != "joint_limits_mass_20261119.v1"):
        raise ValueError("单姿态配置的资产、控制或PACE身份无效")
    if (tuple(config["contract"]["q_nominal"]) != REFERENCE
            or tuple(config["contract"]["effort_limits"]) != EFFORT_LIMITS):
        raise ValueError("单姿态主动参考角或实际力矩能力不符合约定")
    expected_contract = asdict(RecoveryContractV2())
    expected_contract.update(schema_version="SinglePoseRecoveryPhysicsV1", q_nominal=list(REFERENCE),
                             effort_limits=list(EFFORT_LIMITS), actor_hidden_dims=[256, 128, 64],
                             critic_hidden_dims=[256, 128, 64])
    if mit_control:
        expected_contract.update(leg_kp=19.902319902319903, leg_kd=.5995115995115995, wheel_kd=0.)
    if config["contract"] != expected_contract:
        raise ValueError("单姿态配置中的奖励、观测或执行器标量与实现不同")
    expected_physics = {"dt": .005, "decimation": 4, "solver": "PGS", "position_iterations": 96,
                        "velocity_iterations": 4, "episode_control_steps": 400,
                        "max_loop_error_m": .005, "maximum_ground_penetration_m": .01}
    if config["physics"] != expected_physics:
        raise ValueError("单姿态物理配置不符合已复核的固定任务")
    if config["limit_penalty"] != {"buffer_deg": 5.0, "weight_per_second": 10.0}:
        raise ValueError("单姿态限位缓冲惩罚不符合约定")
    if config["randomization"] != {"friction_range": [.6, 1.4], "gain_range": [.95, 1.05],
                                   "effort_range": [.95, 1.0], "initial_pose_randomization": False}:
        raise ValueError("单姿态随机化范围不符合约定")
    transmission = config.get("motor_transmission", "none")
    if transmission not in ("none", "chassis_mapped_ideal", "chassis_mapped_legacy_pace", "chassis_mit_velocity"):
        raise ValueError("单姿态传动模式无效")
    if transmission != "none":
        gate_path = Path(config.get("mapped_gate", ""))
        if not gate_path.is_absolute():
            gate_path = WORKSPACE_ROOT / gate_path
        if not gate_path.is_file():
            raise ValueError("单姿态mapped训练必须提供已通过的物理门禁报告")
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        is_mit = transmission == "chassis_mit_velocity"
        if is_mit:
            from policy_switching.training.mit_gate import validate_mit_gate

            validate_mit_gate(config if gate_config is None else gate_config, gate, "recovery")
        if not is_mit and (gate.get("schema_version") != "MappedEnvironmentPreflightV1"
                or gate.get("accepted") is not True
                or gate.get("motor_transmission") != transmission
                or gate.get("finite") is not True
                or float(gate.get("maximum_virtual_work_residual_w", float("inf"))) > 1e-3
                or float(gate.get("maximum_loop_error_m", float("inf"))) > .005
                or int(gate.get("control_steps", 0)) < 20):
            raise ValueError("单姿态mapped物理门禁未通过")
        expected_gate_sha = config.get("mapped_gate_sha256")
        if expected_gate_sha and hashlib.sha256(gate_path.read_bytes()).hexdigest() != expected_gate_sha:
            raise ValueError("单姿态mapped门禁文件摘要与配置不一致")
        expected_geometry_sha = config.get("mapped_geometry_sha256")
        actual_geometry_sha = gate.get("metadata", {}).get("transmission_geometry", {}).get("model_sha256")
        if not is_mit and expected_geometry_sha and actual_geometry_sha != expected_geometry_sha:
            raise ValueError("单姿态mapped门禁几何摘要与配置不一致")
        response_profile = config.get("mapped_response_profile", "legacy")
        if response_profile not in ("legacy", "actual_motor_proxy_20261124", "actual_mit_velocity_20261124"):
            raise ValueError("单姿态mapped响应配置无效")
        if response_profile == "actual_motor_proxy_20261124":
            metadata = gate.get("metadata", {})
            if (metadata.get("mapped_response_profile") != response_profile
                    or metadata.get("pace_contract", {}).get("model_sha256") != config.get("pace_model_sha256")
                    or gate.get("physical_failure_terminations") != 0):
                raise ValueError("实际轴PACE必须先通过相同模型的真实物理门禁")
    expected_success = {"height_m": .2, "height_tolerance_m": .02, "tilt_deg": 10., "xy_speed_m_s": .1,
                        "angular_speed_rad_s": .5, "wheel_support_n": 1., "nonwheel_weight_fraction": .05,
                        "hold_steps": 50}
    if config["success"] != expected_success:
        raise ValueError("单姿态成功条件与已复核设计不同")
    if type(config["num_envs"]) is not int or config["num_envs"] <= 0 or type(config["seed"]) is not int:
        raise ValueError("单姿态环境数量或随机种子无效")
    pose = load_pose(config["pose_path"])
    profile_asset_path(PROFILE)
    cfg = SinglePoseEnvCfg()
    cfg.config = deepcopy(config)
    cfg.seed = config["seed"]
    cfg.scene.num_envs = config["num_envs"]
    cfg.sim.device = config["device"]
    cfg.log_dir = config["run_dir"]
    cfg.sim.physx.solver_type = 0
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**23
    cfg.sim.physx.gpu_max_rigid_patch_count = 2**20
    cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**22
    cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**25
    cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**22
    cfg.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        friction_combine_mode="multiply", restitution_combine_mode="multiply")
    ground_width = max(100.0, 2.0 * math.ceil(math.sqrt(cfg.scene.num_envs)) * cfg.scene.env_spacing + 10.0)
    cfg.ground.spawn.size = (ground_width, ground_width, .10)
    cfg.robot_cfg = WHEELLEG_CFG.copy()
    asset = Path(config.get("asset_path", WORKSPACE_ROOT / "dreamwaq_supermimic_official/assets/limited_mass_robot.usda"))
    if not asset.is_file():
        raise FileNotFoundError(asset)
    cfg.robot_cfg.spawn.usd_path = str(asset.resolve())
    cfg.robot_cfg.spawn.activate_contact_sensors = True
    cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions = False
    cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = 96
    cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count = 4
    cfg.robot_cfg.soft_joint_pos_limit_factor = 1.0
    cfg.robot_cfg.init_state.pos = tuple(pose["root_state_wxyz"][:3])
    cfg.robot_cfg.init_state.rot = tuple(pose["root_state_wxyz"][3:7])
    cfg.robot_cfg.init_state.lin_vel = tuple(pose["root_state_wxyz"][7:10])
    cfg.robot_cfg.init_state.ang_vel = tuple(pose["root_state_wxyz"][10:13])
    cfg.robot_cfg.init_state.joint_pos = dict(zip(pose["joint_names"], pose["joint_positions"]))
    cfg.robot_cfg.init_state.joint_vel = dict(zip(pose["joint_names"], pose["joint_velocities"]))
    passive = [name for name in pose["joint_names"] if name not in JOINTS]
    cfg.robot_cfg.actuators = {
        "legs": ProvisionalPaceActuatorCfg(joint_names_expr=list(JOINTS[:4]), stiffness=120., damping=4.,
            effort_limit=18., effort_limit_sim=18., velocity_limit_sim=1e6, armature=.05,
            friction=0.),
        "wheels": ProvisionalPaceActuatorCfg(joint_names_expr=list(JOINTS[4:]), stiffness=0., damping=.6,
            effort_limit=2.42, effort_limit_sim=2.42, velocity_limit_sim=1e6, armature=.05,
            friction=0.),
        "passive": ImplicitActuatorCfg(joint_names_expr=passive, stiffness=0., damping=0.,
            effort_limit_sim=18., velocity_limit_sim=1e6, armature=.005,
            friction=0.),
    }
    return cfg


build_env_cfg = build_single_pose_cfg
