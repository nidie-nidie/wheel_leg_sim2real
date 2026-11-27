import hashlib
import json
import math

from policy_switching.contracts import ROOT, digest


def implementation_identity():
    from .mapped_control import DEFAULT_GEOMETRY

    files = ("policy_switching/training/mit_control.py", "policy_switching/training/mit_gate.py",
             "policy_switching/training/mapped_control.py", "policy_switching/training/environment.py",
             "policy_switching/training/sources.py", "policy_switching/training/config.py",
             "policy_switching/training/verify_mit_environment.py",
             "policy_switching/motor_transmission/geometry.py",
             "dreamwaq_supermimic_official/src/supermimic_isaac/mit_velocity_response.py",
             "wheelleg_dreamwaq/training/recovery/single_pose_env.py",
             "wheelleg_dreamwaq/training/recovery/single_pose_config.py",
             "wheelleg_dreamwaq/training/recovery/mapped_articulation.py",
             "wheelleg_dreamwaq/training/recovery/multi_pose_train.py",
             "wheelleg_dreamwaq/training/recovery/multi_pose_env.py",
             "wheelleg_dreamwaq/training/recovery/actuation_identity.py",
             "wheelleg_dreamwaq/training/recovery/randomized_multi_pose_env.py")
    result = {name: digest(ROOT / name) for name in files}
    result[DEFAULT_GEOMETRY.relative_to(ROOT).as_posix()] = digest(DEFAULT_GEOMETRY)
    return result


def config_digest(config):
    clean = {key: value for key, value in config.items() if key not in ("mapped_gate", "mapped_gate_sha256")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def validate_control_selection(config):
    mit_profile = config.get("mapped_response_profile") == "actual_mit_velocity_20261124"
    mit_transmission = config.get("motor_transmission") == "chassis_mit_velocity"
    if mit_profile != mit_transmission:
        raise ValueError("实际MIT响应与实际电机目标传动模式必须共同选择")
    if mit_profile and config.get("source_profile") != "workspace_pace_20261124":
        raise ValueError("实际MIT控制必须明确使用当前工作区源码")
    if mit_profile and config.get("schema_version", "").startswith("MultiPoseRecoveryConfig"):
        if config.get("initialization") != {"mode": "fresh", "source_updates": 0}:
            raise ValueError("新实际MIT控制合同要求全新初始化，恢复仅允许同版本检查点")


def validate_mit_gate(config, gate, task):
    validate_control_selection(config)
    if (config.get("mapped_response_profile") != "actual_mit_velocity_20261124"
            or config.get("motor_transmission") != "chassis_mit_velocity"
            or gate.get("schema_version") != "ActualMitVelocityPreflightV1"
            or gate.get("accepted") is not True
            or gate.get("controller_version") != config["mapped_response_profile"]
            or gate.get("motor_transmission") != config["motor_transmission"]
            or gate.get("model_sha256") != config.get("pace_model_sha256")
            or gate.get("geometry_sha256") != config.get("mapped_geometry_sha256")
            or gate.get("implementation_sha256") != implementation_identity()):
        raise ValueError("实际MIT控制门禁身份不一致")
    result = gate.get("tasks", {}).get(task, {})
    for name in ("num_envs", "control_steps", "substep_count", "physical_failure_terminations"):
        if type(result.get(name)) is not int or result[name] < 0:
            raise ValueError("实际MIT控制门禁计数必须为非负整数")
    for name in ("maximum_loop_error_m", "maximum_ground_penetration_m", "maximum_inverse_error_rad"):
        value = result.get(name)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError("实际MIT控制门禁缺少有限的物理误差读数")
    if (result.get("config_sha256") != config_digest(config)
            or result.get("geometry_sha256") != gate["geometry_sha256"]
            or result.get("model_sha256") != gate["model_sha256"]
            or result.get("num_envs") != config["num_envs"]
            or result.get("control_steps", 0) < 32
            or result["substep_count"] != result["control_steps"] * 4
            or result.get("finite") is not True
            or result.get("physical_failure_terminations") != 0
            or result.get("maximum_loop_error_m", float("inf")) > .005
            or result.get("maximum_ground_penetration_m", float("inf")) > .01
            or result.get("maximum_inverse_error_rad", float("inf")) > 1e-5
            or result.get("actual_axis_force_verified") is not True
            or result.get("parameters_verified") is not True):
        raise ValueError("实际MIT控制物理门禁未覆盖相同配置或未通过")
