from __future__ import annotations

from copy import deepcopy

from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from agent_tasks.direct.wheelbipe.wheelbipe_V14.env_cfg import WheelbipeV14FlatDreamWaqEnvCfg

from .roles import ACTIVE_AXES, ACTIVE_LEGS, KD, KP, LEG_EFFORT_NM, WHEELS, WHEEL_EFFORT_NM, resolve_roles
from .source_contract import ASSET, state_bank


def adapt_events(events, joints, bodies):
    result = deepcopy(events)
    changes = []
    for name, term in vars(result).items():
        if term is None or not hasattr(term, "params"):
            continue
        selectors = [value for value in term.params.values() if isinstance(value, SceneEntityCfg)]
        for selector in selectors:
            for field, available, kind in (("joint_names", joints, "joint"), ("body_names", bodies, "link")):
                patterns = getattr(selector, field)
                if patterns is None:
                    continue
                names = resolve_roles(patterns, available, kind=kind)
                changes.append({"event": name, "field": field, "requested": patterns, "actual": names})
                if not names:
                    setattr(result, name, None)
                    break
                setattr(selector, field, names)
    return result, changes


@configclass
class SCUTV14OurRobotCfg(WheelbipeV14FlatDreamWaqEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        bank = state_bank()
        joints, bodies = bank["joint_names"], bank["body_names"]
        first = bank["records"][0]
        root = first["root_link_pose_w"]
        origin = first["origin_w"]
        passive = [name for name in joints if name not in ACTIVE_AXES]
        self.robot_cfg = deepcopy(self.robot_cfg)
        self.robot_cfg.spawn.usd_path = str(ASSET)
        self.robot_cfg.init_state = ArticulationCfg.InitialStateCfg(
            pos=tuple(root[i] - origin[i] for i in range(3)), rot=tuple(root[3:7]),
            joint_pos=dict(zip(joints, first["joint_position"], strict=True)), joint_vel={".*": 0.0},
        )
        # armature沿用上游DM8009名义值，未作为PACE辨识结果。
        self.robot_cfg.actuators = {
            "legs_act": IdealPDActuatorCfg(joint_names_expr=list(ACTIVE_LEGS), stiffness=KP, damping=KD,
                effort_limit=LEG_EFFORT_NM, velocity_limit=17.0, armature=1.95e-4 * 9.0 ** 2),
            "legs_inact": IdealPDActuatorCfg(joint_names_expr=passive, stiffness=0.0, damping=0.0,
                effort_limit=50.0, velocity_limit=300.0, armature=0.0001),
            "wheel": IdealPDActuatorCfg(joint_names_expr=list(WHEELS), stiffness=0.0, damping=KD,
                effort_limit=WHEEL_EFFORT_NM, velocity_limit=60.0, armature=0.0),
        }
        self.legs_act_name, self.legs_inact_name, self.wheel_name = list(ACTIVE_LEGS), passive, list(WHEELS)
        self.spring_name, self.gimbal_yaw_name, self.gimbal_pitch_name = [], [], []
        self.use_spring, self.use_gimbal = False, False
        self.ordered_leg_joint_names = tuple(joints)
        self.ordered_leg_body_names = tuple(bodies)
        self.contact_sensor.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        self.privileged_extra_obs_enabled = False
        self.privileged_extra_joint_names = ACTIVE_AXES
        self.privileged_extra_wheel_body_names = WHEELS
        self.privileged_extra_body_names = ("base_link",)
        self.privileged_extra_inertia_body_names = ()
        self.privileged_extra_material_body_names = WHEELS
        self.events, self.adapter_event_changes = adapt_events(self.events, joints, bodies)
        self.adapter_initial_state_family = bank["family"]
        self.adapter_reference_point = "upstream_link_origin_height_unchanged"
        self.adapter_output_directory = None
        self.adapter_reset_clearance_m = .001
        if self.sim.dt != .005 or self.decimation != 4 or self.action_space != 6:
            raise ValueError("华工控制时序或动作维度变化，必须显式审查")

