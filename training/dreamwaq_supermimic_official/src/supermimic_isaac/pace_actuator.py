from __future__ import annotations

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from .pace_response import PHYSICS_DT, PaceResponse


class ProvisionalPaceActuator(IdealPDActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.response = PaceResponse(self.joint_names, self.computed_effort.shape[0],
                                     device=self.computed_effort.device, dtype=self.computed_effort.dtype,
                                     physics_dt=cfg.physics_dt)
        self.audit_hook = None

    def reset(self, env_ids=None):
        self.response.reset(env_ids)
        self.computed_effort.copy_(self.response.computed_effort)
        self.applied_effort.copy_(self.response.applied_effort)

    def prime(self, joint_pos, env_ids=None):
        self.response.prime(joint_pos, env_ids)
        self.computed_effort.copy_(self.response.computed_effort)
        self.applied_effort.copy_(self.response.applied_effort)

    def compute(self, control_action: ArticulationActions, joint_pos: torch.Tensor,
                joint_vel: torch.Tensor) -> ArticulationActions:
        if self.response.source_indices[0] < 4 and control_action.joint_positions is None:
            raise ValueError("PACE 腿执行器缺少位置目标")
        if self.response.source_indices[0] >= 4 and control_action.joint_velocities is None:
            raise ValueError("PACE 轮执行器缺少速度目标")
        targets = torch.stack(tuple(torch.zeros_like(joint_pos) if tensor is None else tensor
                                    for tensor in (control_action.joint_positions,
                                                   control_action.joint_velocities,
                                                   control_action.joint_efforts)), -1)
        self.response.compute(targets, joint_pos, joint_vel, self.stiffness, self.damping, self.effort_limit)
        self.computed_effort.copy_(self.response.computed_effort)
        self.applied_effort.copy_(self.response.applied_effort)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        if self.audit_hook is not None:
            self.audit_hook(self)
        return control_action


@configclass
class ProvisionalPaceActuatorCfg(IdealPDActuatorCfg):
    class_type: type = ProvisionalPaceActuator
    physics_dt: float = PHYSICS_DT
