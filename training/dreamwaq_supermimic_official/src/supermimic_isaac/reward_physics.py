from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply
from pxr import UsdPhysics
from wheelleg_dreamwaq.kinematics.virtual_leg import load_usd_anchor_audit, virtual_leg_from_body_vector
from wheelleg_dreamwaq.schemas.frames import quat_rotate_inverse_wxyz
from wheelleg_dreamwaq.tasks.direct.wheelleg_flat.rewards import RawSplitStraightRewardWeights

from .dreamwaq_reward import evaluate_reward, reward_contract, reward_state


class PhysicsReward:
    def __init__(self, env, stage):
        self.env = env
        self.contract = reward_contract(env.cfg.control_profile)
        self.weights = RawSplitStraightRewardWeights(**self.contract["weights"])
        audit = load_usd_anchor_audit()
        anchors = [audit["legs"][side][part] for part in ("hip", "wheel") for side in ("left", "right")]
        body_indices, offsets = [], []
        for row in anchors:
            joint = UsdPhysics.Joint(stage.GetPrimAtPath("/World/envs/env_0/Robot/joints/" + row["joint_name"]))
            if not joint or not joint.GetJointEnabledAttr().Get():
                raise ValueError("真实奖励关节轴不存在或被禁用")
            relation = (joint.GetBody0Rel(), joint.GetBody1Rel())[row["side"]].GetTargets()
            local = (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())[row["side"]].Get()
            if len(relation) != 1 or relation[0].name != row["body_name"]:
                raise ValueError("真实奖励轴对应刚体与原审计不一致")
            if not torch.allclose(torch.tensor(list(local)), torch.tensor(row["local_anchor_m"]), atol=1e-6, rtol=0):
                raise ValueError("真实奖励轴锚点与原审计不一致")
            body_indices.append(env.robot.body_names.index(row["body_name"]))
            offsets.append(list(local))
        self.body_indices = body_indices
        self.offsets = torch.tensor(offsets, device=env.device)
        self._executed_torque = torch.zeros((env.num_envs, 6), device=env.device)

    def capture_executed_torque(self):
        self._executed_torque.copy_(self.env.robot.data.applied_torque[:, self.env._control_joint_ids])

    def reset_executed_torque(self, ids):
        self._executed_torque[ids] = 0

    def auxiliary(self):
        env, data = self.env, self.env.robot.data
        positions = data.body_link_pos_w[:, self.body_indices]
        quat = data.body_link_quat_w[:, self.body_indices]
        world = positions + quat_apply(quat, self.offsets.expand(env.num_envs, -1, -1))
        vector = world[:, 2:] - world[:, :2]
        body = quat_rotate_inverse_wxyz(data.root_link_quat_w[:, None].expand(-1, 2, -1), vector)
        _, phi0 = virtual_leg_from_body_vector(body)
        torque = (self._executed_torque if env.cfg.joint_world_model or getattr(env.cfg, "actuator_profile", None) is not None
                  else data.applied_torque[:, env._control_joint_ids]).detach().clone()
        return torque, phi0.detach().clone()

    def state(self):
        env = self.env
        terminal = torch.as_tensor(env._terminal.state, device=env.device)
        if terminal.shape[1] == 73:
            torque, phi0 = terminal[:, 65:71], terminal[:, 71:73]
        else:
            torque, phi0 = self.auxiliary()
        return reward_state(
            terminal,
            torch.as_tensor(env._before.state, device=env.device),
            torque,
            env._reward_action.clone(), env._reward_previous_action.clone(),
            env._reward_previous_previous_action.clone(),
            torch.as_tensor(env._terminal.command, device=env.device).clone(), phi0, task=env._task,
        )

    def evaluate(self, terminated):
        self.last_state = self.state()
        return evaluate_reward(self.last_state, terminated, self.weights, task=self.env._task)
