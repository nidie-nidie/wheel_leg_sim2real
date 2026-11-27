from __future__ import annotations

import torch
from torch import Tensor

from supermimic.representations import GenCoordRepresentation


def encode_gencoord(state: Tensor) -> Tensor:
    if state.shape[-1] != 62:
        raise ValueError("官方广义坐标状态必须为62维")
    q = state[..., 10:36]
    phase = torch.stack((q[..., 4:6].sin(), q[..., 4:6].cos()), dim=-1).flatten(-2)
    return torch.cat((state[..., :10], q[..., :4], q[..., 6:], phase, state[..., 36:62]), dim=-1)


def decode_gencoord(state: Tensor) -> Tensor:
    if state.shape[-1] != 64:
        raise ValueError("周期广义坐标状态必须为64维")
    phase = state[..., 34:38].unflatten(-1, (2, 2))
    wheel_angle = torch.atan2(phase[..., 0], phase[..., 1])
    return torch.cat((state[..., :10], state[..., 10:14], wheel_angle,
                      state[..., 14:34], state[..., 38:64]), dim=-1)


class WheelPhaseRepresentation(GenCoordRepresentation):
    LOSS_WEIGHT_CONFIG = {**GenCoordRepresentation.LOSS_WEIGHT_CONFIG,
                          "wheel_phase": "nominal_error_joint_pos"}

    def __init__(self, num_joints: int, default_joint_pos: Tensor):
        if num_joints != 26 or default_joint_pos.shape != (26,):
            raise ValueError("串腿周期表示要求完整26关节")
        super().__init__(num_joints, default_joint_pos)
        self.rep_state_dim = 64

    def represent(self, full_state: Tensor) -> Tensor:
        return encode_gencoord(super().represent(full_state))

    def apply_prediction(
        self, aux_state: Tensor, curr_rep_state: Tensor, prediction: Tensor, dt: float,
    ) -> tuple[Tensor, Tensor]:
        auxiliary, following = super().apply_prediction(
            aux_state, decode_gencoord(curr_rep_state), prediction, dt,
        )
        return auxiliary, encode_gencoord(following)

    def reconstruct_full_state(self, aux_state: Tensor, rep_state: Tensor) -> Tensor:
        return super().reconstruct_full_state(aux_state, decode_gencoord(rep_state))

    def loss_blocks(self, rep_state: Tensor, aux_state: Tensor) -> dict[str, Tensor]:
        blocks = super().loss_blocks(decode_gencoord(rep_state), aux_state)
        blocks["joint_pos"] = rep_state[..., 10:34]
        blocks["wheel_phase"] = rep_state[..., 34:38]
        return blocks

    def joint_state(self, rep_state: Tensor) -> Tensor:
        return super().joint_state(decode_gencoord(rep_state))

    def world_frame_bodies(self, aux_state: Tensor, rep_state: Tensor):
        return super().world_frame_bodies(aux_state, decode_gencoord(rep_state))

    def compute_wm_obs(
        self, rep_state: Tensor, aux_state: Tensor, joint_state: Tensor, sim_ctx: Tensor,
    ) -> Tensor:
        # 当前DreamWaQ观测由task.py生成；保留官方广义坐标接口的正确解码。
        return super().compute_wm_obs(decode_gencoord(rep_state), aux_state, joint_state, sim_ctx)
