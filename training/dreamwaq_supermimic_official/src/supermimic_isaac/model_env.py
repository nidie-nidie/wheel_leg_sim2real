from __future__ import annotations

import torch
from torch import Tensor
from tensordict import TensorDict

from mjlab.utils.lab_api.math import quat_inv, quat_mul
from supermimic.models import Dynamics
from supermimic.replay_buffer import ReplayBuffer
from supermimic.sim_context import FootFrictionSpec, SimContext
from supermimic.utils.helpers import quat_to_rot6d

from .representation import WheelPhaseRepresentation
from .task import (
    ActionMap,
    TaskConfig,
    actor_observation,
    append_history,
    quat_apply_inverse,
    standing_reward,
    termination,
)


class StandingRepresentation(WheelPhaseRepresentation):
    def __init__(self, task: TaskConfig):
        super().__init__(task.num_joints, task.q_reference)
        self.task = task
        self.dt = task.dt
        self.substep_coeff = (task.decimation + 1) / (2 * task.decimation)


def critic_observation(
    full_state: Tensor, command: Tensor, sim_ctx: Tensor,
    episode_step: Tensor, representation: StandingRepresentation,
) -> Tensor:
    task = representation.task
    quaternion = full_state[..., 3:7]
    relative_position = quat_apply_inverse(quaternion, task.target_position - full_state[..., :3])
    target_quaternion = task.target_quaternion.expand_as(quaternion)
    relative_rotation = quat_to_rot6d(quat_mul(quat_inv(quaternion), target_quaternion))
    grace_progress = (episode_step / task.grace_steps).clamp(0., 1.).unsqueeze(-1)
    return torch.cat(
        (representation.represent(full_state), relative_position, relative_rotation,
         command, sim_ctx, grace_progress), dim=-1,
    )


class StandingModelEnv:
    def __init__(
        self,
        dynamics: Dynamics,
        representation: StandingRepresentation,
        task: TaskConfig,
        replay_buffer: ReplayBuffer,
        batch_size: int = 4096,
    ):
        self.dynamics = dynamics
        self.representation = representation
        self.task = task
        self.replay_buffer = replay_buffer
        self.num_envs = batch_size
        self.num_actions = 6
        self.max_step_reward = .1
        self.device = task.device
        self.action_map = ActionMap(task)
        self.sim_context = SimContext([FootFrictionSpec()], [(1., 1.)]).to(self.device)

    def sample_initial_states(self) -> TensorDict:
        window, _ = self.replay_buffer.sample_causal(5, self.num_envs)
        current = window[:, -1]
        return TensorDict(
            {
                "state": current["state"],
                "history": window["actor_obs"],
                "prev_action": current["prev_action"],
                "command": current["command"],
                "sim_ctx": current["sim_ctx"],
                "episode_step": current["episode_step"],
            }, batch_size=[self.num_envs], device=self.device,
        ).detach()

    def reset(self, batch: TensorDict | None = None) -> TensorDict:
        if batch is None:
            batch = self.sample_initial_states()
        batch = batch.detach()
        state = batch["state"]
        self.aux_state = self.representation.extract_aux_state(state)
        self.rep_state = self.representation.represent(state)
        self.history = batch["history"]
        self.last_actions = batch["prev_action"]
        self.command = batch["command"]
        self.sim_ctx = batch["sim_ctx"]
        self.episode_step = batch["episode_step"]
        return self.get_observations()

    def get_observations(self) -> TensorDict:
        full_state = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
        critic = critic_observation(
            full_state, self.command, self.sim_ctx, self.episode_step, self.representation,
        )
        return TensorDict(
            {"history": self.history, "critic": critic},
            batch_size=[self.rep_state.shape[0]], device=self.device,
        )

    def step(self, raw_action: Tensor) -> tuple[TensorDict, Tensor, Tensor, dict]:
        action = raw_action
        self.aux_state, self.rep_state = self.dynamics(
            self.rep_state, action, self.aux_state, self.sim_ctx
        )
        full_state = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
        self.episode_step = self.episode_step + 1
        reward = standing_reward(full_state, action, self.last_actions, self.task)
        term_probability = termination(full_state, self.episode_step, self.task, soft=True)
        observation = actor_observation(full_state, self.command, action, self.task)
        self.history = append_history(self.history, observation)
        self.last_actions = action
        return self.get_observations(), reward, term_probability, {}
