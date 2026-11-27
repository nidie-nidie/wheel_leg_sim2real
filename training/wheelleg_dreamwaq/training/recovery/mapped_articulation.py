import torch

from isaaclab.assets import Articulation


ACTUATION_VERSION = "mapped_articulation_effort.v1"


class MappedEffortArticulation(Articulation):
    def stage_mapped_effort(self, command, computed_command):
        if (command.shape != self._joint_effort_target_sim.shape
                or computed_command.shape != command.shape
                or not torch.isfinite(command).all() or not torch.isfinite(computed_command).all()):
            raise ValueError("映射力矩必须覆盖全部真实关节且全部有限")
        if not hasattr(self, "_mapped_effort_command"):
            self._mapped_effort_command = torch.zeros_like(command)
            self._mapped_computed_effort = torch.zeros_like(command)
            self.mapped_write_count = 0
            self.mapped_nonzero_write_count = 0
            self.mapped_readback_max_error_nm = 0.
        self._mapped_effort_command.copy_(command)
        self._mapped_computed_effort.copy_(computed_command)

    def clear_mapped_effort(self, env_ids):
        if hasattr(self, "_mapped_effort_command"):
            self._mapped_effort_command[env_ids] = 0.
            self._mapped_computed_effort[env_ids] = 0.
            self._joint_effort_target_sim[env_ids] = 0.
            self._data.computed_torque[env_ids] = 0.
            self._data.applied_torque[env_ids] = 0.

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.clear_mapped_effort(slice(None) if env_ids is None else env_ids)

    def _apply_actuator_model(self):
        super()._apply_actuator_model()
        if hasattr(self, "_mapped_effort_command"):
            # 在标准提交之前替换全部关节缓冲区，避免后续场景提交覆盖映射命令。
            self._joint_effort_target_sim.copy_(self._mapped_effort_command)
            self._data.computed_torque.copy_(self._mapped_computed_effort)
            self._data.applied_torque.copy_(self._mapped_effort_command)

    def write_data_to_sim(self):
        super().write_data_to_sim()
        if hasattr(self, "_mapped_effort_command"):
            readback = self.root_physx_view.get_dof_actuation_forces()
            error = (readback - self._mapped_effort_command).abs().amax().item()
            if not torch.isfinite(readback).all() or error > 1e-5:
                raise FloatingPointError("PhysX实际提交力矩与映射命令不同")
            self.mapped_write_count += 1
            self.mapped_nonzero_write_count += int(bool(self._mapped_effort_command.any()))
            self.mapped_readback_max_error_nm = max(self.mapped_readback_max_error_nm, error)

    def mapped_actuation_readback(self):
        return {
            "version": ACTUATION_VERSION,
            "scene_writes": self.mapped_write_count,
            "nonzero_scene_writes": self.mapped_nonzero_write_count,
            "maximum_command_error_nm": self.mapped_readback_max_error_nm,
        }
