from __future__ import annotations

import carb
import omni.usd
import torch
from pathlib import Path
from isaaclab.utils.math import quat_apply
from pxr import Usd, UsdPhysics

from .joint_seed import load_joint_seed


class ClosedChainReset:
    def __init__(self, env):
        self.env = env
        self.diagnostic = {}
        self.joint_seed = None
        if env.cfg.leg_reference is not None:
            asset = Path(__file__).resolve().parents[3] / "wheelleg_dreamwaq/training/wheelleg_dreamwaq/assets/wheelleg.py"
            self.joint_seed = load_joint_seed(asset)
            if (set(self.joint_seed) != set(env.robot.joint_names)
                    or not torch.isfinite(torch.tensor(list(self.joint_seed.values()))).all()):
                raise ValueError("701闭环初值必须精确覆盖全部有限关节位置")
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        constraints = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            if not joint.GetJointEnabledAttr().Get() or not joint.GetExcludeFromArticulationAttr().Get():
                continue
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                raise ValueError("闭环约束必须为转动关节")
            bodies = []
            for relation in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                targets = relation.GetTargets()
                if len(targets) != 1 or not targets[0].HasPrefix(root.GetPath()):
                    raise ValueError("闭环关节必须关联本机器人内部的两个刚体")
                bodies.append(env.robot.body_names.index(targets[0].name))
            offsets = [list(joint.GetLocalPos0Attr().Get()), list(joint.GetLocalPos1Attr().Get())]
            axis = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}
            vector = torch.tensor(axis[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()], device=env.device)
            rotations = [joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()]
            quaternions = torch.tensor([[r.GetReal(), *r.GetImaginary()] for r in rotations], device=env.device)
            axes = quat_apply(quaternions, vector.expand(2, 3)).cpu().tolist()
            constraints.append((str(prim.GetPath().MakeRelativePath(root.GetPath())), bodies, offsets, axes))
        constraints.sort()
        if len(constraints) != 4:
            raise ValueError(f"必须恰好存在四处机械闭环：{len(constraints)}")
        self.paths = [row[0] for row in constraints]
        self.body_indices = torch.tensor([row[1] for row in constraints], device=env.device)
        self.offsets = torch.tensor([row[2] for row in constraints], device=env.device)
        self.axes = torch.tensor([row[3] for row in constraints], device=env.device)

    def contract(self) -> dict:
        result = {"version": "closed_chain_reset.v1", "algorithm": "boundary_clamped_physx",
                  "projection_steps": 64, "root_com_height_m": 1.21, "max_anchor_error_m": .0005,
                  "max_axis_error_degree": .25, "active_reference_tolerance_rad": 1e-6,
                  "loop_joint_paths": self.paths.copy()}
        if self.joint_seed is not None:
            result["joint_seed"] = {"source": "wheelleg_dreamwaq.assets.wheelleg.WHEELLEG_CFG.init_state.joint_pos",
                                    "joint_position": dict(self.joint_seed)}
        return result

    def _transforms(self, env_ids=None) -> torch.Tensor:
        robot = self.env.robot
        robot.data._physics_sim_view.update_articulations_kinematic()
        transforms = robot.root_physx_view.get_link_transforms()
        return transforms if env_ids is None else transforms[env_ids]

    def errors(self, env_ids=None) -> torch.Tensor:
        transforms = self._transforms(env_ids)
        selected = transforms[:, self.body_indices]
        offsets = self.offsets.expand(selected.shape[0], -1, -1, -1)
        anchors = selected[..., :3] + quat_apply(selected[..., [6, 3, 4, 5]], offsets)
        return (anchors[:, :, 0] - anchors[:, :, 1]).norm(dim=-1)

    def axis_errors(self, env_ids=None) -> torch.Tensor:
        transforms = self._transforms(env_ids)[:, self.body_indices]
        axes = quat_apply(transforms[..., [6, 3, 4, 5]], self.axes.expand(transforms.shape[0], -1, -1, -1))
        axes = axes / axes.norm(dim=-1, keepdim=True)
        cosine = (axes[:, :, 0] * axes[:, :, 1]).sum(dim=-1).clamp(-1, 1)
        return torch.acos(cosine) * (180. / torch.pi)

    def validate(self, env_ids=None) -> float:
        values = self.errors(env_ids)
        if values.numel() == 0:
            return 0.
        maximum = float(values.max())
        if not torch.isfinite(values).all() or maximum > self.contract()["max_anchor_error_m"]:
            raise ValueError(f"重置闭环锚点不满足约束：最大距离{maximum}m")
        angles = self.axis_errors(env_ids)
        if not torch.isfinite(angles).all() or angles.max() > self.contract()["max_axis_error_degree"]:
            raise ValueError(f"重置闭环转轴方向不一致：最大夹角{float(angles.max())}degree")
        return maximum

    def _counters(self) -> dict:
        env = self.env
        return {"sim_step_counter": int(env._sim_step_counter),
                "common_step_counter": int(env.common_step_counter),
                "episode_length": env.episode_length_buf.cpu().tolist()}

    def project(self) -> torch.Tensor:
        env, robot = self.env, self.env.robot
        rules = self.contract()
        pose = robot.data.default_root_state[:, :7].clone()
        pose[:, 3:] = pose.new_tensor([1., 0., 0., 0.])
        pose[:, :3] = env.scene.env_origins - robot.data.com_pos_b[:, 0]
        pose[:, 2] += rules["root_com_height_m"]
        position = robot.data.default_joint_pos.clone()
        if self.joint_seed is not None:
            seed = position.new_tensor([self.joint_seed[name] for name in robot.joint_names])
            position[:] = seed
        position[:, env._control_joint_ids] = env._environment_reference[:, env._control_state_indices]
        root_velocity = torch.zeros((env.num_envs, 6), device=env.device)
        joint_velocity = torch.zeros_like(position)
        physics = env.sim.physics_sim_view
        original_gravity = tuple(float(value) for value in physics.get_gravity())
        counters = self._counters()

        def write_boundary():
            robot.write_root_pose_to_sim(pose)
            robot.write_root_velocity_to_sim(root_velocity)
            robot.write_joint_state_to_sim(position, joint_velocity)
            robot.set_joint_position_target(env._environment_reference[:, env._control_state_indices[:4]],
                                            joint_ids=env._leg_joint_ids)
            robot.set_joint_velocity_target(root_velocity[:, :2], joint_ids=env._wheel_joint_ids)
            env.scene.write_data_to_sim()

        try:
            physics.set_gravity(carb.Float3(0., 0., 0.))
            if tuple(physics.get_gravity()) != (0., 0., 0.):
                raise RuntimeError("闭环投影未能关闭重力")
            write_boundary()
            env.sim.forward()
            env.scene.update(env.physics_dt)
            initial_errors = self.errors().amax(dim=0).cpu().tolist()
            for _ in range(rules["projection_steps"]):
                position = robot.root_physx_view.get_dof_positions().clone()
                position[:, env._control_joint_ids] = env._environment_reference[:, env._control_state_indices]
                write_boundary()
                env.sim.step(render=False)
                env.scene.update(env.physics_dt)
            position = robot.root_physx_view.get_dof_positions().clone()
            position[:, env._control_joint_ids] = env._environment_reference[:, env._control_state_indices]
            write_boundary()
            env.sim.forward()
            env.scene.update(env.physics_dt)
            self.validate()
            actual = robot.root_physx_view.get_dof_positions()
            if not torch.isfinite(actual).all():
                raise FloatingPointError("闭环投影产生非有限关节位置")
            error = (actual[:, env._control_joint_ids]
                     - env._environment_reference[:, env._control_state_indices]).abs().max()
            if error > rules["active_reference_tolerance_rad"]:
                raise ValueError("闭环投影改变了主动关节参考")
            robot.reset()
            self.diagnostic = {"initial_anchor_error_max_m": initial_errors,
                               "final_anchor_error_max_m": self.errors().amax(dim=0).cpu().tolist(),
                               "final_axis_error_max_degree": self.axis_errors().amax(dim=0).cpu().tolist(),
                               "projected_joint_position_env0": position[0].cpu().tolist()}
        finally:
            physics.set_gravity(carb.Float3(*original_gravity))
            restored = tuple(float(value) for value in physics.get_gravity())
            if restored != original_gravity:
                raise RuntimeError("闭环投影未能恢复原重力")
        after = self._counters()
        if after != counters:
            raise RuntimeError("闭环投影不得推进环境控制计数")
        self.diagnostic.update(gravity_before=list(original_gravity), gravity_after=list(restored),
                               counters_before=counters, counters_after=after)
        return position.detach().clone()
