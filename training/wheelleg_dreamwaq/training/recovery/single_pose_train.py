import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from .contracts import file_sha256, stable_hash, write_json


def _parameters_digest(policy):
    digest = hashlib.sha256()
    for name, value in sorted(policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _finite_tree(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError('检查点包含非有限张量')
    elif isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite_tree(item)


def run(args, config):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from .single_pose_config import build_single_pose_cfg
    from .single_pose_env import SinglePoseRecoveryEnv
    from .ppo_runner import RecoveryPPORunner

    directory = Path(config['run_dir'])
    write_json(directory / 'resolved_config.json', config)
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = perf_counter()
    direct = SinglePoseRecoveryEnv(build_single_pose_cfg(config))
    wrapped = RslRlVecEnvWrapper(direct, clip_actions=None)
    initial = direct.readback_state()
    write_json(directory / 'initial_readback.json', initial)
    manifest = {'schema_version': 'SinglePoseRecoveryRunV1', 'config_sha256': stable_hash(config),
                'source_config_sha256': file_sha256(args.config),
                'deployment_manifest_sha256': file_sha256(Path(args.config).parent / 'deployment_manifest.json'),
                'initial_pose_sha256': file_sha256(config['pose_path']), 'fresh': True,
                'num_envs': direct.num_envs, 'target_ppo_updates': config['updates'],
                'control_steps_per_ppo_update': 24, 'world_model': False,
                'pid': os.getpid(), 'torch': torch.__version__, 'config': config}
    write_json(directory / 'run_manifest.json', manifest)
    validation = {}
    if args.verify:
        reset = initial['reset_validation_statistics']
        if (reset['validated_states'] < direct.num_envs
                or reset['joint_position_max_abs_error'] > 1e-4
                or reset['root_pose_max_abs_error'] > 1e-4
                or reset['com_height_max_abs_error_m'] > 1e-4
                or initial['maximum_loop_error_m'] > .001
                or initial['minimum_collision_height_m'] < -.001):
            raise RuntimeError('真实初态未通过完整几何验证')
        validation['reset_validation'] = reset
        ids = torch.tensor([0], device=direct.device)
        others = direct.robot.data.joint_pos[1:].clone()
        others_root = direct.robot.data.root_link_pos_w[1:].clone()
        old_steps = direct._sim_step_counter
        direct.set_restored_pose(env_ids=ids)
        torch.testing.assert_close(direct.robot.data.joint_pos[1:], others, rtol=0, atol=0)
        torch.testing.assert_close(direct.robot.data.root_link_pos_w[1:], others_root, rtol=0, atol=0)
        if old_steps != direct._sim_step_counter:
            raise RuntimeError('局部重置推进了场景时间')
        validation['partial_reset_readonly_for_other_environments'] = True
        phases = {}
        hold = torch.zeros(direct.num_envs, 6, device=direct.device)
        hold[:, :4] = (direct.robot.data.joint_pos[:, direct._leg_ids] - direct._q_reference) / .35
        for name, steps, noise in (('rest_hold_timeout', 400, None), ('zero_action', 64, 0.), ('exploration', 64, 1.)):
            direct._reset_idx(torch.arange(direct.num_envs, device=direct.device))
            before = direct.physics_statistics
            count = 0
            for _ in range(steps):
                action = hold if noise is None else noise * torch.randn(direct.num_envs, 6, device=direct.device)
                obs, reward, done, extras = wrapped.step(action)
                if 'time_outs' in extras:
                    raise RuntimeError('有限任务不得添加timeout bootstrap')
                if not torch.isfinite(reward).all() or any(not torch.isfinite(v).all() for v in obs.values()):
                    raise FloatingPointError('真实验证转移包含非有限数值')
                count += int(done.sum())
            after = direct.physics_statistics
            failures = {key: value - before['failure_counts'][key] for key, value in after['failure_counts'].items()}
            episodes = after['completed_episodes'] - before['completed_episodes']
            length_sum = after['completed_episode_length_sum'] - before['completed_episode_length_sum']
            phases[name] = {'control_steps': steps, 'terminal_count': count, 'failure_counts': failures,
                            'mean_completed_episode_length': None if not episodes else length_sum / episodes,
                            'physics_statistics_after': after}
            write_json(directory / 'physics_verification_phases.json', phases)
            if failures['excess_velocity']:
                raise RuntimeError(f'{name}发生离谱速度，停止训练启动')
            physical_failures = sum(failures[key] for key in ('loop_closure', 'ground_penetration', 'joint_limit'))
            if noise is None and (physical_failures or failures['timeout'] < direct.num_envs):
                raise RuntimeError('固定贴地姿态未能无物理故障持续400步并自动超时重置')
            if noise == 0. and physical_failures > direct.num_envs * .01:
                raise RuntimeError('零动作发生重复物理故障，停止训练启动')
            if noise == 1. and episodes and length_sum / episodes < 16:
                raise RuntimeError('探索动作下真实回合过短，停止训练启动')
        validation['real_motor_rollout'] = phases
        direct.rollout_barrier()
        direct._reset_idx(torch.arange(direct.num_envs, device=direct.device))
    runner = RecoveryPPORunner(wrapped, config)
    initial_digest = _parameters_digest(runner.policy)
    saved = []

    def save(active):
        payload = {'schema_version': 'SinglePoseRecoveryCheckpointV1',
                   'identity': manifest, **active.state_dict(),
                   'python_rng_state': random.getstate(), 'numpy_rng_state': np.random.get_state(),
                   'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state_all(),
                   'replay_saved': False}
        _finite_tree(payload)
        path = directory / f'model_{active.completed_updates}.pt'
        partial = path.with_suffix('.pt.partial')
        torch.save(payload, partial)
        partial.replace(path)
        index = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': file_sha256(path),
                 'completed_updates': active.completed_updates}
        write_json(path.with_suffix('.json'), index)
        saved.append(index)

    runner.learn(config['updates'], checkpoint_writer=save)
    updated_digest = _parameters_digest(runner.policy)
    if initial_digest == updated_digest:
        raise RuntimeError('真实PPO更新没有改变网络参数')
    payload = torch.load(saved[-1]['path'], map_location=runner.device, weights_only=False)
    _finite_tree(payload)
    runner.policy.load_state_dict(payload['model_state_dict'], strict=True)
    if _parameters_digest(runner.policy) != updated_digest:
        raise RuntimeError('检查点重载参数不一致')
    if int(payload['completed_updates']) != config['updates']:
        raise RuntimeError('检查点更新计数不一致')
    validation.update({'passed': True, 'ppo_parameter_change': True,
                       'source_config_sha256': manifest['source_config_sha256'],
                       'initial_pose_sha256': manifest['initial_pose_sha256'],
                       'deployment_manifest_sha256': manifest['deployment_manifest_sha256'],
                       'checkpoint_strict_reload': True, 'completed_updates': runner.completed_updates,
                       'num_envs': direct.num_envs, 'seconds': perf_counter() - started,
                       'cuda_max_memory_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'quality_acceptance': False, 'checkpoints': saved})
    runner.close()
    direct.rollout_barrier()
    direct.check_workers()
    write_json(directory / ('verification.json' if args.verify else 'training_completed.json'), validation)
    print('SINGLE_POSE_COMPLETE ' + json.dumps(validation), flush=True)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--verify', action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if config['schema_version'] != 'SinglePoseRecoveryConfigV2' or config['world_model'] is not False:
        raise ValueError('单姿态任务配置版本无效')
    if args.device != config['device'] or config['environment']['device'] != config['device']:
        raise ValueError('设备配置不一致')
    if config['run_dir'] != config['environment']['run_dir']:
        raise ValueError('运行目录配置不一致')
    if args.verify:
        config = deepcopy(config)
        config['updates'] = 2
        config['run_dir'] = str(Path(config['run_dir']).parent / 'verification')
        config['environment']['run_dir'] = config['run_dir']
    if type(config['updates']) is not int or config['updates'] <= 0:
        raise ValueError('PPO更新次数必须为正整数')
    directory = Path(config['run_dir'])
    directory.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    try:
        run(args, config)
    except BaseException:
        failure = traceback.format_exc()
        sys.__stderr__.write(failure)
        sys.__stderr__.flush()
        write_json(directory / 'training_failure.json', {'passed': False, 'traceback': failure})
        os._exit(1)
    app.close(skip_cleanup=True)


if __name__ == '__main__':
    main()
