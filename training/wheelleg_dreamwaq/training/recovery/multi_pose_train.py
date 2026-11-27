import argparse
from copy import deepcopy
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
from .single_pose_train import _finite_tree, _parameters_digest


VERSION = 'MultiPoseRecoveryCheckpointV1'
VERSIONS = {'MultiPoseRecoveryConfigV1': (VERSION, 'multi_pose.v1'),
            'MultiPoseRecoveryConfigV2': ('MultiPoseRecoveryCheckpointV2', 'multi_pose.v2')}


def load_checked(path, expected_sha256):
    path = Path(path)
    if file_sha256(path).lower() != expected_sha256.lower():
        raise ValueError('来源检查点SHA256不同')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    _finite_tree(payload)
    return payload


def validate_warm_start(payload, config):
    source = payload['identity']['config']
    initialization = config['initialization']
    if (payload['schema_version'] != 'SinglePoseRecoveryCheckpointV1'
            or source['schema_version'] != 'SinglePoseRecoveryConfigV2'
            or payload['completed_updates'] != initialization['source_updates']
            or payload['environment_state']['version'] != 'single_pose.v2'
            or payload['replay_saved'] is not False or source['world_model'] is not False):
        raise ValueError('多姿态来源必须是已保存的单姿态真实PPO检查点')
    for key in ('contract', 'physics', 'success', 'randomization', 'limit_penalty',
                'nonwheel_support_penalty', 'control_profile', 'actuator_profile', 'asset_profile', 'ppo'):
        if source[key] != config[key]:
            raise ValueError('多姿态继续训练改变了共享物理或PPO契约：' + key)


def run(args, config):
    from policy_switching.training.mit_gate import validate_control_selection

    validate_control_selection(config)
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from .ppo_runner import RecoveryPPORunner

    if config['schema_version'] == 'MultiPoseRecoveryConfigV2':
        from .randomized_multi_pose_env import RandomizedMultiPoseRecoveryEnv, build_randomized_multi_pose_cfg

        factory, build = RandomizedMultiPoseRecoveryEnv, build_randomized_multi_pose_cfg
    else:
        from .multi_pose_env import MultiPoseRecoveryEnv, build_multi_pose_cfg

        factory, build = MultiPoseRecoveryEnv, build_multi_pose_cfg
    checkpoint_version, task_version = VERSIONS[config['schema_version']]

    directory = Path(config['run_dir'])
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = perf_counter()
    direct = factory(build(config))
    from .actuation_identity import build_actuation_identity

    actuation_identity = build_actuation_identity(direct._mapped_controller)
    try:
        wrapped = RslRlVecEnvWrapper(direct, clip_actions=None)
    except TypeError as error:
        if "clip_actions" not in str(error):
            raise
        wrapped = RslRlVecEnvWrapper(direct)
    runner = RecoveryPPORunner(wrapped, config)
    initialization = config['initialization']
    if args.resume:
        resume_path = Path(args.resume)
        index = json.loads(resume_path.with_suffix('.json').read_text(encoding='utf-8'))
        payload = load_checked(resume_path, index['sha256'])
        if payload['identity'].get('actuation_identity') != actuation_identity:
            raise ValueError('同版本恢复的实际施力代码或PACE身份不同')
        if (payload['schema_version'] != checkpoint_version or payload['identity']['config'] != config
                or resume_path.stat().st_size != index['bytes']
                or payload['completed_updates'] != index['completed_updates']):
            raise ValueError('同版本继续训练的身份或索引不同')
        runner.load_state_dict(payload)
        direct.restore_environment_state(payload['environment_state'])
        random.setstate(payload['python_rng_state'])
        np.random.set_state(payload['numpy_rng_state'])
        torch.set_rng_state(payload['torch_rng_state'].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in payload['cuda_rng_state']])
        runner.refresh_observation_after_resume()
        initialization_kind = 'multi_pose_resume_new_episodes'
    elif initialization.get('mode') == 'fresh':
        # 映射传动改变动作到实际电机的物理路径，禁止从旧直驱检查点恢复。
        payload = None
        runner.completed_updates = 0
        runner.refresh_observation_after_resume()
        initialization_kind = 'fresh_mapped_control'
    else:
        payload = load_checked(initialization['checkpoint_path'], initialization['checkpoint_sha256'])
        validate_warm_start(payload, config)
        runner.load_state_dict(payload)
        # 新初态分布从完整回合开始，阶段计数与来源1200次分开保存。
        runner.completed_updates = 0
        runner.refresh_observation_after_resume()
        initialization_kind = 'single_pose_warm_start_new_rollouts'
    warm_digest = _parameters_digest(runner.policy)
    if payload is not None and warm_digest != _parameters_digest_from_state(payload['model_state_dict']):
        raise ValueError('载入后的Actor/Critic/标准差与来源不同')
    initial_readback = direct.readback_state()
    initial_pose_counts = torch.bincount(direct.pose_ids, minlength=8).cpu().tolist()
    if not args.resume and initial_pose_counts != [direct.num_envs // 8] * 8:
        raise ValueError('首次八姿态分配没有均匀覆盖全部环境')
    write_json(directory / 'initial_readback.json', initial_readback)
    write_json(directory / 'resolved_config.json', config)
    manifest = {'schema_version': 'MultiPoseRecoveryRunV1', 'version': task_version,
        'config': config, 'config_sha256': stable_hash(config),
        'source_config_sha256': file_sha256(args.config),
        'deployment_manifest_sha256': file_sha256(Path(args.config).parent / 'deployment_manifest.json'),
        'pose_bank_sha256': config['multi_pose']['bank_sha256'], 'world_model': False,
        'num_envs': direct.num_envs, 'target_ppo_updates': config['updates'],
        'control_steps_per_ppo_update': 24, 'source_single_pose_updates': initialization.get('source_updates', 0),
        'initialization_kind': initialization_kind, 'warm_start_network_digest': warm_digest,
        'initial_pose_environment_counts': initial_pose_counts,
        'inherited_optimizer': initialization.get('mode') != 'fresh',
        'inherited_learning_rate': float(runner.algorithm.learning_rate),
        'pid': os.getpid(), 'torch': torch.__version__}
    manifest['actuation_identity'] = actuation_identity
    write_json(directory / 'run_manifest.json', manifest)
    validation = {'quality_acceptance': False, 'version': task_version,
        'num_envs': direct.num_envs, 'warm_start_parameters_exact': True,
        'source_single_pose_updates': initialization.get('source_updates', 0)}
    if task_version == 'multi_pose.v2':
        validation['inertial_randomization'] = direct.validate_inertial_parameters()
        manifest['inertial_parameter_plan_sha256'] = validation['inertial_randomization']['parameter_plan_sha256']
        if not args.verify:
            verified_dir = directory.parent / 'verification'
            verified = json.loads((verified_dir / 'verification.json').read_text(encoding='utf-8'))
            verified_manifest = json.loads((verified_dir / 'run_manifest.json').read_text(encoding='utf-8'))
            if (verified.get('passed') is not True or verified.get('version') != task_version
                    or (actuation_identity is not None and int(verified.get('completed_updates', 0)) < 110)
                    or verified.get('num_envs') != direct.num_envs
                    or verified_manifest['source_config_sha256'] != file_sha256(args.config)
                    or verified_manifest.get('actuation_identity') != actuation_identity
                    or verified['inertial_randomization']['parameter_plan_sha256'] != manifest['inertial_parameter_plan_sha256']):
                raise ValueError('正式惯性随机化参数或配置与已通过的真实验证不同')
            validation['formal_inertial_plan_matches_verification'] = True
            manifest['formal_inertial_plan_matches_verification'] = True
        write_json(directory / 'run_manifest.json', manifest)
    if args.verify:
        ids = torch.arange(8, device=direct.device)
        pose_ids = torch.arange(8, device=direct.device)
        direct.reset_to_pose_ids(ids, pose_ids)
        untouched = {
            'joint_positions': direct.robot.data.joint_pos[1:].clone(),
            'joint_velocities': direct.robot.data.joint_vel[1:].clone(),
            'root': direct.robot.data.root_link_state_w[1:].clone(),
            'pose_ids': direct.pose_ids[1:].clone(),
            'history': direct._history.flattened()[1:].clone(),
            'actions': direct._action[1:].clone(),
            'episode_steps': direct.episode_length_buf[1:].clone(),
            'reset_counts': direct._pose_reset_counts[1:].clone(),
        }
        if task_version == 'multi_pose.v2':
            inertial_before = direct.validate_inertial_parameters()
        sim_counter = direct._sim_step_counter
        direct.reset_to_pose_ids(ids[:1], pose_ids[:1])
        actual = {
            'joint_positions': direct.robot.data.joint_pos[1:],
            'joint_velocities': direct.robot.data.joint_vel[1:],
            'root': direct.robot.data.root_link_state_w[1:],
            'pose_ids': direct.pose_ids[1:],
            'history': direct._history.flattened()[1:],
            'actions': direct._action[1:],
            'episode_steps': direct.episode_length_buf[1:],
            'reset_counts': direct._pose_reset_counts[1:],
        }
        for key, expected in untouched.items():
            torch.testing.assert_close(actual[key], expected, rtol=0, atol=0)
        if sim_counter != direct._sim_step_counter:
            raise ValueError('局部姿态重置推进了场景时间')
        if task_version == 'multi_pose.v2':
            inertial_after = direct.validate_inertial_parameters()
            if inertial_after['parameter_plan_sha256'] != inertial_before['parameter_plan_sha256']:
                raise ValueError('局部重置改变了惯性随机化参数')
        direct.episode_length_buf[ids] = 399
        hold = torch.zeros(direct.num_envs, 6, device=direct.device)
        hold[:, :4] = (direct.robot.data.joint_pos[:, direct._leg_ids] - direct._q_reference) / .35
        before_failures = direct._total_failure_counts.clone()
        before_completed = direct._pose_total_counts[:, 1].clone()
        _, _, done, _ = wrapped.step(hold)
        if not done[ids].all() or not (direct.episode_length_buf[ids] == 0).all():
            raise ValueError('8个姿态未完成真实有限回合自动重置')
        expected_failures = torch.tensor([0, 0, 0, 0, 8], device=direct.device)
        torch.testing.assert_close(direct._total_failure_counts - before_failures,
                                   expected_failures, rtol=0, atol=0)
        torch.testing.assert_close(direct._pose_total_counts[:, 1] - before_completed,
                                   torch.ones(8, device=direct.device, dtype=torch.long), rtol=0, atol=0)
        runner.refresh_observation_after_resume()
        validation.update(partial_reset_readonly_for_other_environments=True,
            finite_horizon_automatic_reset_all_eight_poses=True,
            automatic_reset_failure_reason_counts=expected_failures.cpu().tolist(),
            reset_validation=dict(direct.reset_validation_statistics))
    saved = []

    def save(active):
        state = {'schema_version': checkpoint_version, 'identity': manifest, **active.state_dict(),
            'python_rng_state': random.getstate(), 'numpy_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state_all(),
            'replay_saved': False}
        _finite_tree(state)
        path = directory / f'model_{active.completed_updates}.pt'
        partial = path.with_suffix('.pt.partial')
        torch.save(state, partial)
        partial.replace(path)
        index = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': file_sha256(path),
                 'completed_updates': active.completed_updates, 'version': task_version}
        write_json(path.with_suffix('.json'), index)
        saved.append(index)

    remaining = config['updates'] - runner.completed_updates
    if remaining <= 0:
        raise ValueError('多姿态检查点已经达到本阶段目标')
    runner.learn(remaining, checkpoint_writer=save)
    trained_digest = _parameters_digest(runner.policy)
    if trained_digest == warm_digest:
        raise ValueError('多姿态真实PPO更新没有改变参数')
    checkpoint = load_checked(saved[-1]['path'], saved[-1]['sha256'])
    if (checkpoint['schema_version'] != checkpoint_version or checkpoint['completed_updates'] != config['updates']
            or checkpoint['environment_state']['version'] != task_version
            or checkpoint['environment_state']['num_envs'] != direct.num_envs):
        raise ValueError('多姿态检查点版本或计数不同')
    runner.policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if _parameters_digest(runner.policy) != trained_digest:
        raise ValueError('多姿态检查点严格读取后参数不同')
    if args.verify:
        if direct.physics_statistics['failure_counts']['excess_velocity']:
            raise ValueError('真实短训练出现异常速度，停止正式启动')
        resumed = RecoveryPPORunner(wrapped, config)
        resumed.load_state_dict(checkpoint)
        if task_version == 'multi_pose.v2':
            before_resume = direct.validate_inertial_parameters()
        direct.restore_environment_state(checkpoint['environment_state'])
        if task_version == 'multi_pose.v2':
            after_resume = direct.validate_inertial_parameters()
            if after_resume['parameter_plan_sha256'] != before_resume['parameter_plan_sha256']:
                raise ValueError('同版本恢复改变了保存的惯性随机化参数')
            validation['inertial_parameters_preserved_after_resume'] = True
        resumed.refresh_observation_after_resume()
        if resumed.completed_updates != config['updates'] or _parameters_digest(resumed.policy) != trained_digest:
            raise ValueError('同版本恢复未保留模型和阶段计数')
        resumed.learn(1, checkpoint_writer=save)
        if resumed.completed_updates != config['updates'] + 1:
            raise ValueError('同版本恢复没有继续完成真实PPO更新')
        validation['same_version_resume_continued_one_real_update'] = True
        validation['resumed_completed_updates'] = resumed.completed_updates
        resumed.close()
    validation.update(passed=True, completed_updates=runner.completed_updates,
        actual_ppo_parameter_change=True, checkpoint_strict_reload=True,
        physics_statistics=direct.physics_statistics, seconds=perf_counter() - started,
        checkpoints=saved, warm_start_digest=warm_digest, trained_digest=trained_digest)
    if direct._mapped_controller is not None:
        validation['mapped_actuation'] = direct.robot.mapped_actuation_readback()
        if validation['mapped_actuation']['nonzero_scene_writes'] == 0:
            raise ValueError('映射训练从未提交非零力矩')
    runner.close()
    direct.rollout_barrier()
    write_json(directory / ('verification.json' if args.verify else 'training_completed.json'), validation)
    direct.close()
    print('MULTI_POSE_COMPLETE ' + json.dumps(validation), flush=True)


def _parameters_digest_from_state(state):
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--verify-updates', type=int, default=2)
    parser.add_argument('--resume')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if config['schema_version'] not in VERSIONS or config['world_model'] is not False:
        raise ValueError('八姿态配置身份不同')
    if args.device != config['device'] or config['environment']['device'] != config['device']:
        raise ValueError('八姿态物理设备与配置不同')
    if config['run_dir'] != config['environment']['run_dir']:
        raise ValueError('八姿态输出目录不同')
    if config['initialization']['mode'] not in ('single_pose_warm_start', 'fresh'):
        raise ValueError('八姿态初始化模式无效')
    if args.verify:
        config = deepcopy(config)
        if args.verify_updates < 2:
            raise ValueError('真实验证至少需要两次PPO更新')
        config['updates'] = args.verify_updates
        config['run_dir'] = str(Path(config['run_dir']).parent / 'verification')
        config['environment']['run_dir'] = config['run_dir']
    directory = Path(config['run_dir'])
    directory.mkdir(parents=True, exist_ok=bool(args.resume))
    application = AppLauncher(args).app
    try:
        run(args, config)
    except BaseException:
        failure = traceback.format_exc()
        sys.__stderr__.write(failure)
        sys.__stderr__.flush()
        write_json(directory / 'training_failure.json', {'passed': False, 'traceback': failure})
        os._exit(1)
    application.close(skip_cleanup=True)


if __name__ == '__main__':
    main()
