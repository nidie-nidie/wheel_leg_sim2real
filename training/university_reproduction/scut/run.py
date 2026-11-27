from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import tensordict

from .source_contract import activate_import_paths, prepare, write_json
from .verify import static_checks


def main():
    parser = argparse.ArgumentParser(description="华工V14 DreamWaQ隔离本车准备与验证")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--control-steps", type=int, default=32)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--seed", type=int, default=20261124)
    arguments, unknown = parser.parse_known_args()
    if arguments.num_envs < 1 or arguments.control_steps < 1:
        raise ValueError("环境数量和验证步数必须为正数")
    identity = prepare(arguments.output)
    write_json(arguments.output / "static_checks.json", static_checks())
    if not arguments.verify and not arguments.train:
        if unknown:
            parser.error(f"准备模式未知参数：{unknown}")
        print(identity)
        return
    if arguments.train and (arguments.iterations is None or arguments.iterations < 1):
        parser.error("训练必须显式给出 --iterations 正整数")
    if arguments.train:
        if arguments.preflight is None:
            parser.error("训练必须提供与当前身份一致的 --preflight 正式报告")
        preflight = json.loads(arguments.preflight.read_text(encoding="utf-8"))
        expected = {"schema": "SCUTV14FormalPreflightV1", "source_commit": identity["commit"],
            "asset_sha256": identity["asset_sha256"], "implementation_sha256": identity["adapter_sha256"]}
        for key, value in expected.items():
            if preflight.get(key) != value:
                raise ValueError(f"正式preflight身份不一致：{key}")
        for key in ("physics_verified", "network_interface_verified", "task_frame_verified", "reset_distribution_verified"):
            if preflight.get(key) is not True:
                raise ValueError(f"正式训练前置验收未通过：{key}")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    application = AppLauncher(args).app
    activate_import_paths()
    from .config import SCUTV14OurRobotCfg
    from .environment import SCUTV14Adapter
    from .verify import runtime_checks
    from agent_tasks.direct.wheelbipe.agents.rsl_rl_ppo_cfg import WheelbipeV14FlatDreamWaqPPORunnerCfg

    cfg = SCUTV14OurRobotCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.adapter_output_directory = str(args.output.resolve())
    agent_cfg = WheelbipeV14FlatDreamWaqPPORunnerCfg()
    env = SCUTV14Adapter(cfg)
    write_json(args.output / "environment_config.json", cfg.to_dict())
    write_json(args.output / "agent_config.json", agent_cfg.to_dict())
    if args.verify:
        runtime_checks(env, agent_cfg, args.output, args.control_steps)
    else:
        # 只有显式训练分支创建上游runner和优化器。
        from agent_rl.rsl_rl.env import RslRlVecEnvWrapper
        from agent_rl.rsl_rl.runners import OnPolicyDreamWaqRunner

        wrapper = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
        runner = OnPolicyDreamWaqRunner(wrapper, agent_cfg.to_dict(), log_dir=str(args.output / "training"), device=args.device)
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    env.close()
    application.close()


if __name__ == "__main__":
    main()
