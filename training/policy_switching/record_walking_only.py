import argparse
import traceback

import numpy as np
import torch

from .bootstrap import use_frozen_sources
from .contracts import write_json
from .controller import Controller, Phase
from .policies import PolicyPair
from .runner import arguments, execute, validate_args


class WalkingPolicies:
    def __init__(self):
        pair = PolicyPair()
        self.walking = pair.walking
        self.identity = {**pair.identity, "executed_actors": ["walking"], "recovery_actor_executed": False}

    @torch.inference_mode()
    def act(self, recovery_input, walking_input):
        value = torch.as_tensor(walking_input, dtype=torch.float32)
        if value.ndim != 2 or value.shape[1] != 125 or not torch.isfinite(value).all():
            raise ValueError("独立行走必须使用有限125维真实历史")
        output = self.walking(value).cpu().numpy()
        if output.shape != (len(value), 6) or not np.isfinite(output).all():
            raise ValueError("独立行走Actor输出无效")
        return np.zeros_like(output), output.copy()


class WalkingController(Controller):
    execution_mode = "walking_only_recorded_standing_common_physics"

    def __init__(self, policies, count):
        super().__init__(policies, count)
        self.phase[:] = Phase.WALK_STAND


class StandingBackend:
    def __init__(self, backend):
        self.backend = backend

    def initialize(self):
        from .standalone_state import initialize_standing

        return initialize_standing(self.backend)

    def __getattr__(self, name):
        return getattr(self.backend, name)


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--backend", choices=("isaac", "mujoco"), default="isaac")
    selected, _ = bootstrap.parse_known_args()
    use_frozen_sources()
    parser = argparse.ArgumentParser(parents=[bootstrap], description="从真实站姿单独执行行走Actor并连续录制")
    if selected.backend == "isaac":
        from isaaclab.app import AppLauncher

        parser = arguments(parser, app_arguments=AppLauncher.add_app_launcher_args)
    else:
        parser = arguments(parser)
    args = parser.parse_args()
    validate_args(args)
    policies = WalkingPolicies()
    controller = WalkingController(policies, len(args.poses))
    if args.backend == "isaac":
        from .resources import isaac_resources

        write_json(args.output / "resource_preflight.json", isaac_resources())
        if args.record and not args.enable_cameras:
            raise ValueError("Isaac录像需要--enable_cameras")
        launcher = AppLauncher(args)
        try:
            from .backends.isaac import IsaacBackend

            backend = IsaacBackend(args.output, device=args.device, pose_ids=tuple(args.poses),
                source_env_ids=tuple(args.sources or args.poses), render=args.record)
            execute(StandingBackend(backend), args, policies, controller=controller)
            backend.close()
        except BaseException as error:
            import omni.kit.app

            traceback.print_exc()
            write_json(args.output / "execution_failure.json", {"exception": type(error).__name__, "message": str(error)})
            omni.kit.app.get_app().post_quit(1)
            raise
        finally:
            launcher.app.close()
    else:
        from .backends.mujoco import MujocoBackend

        backend = MujocoBackend(args.output, pose_ids=tuple(args.poses),
            source_env_ids=tuple(args.sources or args.poses), render=args.record)
        try:
            execute(StandingBackend(backend), args, policies, controller=controller)
        finally:
            backend.close()


if __name__ == "__main__":
    main()
