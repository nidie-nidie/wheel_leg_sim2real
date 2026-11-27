from __future__ import annotations

import argparse
from pathlib import Path
import traceback

import torch
import tensordict

from policy_switching.training.service import serve
from .prepare import load_config, write_json


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="机构比较真实Isaac物理服务")
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    args.device = config["device"]
    args.headless = True
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    environment = None
    try:
        from .environment import ComparisonWalkingEnvironment

        environment = ComparisonWalkingEnvironment(config, run_dir)
        serve(environment, config, run_dir)
    except BaseException as error:
        import omni.kit.app

        traceback.print_exc()
        write_json(run_dir / "service_failure.json", {"error": type(error).__name__, "message": str(error),
                                                     "traceback": traceback.format_exc()})
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        if environment is not None:
            environment.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
