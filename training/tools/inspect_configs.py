import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="读取并验证四组训练配置，不启动仿真或训练")
    parser.add_argument("--walking", type=Path, required=True, help="包含 fudan/scut 的行走配置目录")
    parser.add_argument("--recovery", type=Path, required=True, help="包含 fudan/scut 的起身配置目录")
    args = parser.parse_args()
    from university_reproduction.common.prepare import load_config as walking_config
    from university_reproduction.recovery.prepare import load_config as recovery_config

    rows = []
    for task, directory, loader in (("walking", args.walking, walking_config),
                                    ("recovery", args.recovery, recovery_config)):
        for arm in ("fudan", "scut"):
            path = directory / arm / "train_config.json"
            config = loader(path)
            if config["arm"] != arm or config["run_kind"] != "train":
                raise ValueError(f"训练配置角色不符：{path}")
            rows.append({"family": arm, "task": task, "config": str(path),
                         "num_envs": config["num_envs"], "updates": config["updates"],
                         "identity_sha256": config["comparison_identity_sha256" if task == "walking" else "identity_sha256"]})
    print(json.dumps({"verified": len(rows), "simulator_started": False,
                      "training_started": False, "configs": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
