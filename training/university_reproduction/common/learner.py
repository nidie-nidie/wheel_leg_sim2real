from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from policy_switching.training.learner import CommonWalkingLearner
from .prepare import ARMS, digest, load_config, write_json


class ComparisonWalkingLearner(CommonWalkingLearner):
    def __init__(self, config, run_dir, resume=None):
        self._capture_export_history = False
        self._real_export_history_captured = False
        super().__init__(config, run_dir, resume)
        self._validate_backend_identity(self.metadata)
        self._capture_export_history = True
        write_json(self.run_dir / "comparison_learner.json", self._comparison_identity())

    def observation(self, history, physical):
        result = super().observation(history, physical)
        if self._capture_export_history:
            self.export_history = history.detach().reshape(-1, 125)[:64].clone()
            self._real_export_history_captured = True
        return result

    def _validate_backend_identity(self, metadata):
        arm = self.config["arm"]
        if metadata.get("university_arm") != arm:
            raise ValueError("物理服务与学习器的机构组不同")
        action = metadata.get("action_schema")
        backend = metadata.get("backend_identity")
        if not isinstance(action, dict) or action.get("joint_names") != ARMS[arm][2]:
            raise ValueError("物理服务动作坐标身份不符")
        if not isinstance(backend, dict) or not backend:
            raise ValueError("物理服务必须提供完整后端身份")
        if metadata.get("comparison_identity_sha256") != self.config["comparison_identity_sha256"]:
            raise ValueError("物理服务与学习器实现摘要不符")

    def _comparison_identity(self):
        return {"university_arm": self.config["arm"],
                "comparison_identity_sha256": self.config["comparison_identity_sha256"],
                "action_schema": deepcopy(self.metadata["action_schema"]),
                "backend_identity": deepcopy(self.metadata["backend_identity"]),
                "shared_learner": "policy_switching.training.learner.CommonWalkingLearner",
                "optimizer_changed": False}

    def load(self, path):
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        self._validate_backend_identity(payload["metadata"])
        for key in ("university_arm", "action_schema", "backend_identity", "comparison_identity_sha256"):
            if payload["metadata"].get(key) != self.metadata.get(key):
                raise ValueError(f"禁止跨机构或跨动作合同恢复：{key}")
        super().load(path)

    def export(self, label):
        if not self._real_export_history_captured:
            raise RuntimeError("导出必须先收到真实物理服务的五帧历史")
        result = super().export(label)
        result.update(self._comparison_identity())
        result["observation_reference"] = self.metadata["observation_reference"]
        destination = self.run_dir / f"export_{label}"
        history_path = destination / "validation_history.npy"
        np.save(history_path, self.export_history.detach().cpu().numpy(), allow_pickle=False)
        result["validation_input"] = {"source": "latest_real_physics_five_frame_history",
                                      "file": history_path.name, "sha256": digest(history_path),
                                      "shape": list(self.export_history.shape)}
        write_json(destination / "deployment.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description="本车共用PPO/CENet的机构比较学习器")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    learner = None
    try:
        learner = ComparisonWalkingLearner(config, args.run_dir, args.resume)
        result = learner.run()
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except BaseException as error:
        traceback.print_exc()
        write_json(args.run_dir / "learner_failure.json", {"exception": type(error).__name__, "message": str(error)})
        raise
    finally:
        if learner is not None:
            learner.client.close()


if __name__ == "__main__":
    main()
