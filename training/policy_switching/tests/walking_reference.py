from pathlib import Path
import json
import sys

import numpy as np
import torch

from policy_switching.contracts import ROOT, WALKING_RUN

# 独立进程直接加载原行走TaskConfig，连同原任务完整依赖验证。
sys.path.insert(0, str(ROOT / "wheelleg_dreamwaq/training"))
sys.path.insert(0, str(ROOT / "dreamwaq_supermimic_official/src"))
from supermimic_isaac.task import TaskConfig, actor_observation


def main():
    task = TaskConfig(json.loads((WALKING_RUN / "export_final/task.json").read_text(encoding="utf-8")))
    data = np.load(WALKING_RUN / "video_20261121/trajectory.npz")
    outputs = {}
    for index in (0, 1, 10, 300, 499):
        previous = torch.zeros(8, 6) if index == 0 else torch.tensor(data["action"][index - 1])
        outputs[str(index)] = actor_observation(torch.tensor(data["current_state"][index]),
            torch.tensor(data["command"][index]), previous, task,
            reference=torch.tensor([.33367157, -.37150037, .33367112, .37148619])).numpy()
    np.savez(Path(sys.argv[1]), **outputs)


if __name__ == "__main__":
    main()
