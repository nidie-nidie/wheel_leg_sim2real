import ast
import math
from pathlib import Path


def load_joint_seed(path: Path) -> dict[str, float]:
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments = [node.value for node in module.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "WHEELLEG_CFG" for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError("原资产必须具有唯一WHEELLEG_CFG赋值")
    articulation = assignments[0]
    if not (isinstance(articulation, ast.Call) and isinstance(articulation.func, ast.Name)
            and articulation.func.id == "ArticulationCfg"):
        raise ValueError("原资产必须由ArticulationCfg定义")
    initial = [keyword.value for keyword in articulation.keywords if keyword.arg == "init_state"]
    if not (len(initial) == 1 and isinstance(initial[0], ast.Call)
            and isinstance(initial[0].func, ast.Attribute) and initial[0].func.attr == "InitialStateCfg"
            and isinstance(initial[0].func.value, ast.Name) and initial[0].func.value.id == "ArticulationCfg"):
        raise ValueError("原初值必须由ArticulationCfg.InitialStateCfg定义")
    positions = [keyword.value for keyword in initial[0].keywords if keyword.arg == "joint_pos"]
    if len(positions) != 1:
        raise ValueError("原初值必须具有唯一joint_pos")
    values = ast.literal_eval(positions[0])
    if (not isinstance(values, dict) or len(values) != 26
            or any(not isinstance(name, str) or type(value) not in (int, float) or not math.isfinite(value)
                   for name, value in values.items())):
        raise ValueError("原闭环初值必须为26个有限关节位置")
    return {name: float(value) for name, value in values.items()}
