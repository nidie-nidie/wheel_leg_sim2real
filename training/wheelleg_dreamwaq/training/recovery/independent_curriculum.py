from __future__ import annotations

import math


FRACTION_KEYS = ("fallen_fraction", "standing_fraction", "perturbed_fraction")
_STAGES = ((1, 2000, (0.0, 0.8, 0.2)),
           (2001, 5000, (0.3, 0.5, 0.2)),
           (5001, 8000, (0.6, 0.2, 0.2)))


def default_curriculum_updates() -> list[dict]:
    return [{"start_update": start, "end_update": end,
             **dict(zip(FRACTION_KEYS, fractions))}
            for start, end, fractions in _STAGES]


def validate_curriculum_initialization(initialization: dict, *, require_curriculum: bool = False,
                                       require_initial_stage: bool = True) -> None:
    fractions = tuple(initialization[key] for key in FRACTION_KEYS)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in fractions):
        raise ValueError("课程初态比例必须为有限数值")
    if fractions not in tuple(stage[2] for stage in _STAGES):
        raise ValueError("课程初态比例必须符合0/80/20、30/50/20或60/20/20")
    stages = initialization.get("curriculum_updates")
    if stages is None:
        if require_curriculum:
            raise ValueError("正式训练必须提供完整8000次更新课程")
        if require_initial_stage and fractions != _STAGES[0][2]:
            raise ValueError("固定接口初态比例必须为0/80/20")
        return
    expected = default_curriculum_updates()
    if not isinstance(stages, list) or len(stages) != len(expected):
        raise ValueError("课程必须包含2000、3000、3000次更新三个阶段")
    for actual, required in zip(stages, expected):
        if (not isinstance(actual, dict) or set(actual) != set(required)
                or type(actual["start_update"]) is not int or type(actual["end_update"]) is not int
                or any(isinstance(actual[key], bool) or not isinstance(actual[key], (int, float))
                       for key in FRACTION_KEYS) or actual != required):
            raise ValueError("课程阶段边界和比例必须符合已授权的8000次更新安排")
    if require_initial_stage and fractions != _STAGES[0][2]:
        raise ValueError("课程配置的初始比例必须为0/80/20")


def curriculum_state(initialization: dict, completed_updates: int) -> dict:
    validate_curriculum_initialization(initialization, require_initial_stage=False)
    if type(completed_updates) is not int or completed_updates < 0:
        raise ValueError("课程已完成更新数必须为非负整数")
    stages = initialization.get("curriculum_updates")
    if stages is None:
        return {"stage_index": 1, "start_update": 1, "end_update": None,
                "next_update": completed_updates + 1, "finished": False,
                **{key: initialization[key] for key in FRACTION_KEYS}}
    final_update = stages[-1]["end_update"]
    if completed_updates > final_update:
        raise ValueError("课程已完成更新数超出8000次预算")
    # 边界更新完成后，下一次rollout的reset使用新阶段；正在运行的回合继续执行。
    selected = next((index for index, stage in enumerate(stages)
                     if completed_updates < stage["end_update"]), len(stages) - 1)
    return {"stage_index": selected + 1, **stages[selected],
            "next_update": completed_updates + 1, "finished": completed_updates == final_update}


def initialization_for_update(initialization: dict, completed_updates: int) -> dict:
    state = curriculum_state(initialization, completed_updates)
    return {**initialization, **{key: state[key] for key in FRACTION_KEYS}}


def initialization_probabilities(initialization: dict) -> tuple[float, ...]:
    validate_curriculum_initialization(initialization, require_initial_stage=False)
    return ((initialization["fallen_fraction"] / 5.0,) * 5
            + (initialization["standing_fraction"], initialization["perturbed_fraction"]))
