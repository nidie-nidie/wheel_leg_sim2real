from __future__ import annotations

import re


ACTIVE_LEGS = ("jIO", "jIJ", "jAG", "jAB")
WHEELS = ("jwheel_left", "jwheel_right")
ACTIVE_AXES = ACTIVE_LEGS + WHEELS
KP = 19.902319902319903
KD = .5995115995115995
LEG_EFFORT_NM = 18.0
WHEEL_EFFORT_NM = 2.42
ROLE_PAIRS = {
    "front1": ("jIO", "jAG"), "rear1": ("jIJ", "jAB"),
    "front2": ("jOP", "jGH"), "front3": ("jJM", "jBE"),
    "front4": ("jMK", "jEC"), "rear2": ("jKN", "jCF"),
    "wheel": WHEELS,
}
OPTIONAL_ROLES = tuple(
    f"{side}_{role}_{kind}"
    for side in ("left", "right")
    for role in ("spring1", "spring2", "spring1_virtual", "spring_force", "guide")
    for kind in ("joint", "link")
) + ("gimbal_yaw_joint", "gimbal_pitch_joint", "gimbal_yaw_link", "gimbal_pitch_link")


def resolve_roles(expressions, available_names, *, kind):
    if expressions is None:
        return []
    patterns = [expressions] if isinstance(expressions, str) else list(expressions)
    aliases = {"base_link": "base_link"}
    for role, names in ROLE_PAIRS.items():
        for side, actual in zip(("left", "right"), names, strict=True):
            aliases[f"{side}_{role}_{kind}"] = actual
    resolved = []
    for expression in patterns:
        regex = re.compile(expression)
        actual_matches = [name for name in available_names if regex.fullmatch(name)]
        alias_matches = [actual for alias, actual in aliases.items() if regex.fullmatch(alias)]
        absent_matches = [name for name in OPTIONAL_ROLES if regex.fullmatch(name)]
        matches = actual_matches + alias_matches
        if not matches and not absent_matches:
            raise ValueError(f"未知或缺失的本车 {kind} 查询：{expression}")
        for name in matches:
            if name not in available_names:
                raise ValueError(f"角色映射缺少真实 {kind}：{name}")
            if name not in resolved:
                resolved.append(name)
    return resolved

