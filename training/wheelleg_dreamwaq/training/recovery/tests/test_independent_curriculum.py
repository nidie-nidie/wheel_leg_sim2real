from collections import Counter
from copy import deepcopy
import json

import pytest
import torch

from recovery.contracts import PROJECT_ROOT
from recovery.independent_config import validate_independent_config
from recovery.independent_curriculum import (FRACTION_KEYS, curriculum_state, default_curriculum_updates,
    initialization_for_update, initialization_probabilities, validate_curriculum_initialization)
from recovery.independent_poses import IndependentPoseBank, TRAIN_SOURCES
from recovery.randomization import RecoveryRandomization, RecoveryRandomizationV1


@pytest.fixture
def configured_curriculum():
    path = PROJECT_ROOT / "recovery/artifacts/independent-stand-curriculum-start-20261029/curriculum_start_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["initialization"]["curriculum_updates"] = default_curriculum_updates()
    config["ppo"]["max_iterations"] = 8000
    return config


@pytest.mark.parametrize("completed,stage,expected", [
    (0, 1, (0., .8, .2)), (1999, 1, (0., .8, .2)),
    (2000, 2, (.3, .5, .2)), (2001, 2, (.3, .5, .2)),
    (4999, 2, (.3, .5, .2)), (5000, 3, (.6, .2, .2)),
    (7999, 3, (.6, .2, .2)), (8000, 3, (.6, .2, .2))])
def test_next_rollout_uses_exact_authorized_stage_boundaries(configured_curriculum, completed, stage, expected):
    initial = configured_curriculum["initialization"]
    original = deepcopy(initial)
    state = curriculum_state(initial, completed)
    current = initialization_for_update(initial, completed)
    assert state["stage_index"] == stage
    assert state["next_update"] == completed + 1
    assert state["finished"] == (completed == 8000)
    assert tuple(current[key] for key in FRACTION_KEYS) == expected
    assert initialization_probabilities(current) == pytest.approx((expected[0] / 5.,) * 5 + expected[1:])
    assert initial == original
    assert current["train_ids"] is initial["train_ids"]
    assert current["test_ids"] is initial["test_ids"]


@pytest.mark.parametrize("completed", [-1, 8001, 1.5, True])
def test_invalid_global_update_is_rejected(configured_curriculum, completed):
    with pytest.raises(ValueError):
        curriculum_state(configured_curriculum["initialization"], completed)


@pytest.mark.parametrize("change", ["missing_stage", "extra_stage", "gap", "overlap", "budget",
    "fraction", "unknown_key", "boolean_boundary", "boolean_fraction"])
def test_modified_schedule_is_rejected(configured_curriculum, change):
    initial = configured_curriculum["initialization"]
    stages = initial["curriculum_updates"]
    if change == "missing_stage":
        stages.pop()
    elif change == "extra_stage":
        stages.append(deepcopy(stages[-1]))
    elif change == "gap":
        stages[1]["start_update"] = 2002
    elif change == "overlap":
        stages[1]["start_update"] = 2000
    elif change == "budget":
        stages[-1]["end_update"] = 8001
    elif change == "fraction":
        stages[1].update(fallen_fraction=.4, standing_fraction=.4)
    elif change == "unknown_key":
        stages[1]["progress"] = .5
    elif change == "boolean_boundary":
        stages[0]["start_update"] = True
    elif change == "boolean_fraction":
        stages[0]["fallen_fraction"] = False
    with pytest.raises(ValueError):
        validate_curriculum_initialization(initial)


@pytest.mark.parametrize("fraction", [float("nan"), float("inf"), -.1, .4, True, "0.0"])
def test_invalid_current_source_fraction_is_rejected(configured_curriculum, fraction):
    initial = configured_curriculum["initialization"]
    initial["fallen_fraction"] = fraction
    with pytest.raises(ValueError):
        initialization_probabilities(initial)


def test_formal_budget_and_source_table_are_required(configured_curriculum):
    validate_independent_config(configured_curriculum)
    configured_curriculum["initialization"].pop("curriculum_updates")
    with pytest.raises(ValueError, match="课程"):
        validate_independent_config(configured_curriculum)


@pytest.mark.parametrize("task,count,updates,valid", [
    ("formal_training", 4096, 4000, False), ("formal_training", 4, 8000, False),
    ("interface_validation", 4, 4, True), ("interface_validation", 4096, 2, False),
    ("resource_validation", 4096, 4, True), ("resource_validation", 4, 4, False),
    ("resource_validation", 4096, 5, False)])
def test_task_budgets_remain_distinct(configured_curriculum, task, count, updates, valid):
    configured_curriculum["environment"].update(task_type=task, num_envs=count)
    configured_curriculum["ppo"]["max_iterations"] = updates
    if valid:
        validate_independent_config(configured_curriculum)
    else:
        with pytest.raises(ValueError):
            validate_independent_config(configured_curriculum)


def test_fixed_small_interface_and_resource_validation_allow_start_distribution(configured_curriculum):
    configured_curriculum["initialization"].pop("curriculum_updates")
    for task, count in (("interface_validation", 4), ("resource_validation", 4096)):
        configured_curriculum["environment"].update(task_type=task, num_envs=count)
        configured_curriculum["ppo"]["max_iterations"] = 2
        validate_independent_config(configured_curriculum)


@pytest.mark.parametrize("completed,expected", [(0, (0., .8, .2)),
    (2000, (.3, .5, .2)), (5000, (.6, .2, .2))])
def test_real_pose_bank_sampling_follows_each_stage_and_preserves_splits(configured_curriculum, completed, expected):
    bank = IndependentPoseBank.load(configured_curriculum["environment"]["pose_bank_path"])
    initial = initialization_for_update(configured_curriculum["initialization"], completed)
    assert bank.validate_split_ids(initial)["passed"]
    randomization = RecoveryRandomization(4096, 42002, profile=RecoveryRandomizationV1(enabled=False))
    sampled = bank.sample(torch.arange(4096), randomization, initial)
    counts = Counter(record["source"] for record in sampled)
    observed = (sum(counts[source] for source in TRAIN_SOURCES[:5]), counts["standing"], counts["perturbed"])
    assert tuple(value / 4096 for value in observed) == pytest.approx(expected, abs=.035)
    assert all(record["split"] == "train" for record in sampled)
    assert all(record["record_id"] in initial["train_ids"][record["source"]] for record in sampled)
    assert all(record["record_id"] not in initial["test_ids"][record["source"]] for record in sampled)
    if expected[0] == 0.:
        assert observed[0] == 0
    else:
        assert all(counts[source] > 0 for source in TRAIN_SOURCES[:5])


def test_boundary_sampling_replays_from_actual_randomization_state(configured_curriculum):
    bank = IndependentPoseBank.load(configured_curriculum["environment"]["pose_bank_path"])
    initial = configured_curriculum["initialization"]
    first = RecoveryRandomization(32, 42002, profile=RecoveryRandomizationV1(enabled=False))
    bank.sample(torch.arange(32), first, initialization_for_update(initial, 1999))
    saved = deepcopy(first.state_dict())
    expected = bank.sample(torch.arange(32), first, initialization_for_update(initial, 2000))
    restored = RecoveryRandomization(32, 42002, profile=RecoveryRandomizationV1(enabled=False))
    restored.load_state_dict(saved)
    actual = bank.sample(torch.arange(32), restored, initialization_for_update(initial, 2000))
    assert [record["record_id"] for record in actual] == [record["record_id"] for record in expected]
