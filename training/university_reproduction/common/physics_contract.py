from __future__ import annotations

from copy import deepcopy


def default_physics_contract():
    return {"schema": "UniversityMechanismPhysicsContractV2", "scope": "common_default",
            "solver_type": 0, "solver": "PGS", "physics_dt": .005, "control_dt": .02,
            "position_iterations": 96, "velocity_iterations": 4, "loop_threshold_m": .005,
            "loop_failure": "stop_run", "learning_invalid_on_loop": False}


def contract_for_recovery(arm):
    if arm not in ("fudan", "scut"):
        raise ValueError("未知起身机构物理合同")
    contract = default_physics_contract()
    if arm == "scut":
        contract.update(scope="scut_recovery", solver_type=1, solver="TGS",
                        loop_failure="isolate_environment_and_fail_episode", learning_invalid_on_loop=True)
    return contract


def contract_for_diagnostic():
    contract = contract_for_recovery("scut")
    contract.update(scope="scut_recovery_diagnostic_pgs", solver_type=0, solver="PGS")
    return contract


def validate_physics_contract(contract):
    accepted = (default_physics_contract(), contract_for_recovery("scut"), contract_for_diagnostic())
    if not isinstance(contract, dict) or contract not in accepted:
        raise ValueError("求解器或闭链故障处置合同无效")
    expected = next(item for item in accepted if item == contract)
    if any(type(contract[key]) is not type(value) for key, value in expected.items()):
        raise TypeError("物理合同字段类型无效")
    return deepcopy(contract)


def solver_readback(env, physics_contract=None):
    from pxr import PhysxSchema, UsdPhysics

    contract = validate_physics_contract(default_physics_contract() if physics_contract is None else physics_contract)
    stage = env.sim.stage
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise ValueError(f"必须只有一个实际 PhysicsScene：{[str(prim.GetPath()) for prim in scenes]}")
    solver = PhysxSchema.PhysxSceneAPI(scenes[0]).GetSolverTypeAttr().Get()
    if solver != contract["solver"]:
        raise ValueError(f"实际求解器与合同不同：{solver}, expected={contract['solver']}")
    paths = list(env.robot.root_physx_view.prim_paths)
    if len(paths) != env.num_envs or len(set(paths)) != len(paths):
        raise ValueError("实际 articulation 路径未唯一覆盖全部环境")
    for path in paths:
        api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(path))
        position = api.GetSolverPositionIterationCountAttr().Get()
        velocity = api.GetSolverVelocityIterationCountAttr().Get()
        if (position, velocity) != (contract["position_iterations"], contract["velocity_iterations"]):
            raise ValueError(f"实际 articulation 求解迭代错误：{path}, position={position}, velocity={velocity}")
    return {"scene_path": str(scenes[0].GetPath()), "solver": solver,
            "position_iterations": contract["position_iterations"],
            "velocity_iterations": contract["velocity_iterations"], "checked_environments": len(paths),
            "source": "stage.PhysxSceneAPI/PhysxArticulationAPI"}
