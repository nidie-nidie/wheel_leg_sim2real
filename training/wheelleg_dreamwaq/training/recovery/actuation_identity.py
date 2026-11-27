from pathlib import Path

from .contracts import file_sha256


def build_actuation_identity(controller):
    if controller is None:
        return None
    from .mapped_articulation import ACTUATION_VERSION
    import policy_switching.training.mapped_control as mapped_module

    files = {"single_pose_env": Path(__file__).with_name("single_pose_env.py"),
             "mapped_articulation": Path(__file__).with_name("mapped_articulation.py"),
             "mapped_control": Path(mapped_module.__file__)}
    if controller.response_profile == "actual_mit_velocity_20261124":
        import policy_switching.training.mit_control as control_module
        import supermimic_isaac.mit_velocity_response as response_module

        files.update(mit_control=Path(control_module.__file__), mit_velocity_response=Path(response_module.__file__),
                     actuation_identity=Path(__file__))
    else:
        import supermimic_isaac.pace_response as pace_module

        files["pace_response"] = Path(pace_module.__file__)
        if controller.motor_response is not None:
            import supermimic_isaac.actual_motor_response as motor_module

            files["actual_motor_response"] = Path(motor_module.__file__)
    return {"version": ACTUATION_VERSION, "response_contract": controller.response_contract(),
            "source_sha256": {name: file_sha256(path) for name, path in files.items()}}
