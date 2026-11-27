from .bootstrap import use_frozen_sources


def main():
    import faulthandler
    import traceback

    faulthandler.enable()
    use_frozen_sources()
    from isaaclab.app import AppLauncher
    from .runner import PolicyPair, arguments, execute, validate_args

    parser = arguments(app_arguments=AppLauncher.add_app_launcher_args)
    args = parser.parse_args()
    validate_args(args)
    policies = PolicyPair(walking_profile=args.walking_profile)
    from .resources import isaac_resources
    from .contracts import write_json

    write_json(args.output / "resource_preflight.json", isaac_resources())
    if args.record and not args.enable_cameras:
        raise ValueError("Isaac录制必须同时启用--enable_cameras")
    launcher = AppLauncher(args)
    try:
        if args.motor_transmission == "none":
            from .backends.isaac import IsaacBackend
            backend_type = IsaacBackend
            backend_kwargs = {}
        else:
            from .motor_transmission.isaac_backend import IsaacTransmissionBackend
            backend_type = IsaacTransmissionBackend
            backend_kwargs = {"control_mode": args.motor_transmission}
        backend = backend_type(args.output, device=args.device, pose_ids=tuple(args.poses),
            source_env_ids=tuple(args.sources or args.poses), render=args.record, **backend_kwargs)
        execute(backend, args, policies)
        backend.close()
    except BaseException as error:
        import omni.kit.app

        traceback.print_exc()
        write_json(args.output / "execution_failure.json", {"exception": type(error).__name__, "message": str(error)})
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
