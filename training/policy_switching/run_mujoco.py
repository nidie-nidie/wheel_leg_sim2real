from .runner import PolicyPair, arguments, execute, validate_args


def main():
    parser = arguments()
    parser.add_argument("--viewer", action="store_true", help="打开MuJoCo实时查看窗口，可旋转视角")
    args = parser.parse_args()
    validate_args(args)
    policies = PolicyPair(walking_profile=args.walking_profile)
    if args.motor_transmission == "none":
        from .backends.mujoco import MujocoBackend
        backend_type = MujocoBackend
        backend_kwargs = {}
    else:
        from .motor_transmission.mujoco_backend import MujocoTransmissionBackend
        backend_type = MujocoTransmissionBackend
        backend_kwargs = {"control_mode": args.motor_transmission}
    backend = backend_type(args.output, pose_ids=tuple(args.poses),
        source_env_ids=tuple(args.sources or args.poses), render=args.record, viewer=args.viewer,
        **backend_kwargs)
    try:
        execute(backend, args, policies)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
