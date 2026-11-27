from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy_switching.contracts import digest, write_json


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    case = json.loads(args.case.read_text(encoding="utf-8"))
    launcher = AppLauncher(args)
    backend = None
    try:
        from university_reproduction.evaluation.backend import create_backend

        backend = create_backend(case, args.device, args.output)
        geometry = backend.geometry
        arrays = {f"hull_{index}": hull.cpu().numpy() for index, hull in enumerate(geometry.hulls)}
        np.savez_compressed(args.output / "geometry.npz", **arrays)
        write_json(args.output / "geometry_identity.json", geometry.identity)
        expected = json.loads((args.case.parent / "backend.json").read_text(encoding="utf-8"))["metadata"]["geometry"]
        if tuple(geometry.identity["body_names"]) != tuple(expected["body_names"]):
            raise ValueError("真实凸包导出刚体顺序不同")
        maximum = 0.
        for index, (actual, original) in enumerate(zip(geometry.identity["colliders"], expected["colliders"], strict=True)):
            for key in ("body_name", "body_index", "vertex_count", "convex_count"):
                if actual[key] != original[key]:
                    raise ValueError(f"凸包导出身份不同：{index}.{key}")
            for key in ("minimum_link_m", "maximum_link_m"):
                difference = float(np.max(np.abs(np.asarray(actual[key]) - original[key])))
                maximum = max(maximum, difference)
                if difference > 1e-9:
                    raise ValueError(f"凸包导出边界不同：{index}.{key}")
        if geometry.identity["loops"] != expected["loops"]:
            raise ValueError("导出闭合锚点不同")
        write_json(args.output / "completion.json", {"completed": True, "arm": case["arm"],
            "source_case": {"path": str(args.case), "sha256": digest(args.case)},
            "maximum_bounds_difference_m": maximum,
            "geometry": {"path": str(args.output / "geometry.npz"), "sha256": digest(args.output / "geometry.npz")},
            "identity": {"path": str(args.output / "geometry_identity.json"),
                         "sha256": digest(args.output / "geometry_identity.json")}})
        print("COOKED_GEOMETRY_EXPORTED " + case["arm"], flush=True)
    finally:
        if backend is not None:
            backend.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
