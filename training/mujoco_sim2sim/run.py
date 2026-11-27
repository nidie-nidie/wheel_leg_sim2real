from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

from policy_switching.contracts import digest, write_json
from university_reproduction.evaluation.run import code_identity
from university_reproduction.evaluation.sources import prepare_source
from university_reproduction.paths import configured_path, project_path, runtime_path


ROOT = Path(__file__).resolve().parents[1]
ISAAC = configured_path("paired_isaac_evaluation", "archives/wheel_leg_rl_runs/four_policy_evaluation_20261126_b")
GEOMETRY = configured_path("mujoco_geometry", "outputs/mujoco_geometry_20261126")
OUTPUT = ROOT / "runs/mujoco_sim2sim"
CASES = (("fudan_walking", "fudan", "walking", "fudan_walking"),
         ("scut_walking", "scut", "walking", "scut_walking_pgs"),
         ("fudan_recovery", "fudan", "recovery", "fudan_recovery"),
         ("scut_recovery", "scut", "recovery", "scut_recovery_tgs"),
         ("fudan_switch", "fudan", "switch", "fudan_switch"),
         ("scut_switch", "scut", "switch", "scut_switch_tgs"))
SOLVER = {"name": "Newton", "iterations": 100, "tolerance": 1e-10, "integrator": "implicitfast",
          "physics_dt_s": .001, "pace_dt_s": .005, "control_dt_s": .02}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sealed(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def check_records(records):
    for row in records:
        if sealed(row["path"]) != row:
            raise ValueError(f"MuJoCo封存文件改变：{row['path']}")


def implementation_records():
    records = {row["path"]: row for row in code_identity()}
    for path in (*Path(__file__).parent.glob("*.py"), *Path(__file__).parent.glob("*.md")):
        row = sealed(path)
        records[row["path"]] = row
    return sorted(records.values(), key=lambda row: row["path"])


def source_records(directory, geometry):
    initial = read(directory / "initial.json")
    paths = [directory / name for name in ("case.json", "backend.json", "initial.json", "initial.npz", "summary.json")]
    paths.append(project_path(initial["parameters"]["readback_path"]))
    paths.extend(geometry / name for name in ("geometry.npz", "geometry_identity.json", "completion.json"))
    original = {project_path(row["path"]): row for row in read(directory / "summary.json")["files"]}
    for path in paths[:6]:
        if path.name == "summary.json":
            continue
        recorded = original.get(path.resolve())
        if recorded is None or (path.stat().st_size, digest(path)) != (recorded["bytes"], recorded["sha256"]):
            raise ValueError(f"Isaac配对文件缺少原封存摘要或内容改变：{path}")
    return [sealed(path) for path in sorted(set(paths))]


def source_contract(source):
    """Compare numerical/source identities while allowing an audited file relocation."""
    def normalize(value):
        if isinstance(value, dict):
            if {"path", "bytes", "sha256"}.issubset(value):
                return {key: normalize(item) for key, item in value.items() if key != "path"}
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value
    # Required publication evidence is checked by prepare_source; original initial
    # state evidence is separately verified against its original summary below.
    excluded = {"model_verification", "metadata_records", "verified", "deployment_import",
                "historical_metadata_references_not_loaded", "publication_verification_scope"}
    return normalize({key: value for key, value in source.items()
                      if key not in excluded and not key.startswith("published_")})


def plan(output, geometry_root):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sources = {arm: {task: prepare_source(arm, task) for task in ("walking", "recovery")}
               for arm in ("fudan", "scut")}
    cases = []
    for name, arm, task, source_name in CASES:
        directory = ISAAC / source_name
        original = read(directory / "case.json")
        summary = read(directory / "summary.json")
        if (original["arm"], original["task"], original["num_envs"], original["video"], summary["completed"]) != (arm, task, 128, False, True):
            raise ValueError("MuJoCo配对来源必须为完整128环境Isaac量化会话")
        selected = ("walking", "recovery") if task == "switch" else (task,)
        for key in selected:
            current_contract = source_contract(sources[arm][key])
            isaac_contract = source_contract(original["sources"][key])
            if current_contract != isaac_contract:
                raise ValueError("MuJoCo模型与Isaac配对模型来源不同")
        geometry = Path(geometry_root).resolve() / arm
        completion = read(geometry / "completion.json")
        if completion["completed"] is not True or completion["arm"] != arm:
            raise ValueError("缺少真实cooked几何导出完成证据")
        for key in ("geometry", "identity"):
            if digest(project_path(completion[key]["path"])) != completion[key]["sha256"]:
                raise ValueError("真实cooked几何文件摘要不同")
        cases.append({"name": name, "arm": arm, "task": task, "num_envs": 128,
            "seed": original["seed"], "seed_semantics": "sealed_Isaac_source_identity_no_new_randomization",
            "source_case": str(directory.resolve()), "source_records": source_records(directory, geometry),
            "sources": {key: sources[arm][key] for key in selected}, "video": False,
            "env_indices": list(range(128)), "solver": deepcopy(SOLVER),
            "geometry_file": str((geometry / "geometry.npz").resolve()),
            "geometry_identity": str((geometry / "geometry_identity.json").resolve()),
            "training_solvers": {key: sources[arm][key]["training_solver"] for key in selected},
            "source_Isaac_solver": original["solver"], "inference_batch_rows": 1,
            "source_Isaac_checkpoint_verifications": {key: original["sources"][key]["model_verification"]
                                                       for key in selected},
            "source_contract_identical_excluding_runtime_verification_and_audited_file_locations": True})
    for case in cases[-2:]:
        cases.append({**deepcopy(case), "name": case["name"] + "_video", "num_envs": 8,
            "video": True, "env_indices": list(range(8)),
            "quantitative_case": str((output / case["name"]).resolve()),
            "subset_replay_of": case["name"], "new_randomized_session": False})
    document = {"schema": "MuJoCoFourPolicyEvaluationPlanV1", "cases": cases,
        "implementation_records": implementation_records(), "world_model": False, "gate_observations": "truth",
        "selection": "four_final_1000_update_checkpoints_only", "inference_batch_rows": 1, "torch_threads": 1,
        "solver": deepcopy(SOLVER), "quantitative_samples": 128, "poses": 8, "instances_per_pose": 16,
        "video_scope": "exact_replay_of_first_eight_MuJoCo_quantitative_instances",
        "parameter_source": str(ISAAC.resolve()), "training": False, "thresholds_changed": False}
    output.mkdir(parents=True)
    write_json(output / "plan.json", document)
    return document


def compile_report(output, document, batch):
    quantitative, videos = {}, {}
    for row in batch["results"]:
        if digest(row["summary"]) != row["summary_sha256"]:
            raise ValueError("MuJoCo结果封存摘要改变")
        summary = read(row["summary"])
        case = summary["case"]
        if summary["smoke_only"] or not summary["completed"] or not summary["tool_completed"]:
            raise ValueError("MuJoCo交付需要完整正式测试")
        if case["video"]:
            if not summary["subset_replay"]["passed"]:
                raise ValueError("MuJoCo录像子集未通过精确重放")
            videos[case["name"]] = {"summary": sealed(row["summary"]), "video": summary["video"],
                "recording": summary["recording"], "subset_replay": summary["subset_replay"]}
        else:
            if summary["sample_count"] != 128:
                raise ValueError("MuJoCo量化分母必须为128")
            quantitative[case["name"]] = {"summary": sealed(row["summary"]), "passed": summary["success"],
                "recovered": summary["recovery_success"], "entered_walking": summary["entered_walking"],
                "controller_completed": sum(item["controller_success"] for item in summary["cases"]),
                "failure_reasons": summary["failure_reason_counts"], "by_initial_pose": summary["by_initial_pose"],
                "accepted_fixed_samples": summary["accepted_fixed_samples"],
                "quality_failure_without_controller_failure": sum(item["controller_success"] and not item["passed"] for item in summary["cases"]),
                "source_checkpoint_verifications": summary["source_checkpoint_verifications"],
                "source_Isaac_checkpoint_verifications": case["source_Isaac_checkpoint_verifications"],
                "training_solvers": case["training_solvers"], "source_Isaac_solver": case["source_Isaac_solver"]}
    if len(quantitative) != 6 or len(videos) != 2:
        raise ValueError("MuJoCo六项量化与两项组合录像不完整")
    delivery = {"schema": "MuJoCoFourPolicyEvaluationDeliveryV1", "completed": True,
        "world_model": False, "gate_observations": "truth", "hardware_verified": False,
        "solver": document["solver"], "quantitative": quantitative, "videos": videos,
        "plan": sealed(output / "plan.json"), "batch": sealed(output / "batch.json"),
        "training_or_thresholds_changed": False, "inference_batch_rows": 1}
    write_json(output / "delivery.json", delivery)
    names = {"fudan_walking": "复旦行走", "scut_walking": "华工行走", "fudan_recovery": "复旦起身",
             "scut_recovery": "华工起身", "fudan_switch": "复旦起身→行走", "scut_switch": "华工起身→行走"}
    lines = ["# 四份最终策略MuJoCo配对评测", "", "固定原1000次更新检查点，沿用Isaac量化会话的128套初态和物理参数，每姿态16套。",
        "策略20ms、PACE5ms、物理1ms，Newton100次迭代。CPU逐环境推理；没有训练或调整任务门槛。", "",
        "| 测试 | 控制流程完成 | 全部能力通过 | 起身条件成功 |", "| --- | --- | --- | --- |"]
    for name, row in quantitative.items():
        recovered = str(row["recovered"]["successes"]) + "/128" if "walking" not in name else "未安排"
        lines.append(f"| {names[name]} | {row['controller_completed']}/128 | {row['passed']['successes']}/128 | {recovered} |")
    lines.extend(("", "失败与未执行段保留在初始试次分母；流程完成后仍需逐段满足高度、轮部支撑、非轮承重、停车速度和移动/转向幅度。", ""))
    for name, row in quantitative.items():
        reasons = "；".join(f"{key}：{value}" for key, value in row["failure_reasons"].items()) or "无控制器或物理终止"
        lines.append(f"- {names[name]}：{reasons}；流程完成但能力未过{row['quality_failure_without_controller_failure']}条。[逐环境结果]({Path(row['summary']['path']).as_posix()})。")
    lines.extend(("", "MuJoCo Newton与PhysX PGS/TGS属于不同引擎。华工行走原训练PGS、起身TGS，来源分别记录；配对参数和初态相同不能保证接触求解完全相同。",
        "两个Actor不使用真实高度、接触或真实线速度，切换门控仍使用仿真真值。此结果不构成实机或sim2real验收。",
        "华工起身原跨设备导出检查失败和缺少原completion状态保留，使用同权重、同设备回读通过的明确独立来源证据。", "", "## 组合录像", ""))
    for name, row in videos.items():
        lines.append(f"- [{names[name.removesuffix('_video')]}]({Path(row['video']['path']).as_posix()})：同量化会话前8实例精确子集重放；[控制轨迹核对]({Path(row['summary']['path']).as_posix()})。")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return delivery


def execute(output, document):
    aggregate = {"schema": "MuJoCoFourPolicyEvaluationBatchV1", "completed": False, "results": []}
    environment = dict(os.environ)
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    for case in document["cases"]:
        check_records(document["implementation_records"])
        check_records(case["source_records"])
        destination = output / case["name"]
        command = [str(runtime_path("mujoco")), "-B", "-m", "mujoco_sim2sim.worker", "--plan", str(output / "plan.json"),
                   "--case", case["name"], "--output", str(destination)]
        print(json.dumps({"event": "mujoco_evaluation_started", "case": case["name"]}), flush=True)
        with (output / f"{case['name']}.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            write_json(output / f"{case['name']}.process.json", {"pid": process.pid, "command": command})
            code = process.wait()
        if code:
            write_json(output / "batch.json", {**aggregate, "failed_case": case["name"], "exit_code": code})
            raise RuntimeError(f"MuJoCo评测工具失败：{case['name']}，查看原始日志和failure")
        summary_path = destination / "summary.json"
        summary = read(summary_path)
        if not summary["completed"] or summary["smoke_only"]:
            raise ValueError("MuJoCo子进程未产生完整正式结果")
        aggregate["results"].append({"case": case["name"], "summary": str(summary_path),
            "summary_sha256": digest(summary_path), "accepted": summary["accepted"]})
        write_json(output / "batch.json", aggregate)
        print(json.dumps({"event": "mujoco_evaluation_completed", **aggregate["results"][-1]}), flush=True)
    aggregate["completed"] = True
    write_json(output / "batch.json", aggregate)
    compile_report(output, document, aggregate)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="准备及顺序运行四最终策略MuJoCo评测")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--geometry-root", type=Path, default=GEOMETRY)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    document = plan(args.output, args.geometry_root)
    print(json.dumps({"prepared": True, "cases": len(document["cases"]), "output": str(args.output)}), flush=True)
    if not args.prepare_only:
        execute(args.output, document)


if __name__ == "__main__":
    main()
