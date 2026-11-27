import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.testing._comparison import default_tolerances


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from university_reproduction.evaluation import sources as frozen_sources


FAMILIES = ("fudan", "scut")
TASKS = ("walking", "recovery")
ATOL = 1e-6
NETWORK_RTOL, NETWORK_ATOL = default_tolerances(torch.float32)
GEOMETRY_PATH = ROOT / "policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml"
GEOMETRY_SHA = "107b1f7123973dd6d7a9abd3e08d1a842908f15a7ccf5e6b7c38c1d569d8e2c0"
PACE_RESPONSE_PATH = ROOT / "dreamwaq_supermimic_official/src/supermimic_isaac/mit_velocity_response.py"
PACE_RESPONSE_SHA = "9319282a06f000f0634c483f81642f2c7700fed110a2697c63083d0c6553bb25"
VIRTUAL = ["jIO", "jOP", "jAG", "jGH", "jwheel_left", "jwheel_right"]
ACTUAL = ["jIO", "jIJ", "jAG", "jAB", "jwheel_left", "jwheel_right"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def file_record(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def require_equal(actual, expected, description):
    if actual != expected:
        raise ValueError(description + " differs")


def verify_record(record):
    actual = file_record(record["path"])
    require_equal((actual["bytes"], actual["sha256"]), (record["bytes"], record["sha256"]), "sealed file " + str(record["path"]))
    return actual


def stable_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


class InferenceGraph(nn.Module):
    def __init__(self, policy, task):
        super().__init__()
        self.task = task
        self.actor = policy.actor
        if task == "walking":
            self.encoder = policy.cenet.encoder

    def forward(self, history):
        if self.task == "walking":
            features = self.encoder(history)
            return self.actor(torch.cat((history[:, -25:], features[:, :19]), dim=-1))
        return self.actor(history)


def validate_action(source):
    family, task = source["arm"], source["task"]
    if family not in FAMILIES or task not in TASKS:
        raise ValueError("Unsupported policy family/task")
    action = source["action_contract"]
    frozen_sources._check_action(family, action)
    require_equal(action["axis_names"], VIRTUAL if family == "fudan" else ACTUAL, "action axes")
    require_equal(action["observation_axis_names"], VIRTUAL, "observation axes")
    require_equal(action["wheel_signs"], [1.0, -1.0], "wheel directions")
    require_equal((action["leg_action_scale_rad"], action["wheel_action_scale_rad_s"], action["raw_action_clipped"]), (.35, 25.0, False), "action scaling/clipping")
    require_equal(action["target_types"], ["position_rad"] * 4 + ["velocity_rad_s"] * 2, "action units")
    require_equal(action["action_reference_rad"], source["action_reference_rad"], "action reference identity")
    for key in ("action_reference_rad", "observation_reference_rad"):
        reference = np.asarray(action[key])
        if reference.shape != (4,) or not np.isfinite(reference).all():
            raise ValueError("Nonfinite/malformed reference " + key)
    backend = source["training_backend_identity"]
    require_equal(backend["action_contract"], action, "backend action identity")
    require_equal((backend["physics_dt"], backend["dt"], backend["decimation"]), (.005, .02, 4), "control timing")
    require_equal(backend["pace_contract"]["model_sha256"], source["pace"]["sha256"], "PACE model identity")
    require_equal(source["pace"]["sha256"], frozen_sources.PACE_SHA256, "current deployed response coefficients")
    require_equal(backend["pace_contract"]["runtime_contract"]["nominal_actual_effort_limits_nm"], [18.0] * 4 + [2.42] * 2, "nominal capability")
    require_equal(source["asset"]["sha256"], action["asset_sha256"], "action asset identity")
    require_equal(source["asset"]["sha256"], source["config"]["backend_asset"]["sha256"], "configured asset identity")


def sealed_json(source, name):
    records = {str(Path(row["path"]).resolve()): row for row in source["metadata_records"] if Path(row["path"]).name == name}
    if len(records) != 1:
        raise ValueError("Expected one sealed metadata file " + name)
    record = next(iter(records.values()))
    return read_json(verify_record(record)["path"])


def load_compatible_source(path):
    envelope = read_json(path)
    require_equal(envelope["schema"], "H723CompatibleCheckpointSourceV1", "replacement source schema")
    source = deepcopy(envelope["source"])
    validate_action(source)
    checkpoint = verify_record(source["checkpoint"])
    for record in source["metadata_records"]:
        verify_record(record)
    for name in ("actor", "history", "deployment"):
        verify_record(source["export"][name])
    verify_record(source["pace"])
    payload = frozen_sources._load_checkpoint(checkpoint["path"])
    task, family = source["task"], source["arm"]
    if task == "walking":
        require_equal(payload["schema_version"], "common_walking_checkpoint_v1", "replacement walking schema")
        require_equal((payload["protocol"], payload["world_model"], payload["pending_rollout_steps"]), ("common_walking_v1", False, 0), "replacement walking protocol")
        require_equal(payload["config"], source["config"], "replacement training config")
        require_equal(payload["metadata"]["backend_identity"], source["training_backend_identity"], "replacement backend")
        require_equal(payload["metadata"]["comparison_identity_sha256"], source["training_identity_sha256"], "replacement training identity")
        parameters = payload["modules"]["policy"]
        require_equal(source["observation_contract"], {"input_dim": 125, "frame_dim": 25, "history_length": 5, "layout": "frame_major", "cenet_velocity_source": "same_checkpoint"}, "replacement walking observation interface")
        updates = payload["counters"]["completed_updates"]
        sidecar_path = Path(checkpoint["path"]).with_suffix(".sha256.json")
    else:
        if payload["schema"] not in ("UniversityRecoveryCheckpointV1", "UniversityRecoveryCheckpointV2"):
            raise ValueError("Unsupported replacement recovery checkpoint schema")
        require_equal((payload["arm"], payload["identity_sha256"]), (family, source["training_identity_sha256"]), "replacement recovery identity")
        manifest = sealed_json(source, "manifest.json")
        require_equal(manifest["config"], source["config"], "replacement recovery manifest config")
        require_equal(frozen_sources._stable_hash(manifest["identity"]), source["training_identity_sha256"], "replacement recovery manifest identity")
        metadata = sealed_json(source, "service_metadata.json")
        require_equal(metadata["identity_sha256"], source["training_identity_sha256"], "replacement recovery service identity")
        require_equal(metadata["backend"], source["training_backend_identity"], "replacement recovery backend")
        require_equal(metadata["action_contract"], source["action_contract"], "replacement recovery action")
        require_equal((metadata["actor_input_dim"], metadata["frame_dim"], metadata["history_length"], metadata["action_dim"], metadata["train_world_model"]), (110, 22, 5, 6, False), "replacement recovery observation interface")
        require_equal(source["observation_contract"], source["config"]["legacy"]["contract"], "replacement recovery observation contract")
        parameters = payload["runner"]["model_state_dict"]
        updates = payload["runner"]["completed_updates"]
        sidecar_path = Path(checkpoint["path"]).with_suffix(".json")
    if not isinstance(updates, int) or updates <= 0:
        raise ValueError("Replacement must have complete positive update count")
    require_equal(updates, envelope["completed_updates"], "replacement completed updates")
    require_equal(source["config"]["arm"], family, "replacement configured family")
    require_equal(source["config"]["comparison_identity_sha256"] if task == "walking" else source["config"]["identity_sha256"], source["training_identity_sha256"], "replacement configured identity")
    sidecar = read_json(sidecar_path)
    require_equal((sidecar["file"], sidecar["bytes"], sidecar["sha256"]), (Path(checkpoint["path"]).name, checkpoint["bytes"], checkpoint["sha256"]), "replacement checkpoint sidecar")
    sidecar_record = file_record(sidecar_path)
    if sidecar_record not in source["metadata_records"]:
        raise ValueError("Replacement sidecar must be a sealed metadata input")
    if task == "recovery":
        require_equal(sidecar["updates"], updates, "replacement sidecar update count")
        require_equal((sidecar["arm"], sidecar["identity_sha256"]), (family, source["training_identity_sha256"]), "replacement recovery sidecar identity")
    if any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() for tensor in parameters.values()):
        raise ValueError("Replacement checkpoint requires finite float32 parameters")
    policy = frozen_sources._FrozenPolicy(task)
    policy.load_state_dict(parameters, strict=True)
    policy.eval().requires_grad_(False)
    deployment = read_json(source["export"]["deployment"]["path"])
    require_equal(deployment["actor_sha256"], source["export"]["actor"]["sha256"], "replacement original export identity")
    if task == "walking":
        require_equal(deployment["completed_updates"], updates, "replacement walking export updates")
        require_equal(deployment["comparison_identity_sha256"], source["training_identity_sha256"], "replacement walking export identity")
        require_equal(deployment["observation_reference"], source["action_contract"]["observation_reference_rad"], "replacement observation reference")
        require_equal(deployment["action_schema"], source["action_contract"]["action_schema"], "replacement action export")
        require_equal(deployment["validation_input"]["sha256"], source["export"]["history"]["sha256"], "replacement history export")
    else:
        require_equal(deployment["identity_sha256"], source["training_identity_sha256"], "replacement recovery export identity")
        require_equal(deployment["observation_contract"], source["observation_contract"], "replacement recovery export observation")
        require_equal(deployment["action_contract"], source["action_contract"], "replacement recovery export action")
        require_equal(deployment["history_sha256"], source["export"]["history"]["sha256"], "replacement recovery history")
    source["deployment_import"] = {"kind": "compatible_checkpoint", "envelope": file_record(path), "completed_updates": updates}
    return source, policy


def source_for_entry(entry, base):
    family, task = entry["family"], entry["task"]
    if entry["kind"] == "frozen_university_final":
        source = frozen_sources.prepare_source(family, task)
        policy = frozen_sources.load_policy(source)
        require_equal(source["checkpoint"]["sha256"], entry["checkpoint_sha256"], "frozen checkpoint SHA")
        source["deployment_import"] = {"kind": entry["kind"], "completed_updates": 1000}
    elif entry["kind"] == "compatible_checkpoint":
        source_path = Path(entry["source_file"])
        if not source_path.is_absolute():
            source_path = base / source_path
        source, policy = load_compatible_source(source_path)
    else:
        raise ValueError("Unknown model source kind")
    require_equal((source["arm"], source["task"]), (family, task), "requested source role")
    validate_action(source)
    return source, policy


def normalization(task):
    common = {
        "angular_velocity_scale": .25, "angular_velocity_clip": 5.0,
        "projected_gravity_clip": 1.0, "leg_position_scale": 1.0,
        "leg_position_clip": 1.5, "joint_velocity_scale": .05,
        "joint_velocity_clip": 5.0, "previous_action_clipped": False,
        "previous_action_source": "previous_blended_decoded_targets_before_protocol_saturation_and_quantization",
        "history_length": 5, "history_order": "oldest_to_newest_frame_major",
        "initial_history": "repeat_first_valid_frame_five_times_previous_action_zero",
    }
    if task == "walking":
        common.update(schema="RawActionNormalizationV1", frame_dim=25, input_dim=125,
                      command_vx_divisor=1.5, command_yaw_divisor=1.0,
                      command_height_center_m=.20, command_height_divisor_m=.04, command_clip=1.0)
    else:
        common.update(schema="RecoveryContractV2_observation_only", frame_dim=22, input_dim=110)
    return common


def common_control(source):
    action = source["action_contract"]
    backend = source["training_backend_identity"]
    return {
        "family": source["arm"], "action_axis_names": action["axis_names"],
        "observation_axis_names": action["observation_axis_names"],
        "wheel_signs": action["wheel_signs"], "target_types": action["target_types"],
        "leg_action_scale_rad": action["leg_action_scale_rad"],
        "wheel_action_scale_rad_s": action["wheel_action_scale_rad_s"],
        "raw_action_clipped": action["raw_action_clipped"],
        "pace_sha256": source["pace"]["sha256"],
        "pace_schema": backend["pace_contract"]["model_schema"],
        "pace_runtime_contract": backend["pace_contract"]["runtime_contract"],
        "pace_binding": action["pace_binding"],
        "control_dt_s": backend["dt"], "response_dt_s": backend["physics_dt"],
        "geometry_sha256": GEOMETRY_SHA, "geometry_branch": "M+1/N-1",
        "geometry_plane": "common_hip_local_X_Z", "response_implementation_sha256": PACE_RESPONSE_SHA,
        "deployment_path": "virtual_proxy_J_transpose_actual_cap" if source["arm"] == "fudan" else "actual_MIT_position_LK_internal_velocity",
    }


def run_rows(model, history):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(row[None].copy())).numpy() for row in history])


def ulp_distance(actual, expected):
    def ordered(values):
        bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
        return np.where(bits & np.uint32(0x80000000), ~bits, bits | np.uint32(0x80000000)).astype(np.int64)
    return np.abs(ordered(actual) - ordered(expected))


def layer_diagnostics(graph, model, history, options, output):
    diagnostic = deepcopy(model)
    known = {row.name for row in diagnostic.graph.output}
    for node in diagnostic.graph.node:
        if node.op_type == "Constant":
            continue
        for name in node.output:
            if name not in known:
                diagnostic.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
                known.add(name)
    diagnostic_path = output / "diagnostic_intermediates.onnx"
    onnx.save(diagnostic, diagnostic_path)
    session = ort.InferenceSession(str(diagnostic_path), sess_options=options, providers=["CPUExecutionProvider"])
    names = [row.name for row in session.get_outputs()]
    values = {name: [] for name in names}
    layers = {}
    hooks = []
    for name, module in graph.named_modules():
        if isinstance(module, (nn.Linear, nn.ELU)):
            layers[name] = []
            hooks.append(module.register_forward_hook(lambda module, args, result, name=name: layers[name].append(result.detach().numpy().copy())))
    try:
        for row in history:
            with torch.inference_mode():
                graph(torch.from_numpy(row[None].copy()))
            for name, result in zip(names, session.run(None, {"history": row[None].copy()})):
                values[name].append(result)
    finally:
        for hook in hooks:
            hook.remove()
    values = {name: np.concatenate(rows) for name, rows in values.items()}
    values["history"] = history
    layers = {name: np.concatenate(rows) for name, rows in layers.items()}
    weights = {row.name: onnx.numpy_helper.to_array(row) for row in model.graph.initializer}
    u = float(np.finfo(np.float32).eps / 2)
    report = {"schema": "H723FP32LayerDiagnosticsV1", "unit_roundoff": u,
              "dot_product_budget": "gamma_(2*n+2) * (abs(input) @ abs(weight).T + abs(bias)); gamma_k=k*u/(1-k*u)",
              "scope": "Gemm local arithmetic compared on identical ONNX inputs; ELU local error against float64 expm1; propagated Torch/ONNX error reported separately", "layers": []}
    for node in model.graph.node:
        if node.op_type not in ("Gemm", "Elu"):
            continue
        layer_name = node.name.split("/")[-2]
        actual, expected = values[node.output[0]], layers[layer_name]
        difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        entry = {"name": layer_name, "operator": node.op_type, "propagated_max_absolute_error": float(difference.max()),
                 "propagated_max_ulp": int(ulp_distance(actual, expected).max()), "elements": actual.size}
        inputs = values[node.input[0]]
        if node.op_type == "Gemm":
            attributes = {row.name: onnx.helper.get_attribute_value(row) for row in node.attribute}
            require_equal((attributes.get("transA", 0), attributes.get("transB", 0), attributes.get("alpha", 1.), attributes.get("beta", 1.)), (0, 1, 1., 1.), "Gemm diagnostic definition")
            weight, bias = weights[node.input[1]], weights[node.input[2]]
            reference = inputs.astype(np.float64) @ weight.astype(np.float64).T + bias.astype(np.float64)
            local_torch = np.concatenate([torch.nn.functional.linear(torch.from_numpy(row[None].copy()), torch.from_numpy(weight.copy()), torch.from_numpy(bias.copy())).numpy() for row in inputs])
            count = 2 * inputs.shape[1] + 2
            gamma = count * u / (1 - count * u)
            scale = np.abs(inputs.astype(np.float64)) @ np.abs(weight.astype(np.float64)).T + np.abs(bias.astype(np.float64))
            budget = gamma * scale
            for label, candidate in (("onnx", actual), ("torch", local_torch)):
                error = np.abs(candidate.astype(np.float64) - reference)
                entry[label + "_local_max_absolute_error"] = float(error.max())
                entry[label + "_local_max_budget_fraction"] = float(np.max(np.divide(error, budget, out=np.zeros_like(error), where=budget != 0)))
                if np.any(error > budget):
                    raise ValueError("Gemm arithmetic exceeds documented FP32 dot-product budget " + layer_name)
            entry["dot_product_gamma"] = gamma
        else:
            reference = inputs.astype(np.float64).copy()
            negative = reference < 0
            reference[negative] = np.expm1(reference[negative])
            nearest = reference.astype(np.float32)
            local_torch = torch.nn.functional.elu(torch.from_numpy(inputs.copy())).numpy()
            entry.update(onnx_local_max_absolute_error=float(np.max(np.abs(actual.astype(np.float64) - reference))),
                         torch_local_max_absolute_error=float(np.max(np.abs(local_torch.astype(np.float64) - reference))),
                         onnx_local_max_ulp_from_float64_rounded=int(ulp_distance(actual, nearest).max()),
                         torch_local_max_ulp_from_float64_rounded=int(ulp_distance(local_torch, nearest).max()))
        report["layers"].append(entry)
    report["diagnostic_graph"] = file_record(diagnostic_path)
    write_json(output / "numeric_diagnostics.json", report)
    return file_record(output / "numeric_diagnostics.json")


def export_model(source, policy, output):
    task, family = source["task"], source["arm"]
    output.mkdir(parents=True, exist_ok=False)
    history = np.load(source["export"]["history"]["path"], allow_pickle=False)
    input_dim = 125 if task == "walking" else 110
    if history.shape != (64, input_dim) or history.dtype != np.float32 or not np.isfinite(history).all():
        raise ValueError("Expected sealed real float32 history [64,input_dim]")
    graph = InferenceGraph(policy, task).eval().requires_grad_(False)
    expected = run_rows(policy, history)
    pure = run_rows(graph, history)
    require_equal(np.array_equal(expected, pure), True, "pure inference forward parity")
    original = torch.jit.load(source["export"]["actor"]["path"], map_location="cpu").eval()
    original_output = run_rows(original, history)
    original_error = float(np.max(np.abs(expected - original_output)))
    if original_error > ATOL:
        raise ValueError("Original sealed export row inference mismatch " + str(original_error))
    onnx_path = output / "network.onnx"
    torch.onnx.export(graph, torch.from_numpy(history[:1].copy()), str(onnx_path),
                      input_names=["history"], output_names=["action"],
                      opset_version=17, export_params=True, do_constant_folding=True,
                      dynamic_axes=None, dynamo=False)
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model, full_check=True)
    if any("decoder" in tensor.name or "critic" in tensor.name or "log_std" in tensor.name for tensor in model.graph.initializer):
        raise ValueError("Training-only parameters leaked into exported inference graph")
    parameter_count = sum(int(np.prod(tensor.dims)) for tensor in model.graph.initializer)
    require_equal(parameter_count, 79721 if task == "walking" else 69958, "inference parameter count")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    require_equal(session.get_inputs()[0].shape, [1, input_dim], "ONNX fixed input")
    actual = np.concatenate([session.run(["action"], {"history": row[None].copy()})[0] for row in history])
    if actual.shape != expected.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise ValueError("Malformed ONNX outputs")
    difference = np.abs(actual - expected)
    max_error = float(difference.max())
    torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected))
    diagnostics = layer_diagnostics(graph, model, history, options, output)
    np.save(output / "golden_history.npy", history, allow_pickle=False)
    np.save(output / "golden_actions.npy", expected, allow_pickle=False)
    np.save(output / "onnx_actions.npy", actual, allow_pickle=False)
    report = {
        "schema": "H723ModelExportV1", "family": family, "task": task,
        "network_name": family + "_" + task, "dtype": "float32", "batch_size": 1,
        "input_shape": [1, input_dim], "output_shape": [1, 6],
        "source": source, "checkpoint": source["checkpoint"],
        "normalization": normalization(task), "action_contract": source["action_contract"],
        "common_control": common_control(source),
        "action_reference_rad": source["action_reference_rad"],
        "observation_reference_rad": source["action_contract"]["observation_reference_rad"],
        "inference_parameters": parameter_count, "fp32_weight_bytes": parameter_count * 4,
        "operators": sorted(set(node.op_type for node in model.graph.node)),
        "onnx_opset": 17, "pure_graph_max_absolute_error": 0.0,
        "original_export_row_max_absolute_error": original_error,
        "onnx_max_absolute_error": max_error, "onnx_mean_absolute_error": float(difference.mean()),
        "onnx_graph_verified": True, "onnx_verified": True,
        "numeric_acceptance": {"method": "torch.testing.assert_close.float32.default", "torch_version": torch.__version__,
                               "rtol": NETWORK_RTOL, "atol": NETWORK_ATOL,
                               "definition": "abs(actual-reference) <= atol + rtol*abs(reference)",
                               "scope": "network_runtime_only", "pure_wrapper_requires_exact_equality": True},
        "numeric_diagnostics": diagnostics,
        "float32_unit_roundoff": float(np.finfo(np.float32).eps / 2),
        "real_history_rows": 64, "runtime": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
        "export_implementation": file_record(Path(__file__)),
        "files": {name: file_record(output / name) for name in ("network.onnx", "golden_history.npy", "golden_actions.npy", "onnx_actions.npy")},
        "st_verified": False, "hardware_verified": False,
    }
    write_json(output / "export.json", report)
    return report


def export_bundle(sources_path, output, previous=None):
    specification = read_json(sources_path)
    require_equal(specification["schema"], "H723ModelSourcesV1", "model sources schema")
    entries = specification["models"]
    roles = [(entry["family"], entry["task"]) for entry in entries]
    require_equal(sorted(roles), sorted((family, task) for family in FAMILIES for task in TASKS), "four unique model roles")
    require_equal(file_record(GEOMETRY_PATH)["sha256"], GEOMETRY_SHA, "geometry source")
    require_equal(file_record(PACE_RESPONSE_PATH)["sha256"], PACE_RESPONSE_SHA, "response source")
    all_models = {}
    for entry in entries:
        source, policy = source_for_entry(entry, sources_path.parent)
        all_models[(entry["family"], entry["task"])] = (source, policy)
    result = {"schema": "H723ModelBundleExportV1", "sources": file_record(sources_path), "families": {}, "contracts": {}}
    for family in FAMILIES:
        common = common_control(all_models[family, "walking"][0])
        require_equal(common_control(all_models[family, "recovery"][0]), common, "paired bottom-level control")
        reports = {task: export_model(*all_models[family, task], output / family / task) for task in TASKS}
        bundle = {
            "schema": "H723FamilyModelBundleV1", "family": family,
            "firmware_variants": [family + "_auto", family + "_manual"],
            "common_control": common, "geometry": file_record(GEOMETRY_PATH),
            "response_implementation": file_record(PACE_RESPONSE_PATH),
            "model_parameter_bytes": sum(report["fp32_weight_bytes"] for report in reports.values()),
            "models": {task: {"checkpoint": reports[task]["checkpoint"], "export": file_record(output / family / task / "export.json"), "network": reports[task]["files"]["network.onnx"], "network_name": reports[task]["network_name"], "action_reference_rad": reports[task]["action_reference_rad"], "observation_reference_rad": reports[task]["observation_reference_rad"]} for task in TASKS},
            "st_verified": False, "hardware_verified": False,
        }
        bundle["bundle_id"] = stable_hash(bundle)
        write_json(output / family / "bundle.json", bundle)
        result["families"][family] = file_record(output / family / "bundle.json")
        header = ["#ifndef H723_MODEL_CONTRACT_H", "#define H723_MODEL_CONTRACT_H", '#include "h723_observation.h"']
        for task in ("recovery", "walking"):
            report = reports[task]
            references = []
            for key in ("action_reference_rad", "observation_reference_rad"):
                numbers = []
                for value in report[key]:
                    text = format(float(np.float32(value)), ".9g")
                    numbers.append((text if any(character in text for character in ".eE") else text + ".0") + "f")
                references.append("{" + ",".join(numbers) + "}")
            header.append("static const H723TaskSpec H723_" + task.upper() + "_SPEC = {" + ",".join(references) + "};")
            header.append('static const char H723_' + task.upper() + '_SHA[] = "' + report["checkpoint"]["sha256"] + '";')
        header.append('static const char H723_MODEL_BUNDLE_SHA[] = "' + result["families"][family]["sha256"] + '";')
        header.append('static const char H723_CONTROL_SHA[] = "' + stable_hash(common) + '";')
        header.extend(["#endif", ""])
        header_path = output / family / "h723_model_contract.h"
        header_path.write_text("\n".join(header), encoding="utf-8")
        result["contracts"][family] = file_record(header_path)
    if previous is not None:
        old = read_json(previous)
        changes = []
        preserved = []
        for family in FAMILIES:
            old_bundle = read_json(verify_record(old["families"][family])["path"])
            new_bundle = read_json(result["families"][family]["path"])
            require_equal(old_bundle["common_control"], new_bundle["common_control"], "compatible replacement common control")
            for task in TASKS:
                key = "changed" if old_bundle["models"][task]["checkpoint"]["sha256"] != new_bundle["models"][task]["checkpoint"]["sha256"] else "preserved"
                (changes if key == "changed" else preserved).append(family + "/" + task)
        if len(changes) > 1:
            raise ValueError("Single-checkpoint replacement changed more than one model")
        result["replacement"] = {"previous": file_record(previous), "changed_models": changes, "preserved_models": preserved}
    write_json(output / "export_bundle.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Export sealed H723 policy pairs through original PyTorch modules to fixed FP32 ONNX")
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = export_bundle(args.sources.resolve(strict=True), args.output.resolve(), args.previous)
    print(json.dumps({"schema": report["schema"], "families": report["families"]}, indent=2))


if __name__ == "__main__":
    main()
