import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from export_bundle import FAMILIES, TASKS, ROOT, file_record, read_json, verify_record, write_json


ABI = {"compiler": "armclang", "cpu": "cortex-m7", "fpu": "fpv5-sp-d16", "float_abi": "hard"}
REFERENCES = {
    "cli": "https://stedgeai-dc.st.com/assets/embedded-docs/command_line_interface.html",
    "stm32": "https://stedgeai-dc.st.com/assets/embedded-docs/stm32_command_line_interface.html",
    "validation_files": "https://stedgeai-dc.st.com/assets/embedded-docs/evaluation_metrics.html#ref_valio_arg",
}


def run_command(command, directory, name):
    started = time.monotonic()
    result = subprocess.run([str(value) for value in command], cwd=directory, capture_output=True, timeout=1800)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    (directory / (name + ".stdout.log")).write_text(stdout, encoding="utf-8")
    (directory / (name + ".stderr.log")).write_text(stderr, encoding="utf-8")
    record = {"command": [str(value) for value in command], "returncode": result.returncode,
              "elapsed_seconds": time.monotonic() - started,
              "stdout": file_record(directory / (name + ".stdout.log")),
              "stderr": file_record(directory / (name + ".stderr.log"))}
    write_json(directory / (name + ".command.json"), record)
    if result.returncode:
        raise RuntimeError("ST command failed: " + name + "; see " + str(directory))
    return record


def relative(path):
    try:
        resolved = Path(path).resolve(strict=True)
        resolved.relative_to(ROOT / "sim2real_h723")
        return resolved.relative_to(ROOT).as_posix()
    except ValueError as error:
        raise ValueError("Keil AI dependencies must be copied inside the project before generating its manifest: " + str(path)) from error


def activation_size(generated, network):
    macro = "AI_" + network.upper() + "_DATA_ACTIVATIONS_SIZE"
    definitions = []
    for path in generated.rglob("*.h"):
        text = path.read_text(encoding="utf-8", errors="strict")
        definitions.extend(re.findall(r"^\s*#\s*define\s+" + re.escape(macro) + r"\s+\(?\s*(\d+)[uUlL]*\s*\)?\s*$", text, re.M))
    values = set(map(int, definitions))
    if len(values) != 1 or next(iter(values)) <= 0:
        raise ValueError("Could not uniquely read actual generated activation size macro " + macro)
    return next(iter(values))


def build_one(cli, export_path, output):
    export = read_json(verify_record(export_path)["path"])
    if not export["onnx_verified"] or export["pure_graph_max_absolute_error"] != 0:
        raise ValueError("ONNX source verification must precede ST generation")
    for row in export["files"].values():
        verify_record(row)
    verify_record(export["numeric_diagnostics"])
    network = export["network_name"]
    output.mkdir(parents=True, exist_ok=False)
    commands = {}
    base = ["-m", export["files"]["network.onnx"]["path"], "--target", "stm32h7", "--name", network,
            "--c-api", "legacy", "--compression", "none"]
    for command in ("analyze", "validate", "generate"):
        command_output = output / ("generated" if command == "generate" else command)
        arguments = [cli, command, *base, "--output", command_output, "--workspace", output / (command + "_workspace")]
        if command == "validate":
            arguments.extend(["--mode", "host", "--valinput", export["files"]["golden_history.npy"]["path"],
                              "--valoutput", export["files"]["golden_actions.npy"]["path"], "--save-csv"])
        commands[command] = run_command(arguments, output, command)
    validation_file = output / "validate" / (network + "_val_io.npz")
    with np.load(validation_file, allow_pickle=False) as arrays:
        actual = np.asarray(arrays["c_outputs_1"])
        actual_inputs = np.asarray(arrays["c_inputs_1"])
    expected = np.load(export["files"]["golden_actions.npy"]["path"], allow_pickle=False)
    history = np.load(export["files"]["golden_history.npy"]["path"], allow_pickle=False)
    if actual.dtype != np.float32 or actual_inputs.dtype != np.float32 or actual.size != expected.size or actual_inputs.size != history.size:
        raise ValueError("ST validation output dtype/shape differs")
    actual, actual_inputs = actual.reshape(expected.shape), actual_inputs.reshape(history.shape)
    if not np.array_equal(actual_inputs, history):
        raise ValueError("ST did not consume the sealed real history exactly")
    torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected))
    generated = output / "generated"
    sources = sorted(generated.rglob(network + "*.c"))
    headers = sorted(generated.rglob(network + "*.h"))
    if len(sources) < 2 or not headers:
        raise ValueError("Missing genuine ST network/data C or header output")
    if not any("ai_" + network + "_run" in path.read_text(encoding="utf-8", errors="replace") for path in headers):
        raise ValueError("Generated header is not the requested legacy ST AI interface")
    report = {"schema": "H723STModelBuildV1", "network_name": network, "export": export_path,
              "commands": commands, "target": "stm32h7", "c_api": "legacy", "dtype": "float32",
              "compression": "none", "activation_bytes": activation_size(generated, network),
              "st_host_numeric_verified": True, "st_host_max_absolute_error": float(np.max(np.abs(actual - expected))),
              "validation_file": file_record(validation_file),
              "sources": [file_record(path) for path in sources], "headers": [file_record(path) for path in headers],
              "keil_link_verified": False, "hardware_verified": False}
    write_json(output / "build.json", report)
    return report


def build(args):
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = read_json(args.bundle)
    if bundle["schema"] != "H723ModelBundleExportV1":
        raise ValueError("Expected verified bundle export")
    tool = args.stedgeai or os.environ.get("STEDGEAI_EXE") or shutil.which("stedgeai")
    if not tool or not Path(tool).is_file():
        raise FileNotFoundError("Official ST Edge AI CLI unavailable; provide --stedgeai after authenticated official installation. No generated model or runtime substitute was created.")
    cli = Path(tool).resolve(strict=True)
    version = run_command([cli, "--version"], args.output, "version")
    if args.runtime_library is None or not args.runtime_include:
        raise ValueError("Provide actual ST CM7/AC6 hard-float runtime library and runtime header directories")
    library = args.runtime_library.resolve(strict=True)
    if library.suffix.lower() != ".lib":
        raise ValueError("Expected the official Keil/Arm runtime .lib; a GCC .a cannot be substituted")
    relative(library)
    runtime_headers = []
    for directory in args.runtime_include:
        relative(directory)
        runtime_headers.extend(directory.rglob("*.h"))
    if not runtime_headers:
        raise ValueError("ST runtime headers unavailable")
    manifest = {"schema": "H723KeilAiManifestV1", "path_base": "workspace", "bundle": file_record(args.bundle),
                "stedgeai": file_record(cli), "tool_version": version,
                "abi_validation": "declared_for_real_AC6_compile_and_link; final_Keil_build_required",
                "families": {}, "official_references": REFERENCES, "hardware_verified": False}
    for family in FAMILIES:
        family_bundle = read_json(verify_record(bundle["families"][family])["path"])
        contract_header = Path(verify_record(bundle["contracts"][family])["path"])
        records = {task: build_one(cli, family_bundle["models"][task]["export"], args.output / family / task) for task in TASKS}
        sources = [Path(row["path"]) for report in records.values() for row in report["sources"]]
        headers = [Path(row["path"]) for report in records.values() for row in report["headers"]]
        headers.append(contract_header)
        files = list(dict.fromkeys(sources + headers + runtime_headers + [library]))
        manifest["families"][family] = {
            "include_dirs": sorted(set(relative(path.parent) for path in headers) | set(relative(path) for path in args.runtime_include)),
            "sources": [relative(path) for path in sources], "libraries": [relative(library)], "abi": ABI,
            "sha256": {relative(path): file_record(path)["sha256"] for path in files},
            "activation_bytes": {task: records[task]["activation_bytes"] for task in TASKS},
            "shared_activation_bytes": max(report["activation_bytes"] for report in records.values()),
            "models": {task: {"network_name": records[task]["network_name"],
                               "checkpoint_sha256": family_bundle["models"][task]["checkpoint"]["sha256"],
                               "build": file_record(args.output / family / task / "build.json")} for task in TASKS},
            "st_host_numeric_verified": True, "keil_link_verified": False,
        }
    write_json(args.output / "ai_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Run genuine ST Edge AI host analysis/validation/code generation; never connects to hardware")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stedgeai", type=Path)
    parser.add_argument("--runtime-library", type=Path)
    parser.add_argument("--runtime-include", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.bundle = args.bundle.resolve(strict=True)
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("Output already exists; choose a new directory to preserve prior evidence")
    try:
        result = build(args)
    except Exception as error:
        if args.output.is_dir():
            write_json(args.output / "failure.json", {"schema": "H723STBuildFailureV1", "error_type": type(error).__name__,
                       "message": str(error), "bundle": file_record(args.bundle), "completed": False,
                       "partial_generated_files": [file_record(path) for path in args.output.rglob("*.c")],
                       "hardware_touched": False, "official_references": REFERENCES})
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 2
    print(json.dumps({"manifest": str(args.output / "ai_manifest.json"), "families": list(result["families"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
