import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import psutil

from policy_switching.contracts import ROOT, digest, write_json
from policy_switching.resources import isaac_resources
from policy_switching.training.config import load_config, runtime_paths


def linux_physics_process(info, physics_python, ignored_pids):
    if info["pid"] in ignored_pids:
        return False
    executable = info.get("exe") or ""
    name = Path(executable).name.lower()
    command = info.get("cmdline") or []
    if name in ("kit", "isaac-sim", "isaacsim"):
        return True
    if not (name == "python" or name.startswith("python3") or name.startswith("python2")):
        return False
    modules = [command[index + 1] for index, value in enumerate(command[:-1]) if value == "-m"]
    script_names = {Path(value).name.lower() for value in command[1:] if not value.startswith("-")}
    if "tensorboard" in modules or "tensorboard" in script_names:
        return False
    same_runtime = bool(executable) and Path(executable).resolve() == physics_python.resolve()
    isaac_module = any(value in ("isaaclab", "isaacsim", "policy_switching.training.service")
                       or value.startswith(("isaaclab.", "isaacsim.", "omni.kit.")) for value in modules)
    isaac_script = any(Path(value).suffix == ".py"
                       and {part.lower() for part in Path(value).parts} & {"isaaclab", "isaac-sim", "isaacsim"}
                       for value in command[1:])
    return bool(same_runtime or isaac_module or isaac_script)


def check_physics_processes(physics_python):
    if os.name != "nt":
        conflicts = []
        ignored_pids = {os.getpid(), *(process.pid for process in psutil.Process().parents())}
        for process in psutil.process_iter(("pid", "exe", "cmdline")):
            if linux_physics_process(process.info, physics_python, ignored_pids):
                conflicts.append(process.info)
        if conflicts:
            raise RuntimeError(f"已有Isaac应用或物理Python进程，禁止并发启动：{conflicts}")
        return
    rows = json.loads(subprocess.check_output([
        "powershell", "-NoProfile", "-Command",
        "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|kit|isaac' } | "
        "Select-Object ProcessId,ExecutablePath,CommandLine) | ConvertTo-Json -Depth 3 -Compress",
    ], text=True, encoding="utf-8"))
    if isinstance(rows, dict):
        rows = [rows]
    conflicts = []
    for row in rows or []:
        if row["ProcessId"] == os.getpid():
            continue
        command = (row["CommandLine"] or "").lower()
        if "policy_switching.training.train" in command:
            continue
        executable = row["ExecutablePath"]
        same_runtime = executable and Path(executable).resolve() == physics_python.resolve()
        app = executable and Path(executable).name.lower() in ("kit.exe", "isaac-sim.exe", "isaacsim.exe")
        if app or (same_runtime and "tensorboard" not in command):
            conflicts.append(row)
    if conflicts:
        raise RuntimeError(f"已有Isaac应用或物理Python进程，禁止并发启动：{conflicts}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    resources = isaac_resources()
    runtimes = runtime_paths()
    for python in runtimes.values():
        if not python.is_file():
            raise FileNotFoundError(python)
    check_physics_processes(runtimes["physics"])
    resolved_path = run_dir / "config.json"
    write_json(resolved_path, config)
    environment = os.environ.copy()
    environment.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    startup = None
    creationflags = 0
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        creationflags = subprocess.CREATE_NO_WINDOW
    popen_options = {"cwd": ROOT, "env": environment, "startupinfo": startup,
                     "creationflags": creationflags}
    logs = {name: (run_dir / f"{name}.log").open("wb") for name in runtimes}
    base = ["--config", str(resolved_path), "--run-dir", str(run_dir)]
    service = None
    learner = None
    try:
        service = subprocess.Popen([str(runtimes["physics"]), "-m", "policy_switching.training.service",
                                    *base, "--headless"], stdout=logs["physics"],
                                   stderr=subprocess.STDOUT, **popen_options)
        write_json(run_dir / "launch.json", {
            "config_source": str(config_path), "config_sha256": digest(config_path),
            "physics_pid": service.pid, "resources": resources,
            "runtime": {key: str(value) for key, value in runtimes.items()},
            "state": "initializing_physics",
        })
        deadline = time.monotonic() + 600
        while not (run_dir / "ready.json").is_file():
            if service.poll() is not None:
                raise RuntimeError(f"物理服务初始化退出，代码{service.returncode}，见physics.log")
            if (run_dir / "service_failure.json").is_file():
                raise RuntimeError("物理服务初始化异常已保存，见service_failure.json")
            if time.monotonic() > deadline:
                raise TimeoutError("物理服务初始化超过600秒")
            time.sleep(1)
        command = [str(runtimes["learner"]), "-m", "policy_switching.training.learner", *base]
        if args.resume:
            command += ["--resume", str(Path(args.resume).resolve())]
        learner = subprocess.Popen(command, stdout=logs["learner"], stderr=subprocess.STDOUT,
                                   **popen_options)
        launch = json.loads((run_dir / "launch.json").read_text(encoding="utf-8"))
        launch.update(learner_pid=learner.pid, state="training")
        write_json(run_dir / "launch.json", launch)
        print(json.dumps(launch, ensure_ascii=False), flush=True)
        while learner.poll() is None:
            if (run_dir / "service_failure.json").is_file() or (run_dir / "learner_failure.json").is_file():
                raise RuntimeError("本次训练出现已保存的执行异常")
            if service.poll() is not None:
                if service.returncode:
                    raise RuntimeError(f"训练期间物理服务退出{service.returncode}")
                # 正常close回复后，学习器仍需完成本地汇总文件。
                learner.wait(timeout=30)
                break
            time.sleep(2)
        if learner.returncode:
            raise RuntimeError(f"学习器退出{learner.returncode}，见learner.log")
        deadline = time.monotonic() + 60
        while service.poll() is None and time.monotonic() < deadline:
            time.sleep(1)
        if service.poll() is None or service.returncode:
            raise RuntimeError(f"物理服务没有正常结束，代码{service.poll()}")
        launch.update(state="complete", physics_exit_code=service.returncode, learner_exit_code=learner.returncode)
        write_json(run_dir / "launch.json", launch)
    except BaseException as error:
        failure = {
            "type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "physics_exit_code": service.poll() if service else None,
            "learner_exit_code": learner.poll() if learner else None,
        }
        write_json(run_dir / "launcher_failure.json", failure)
        if (run_dir / "launch.json").is_file():
            failed_launch = json.loads((run_dir / "launch.json").read_text(encoding="utf-8"))
            failed_launch.update(state="failed", failure=failure)
            write_json(run_dir / "launch.json", failed_launch)
        raise
    finally:
        # 仅清理本次创建的子进程。
        cleanup_errors = []
        for process in (learner, service):
            if process is not None and process.poll() is None:
                try:
                    # uv环境的Windows启动器另建Python子进程，只处理本次PID的后代。
                    descendants = psutil.Process(process.pid).children(recursive=True)
                    for child in reversed(descendants):
                        if child.is_running():
                            child.terminate()
                    _, alive = psutil.wait_procs(descendants, timeout=10)
                    for child in alive:
                        child.kill()
                    if process.poll() is None:
                        process.terminate()
                    process.wait(timeout=30)
                except BaseException as error:
                    cleanup_errors.append(error)
        for stream in logs.values():
            stream.close()
        if cleanup_errors:
            raise RuntimeError(f"本次子进程清理失败：{[repr(error) for error in cleanup_errors]}") from cleanup_errors[0]


if __name__ == "__main__":
    main()
