import argparse
import json
from pathlib import Path
import time

import psutil
import torch

from policy_switching.contracts import digest, write_json


def main():
    parser = argparse.ArgumentParser(description="在本任务已保存检查点后暂停自建训练进程")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--launcher-pid", type=int, required=True)
    parser.add_argument("--checkpoint-update", type=int, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    checkpoint = run / "checkpoints" / f"update_{args.checkpoint_update:06d}.pt"
    sidecar = checkpoint.with_suffix(".sha256.json")
    launcher = psutil.Process(args.launcher_pid)
    root_arguments = launcher.cmdline()
    module_positions = [index for index, value in enumerate(root_arguments) if value == "-m"]
    run_positions = [index for index, value in enumerate(root_arguments) if value == "--run-dir"]
    if (len(module_positions) != 1 or len(run_positions) != 1
            or module_positions[0] + 1 >= len(root_arguments) or run_positions[0] + 1 >= len(root_arguments)
            or root_arguments[module_positions[0] + 1] != "policy_switching.training.train"
            or Path(root_arguments[run_positions[0] + 1]).resolve() != run):
        raise ValueError("指定PID并非本次训练的启动器")
    deadline = time.monotonic() + 1800
    print(f"WAITING_FOR_CHECKPOINT {checkpoint}", flush=True)
    while not sidecar.is_file():
        if not launcher.is_running() or time.monotonic() > deadline:
            raise RuntimeError("训练已退出或等待完整检查点超过期限")
        time.sleep(.2)
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    actual_sha = digest(checkpoint)
    if record != {"file": checkpoint.name, "bytes": checkpoint.stat().st_size, "sha256": actual_sha}:
        raise ValueError("暂停前检查点大小或SHA256不一致")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (payload["pending_rollout_steps"] != 0
            or payload["counters"]["completed_updates"] != args.checkpoint_update
            or payload["world_model"] or payload["replay_saved"]):
        raise ValueError("暂停来源不是指定的完整真实PPO更新边界")
    processes = [launcher, *launcher.children(recursive=True)]
    identities = [{"pid": process.pid, "created": process.create_time(), "command": process.cmdline()}
                  for process in processes]
    suspended, stopped = [], False
    try:
        # 冻结本启动器及其后代，防止读取暂停现场时继续推进采样。
        for process in processes:
            if process.is_running():
                process.suspend()
                suspended.append(process)
        metrics = run / "metrics.jsonl"
        complete_lines = metrics.read_text(encoding="utf-8").split("\n")[:-1]
        last = json.loads(complete_lines[-1])
        note = {"state": "stopping_own_training_tree", "purpose": "record_update_400",
            "resume_checkpoint": str(checkpoint), "checkpoint_sha256": actual_sha,
            "resume_completed_updates": args.checkpoint_update,
            "last_completed_updates_before_stop": last["completed_updates"],
            "discarded_completed_updates": last["completed_updates"] - args.checkpoint_update,
            "resume_semantics": payload["resume_semantics"], "target_total_updates": 1000,
            "processes": identities}
        write_json(run / "recording_pause.json", note)
        for process in reversed(processes):
            if process.is_running():
                process.terminate()
        _, alive = psutil.wait_procs(processes, timeout=10)
        for process in alive:
            process.kill()
        _, alive = psutil.wait_procs(processes, timeout=10)
        if alive:
            raise RuntimeError(f"本次训练后代没有退出：{[process.pid for process in alive]}")
        stopped = True
    finally:
        if not stopped:
            # 暂停流程异常时恢复尚存的本任务进程，不能遗留挂起状态。
            for process in reversed(suspended):
                try:
                    if process.is_running():
                        process.resume()
                except psutil.NoSuchProcess:
                    continue
    if digest(checkpoint) != actual_sha:
        raise ValueError("暂停期间封存检查点发生变化")
    note["state"] = "paused_for_recording"
    note["stopped_processes"] = len(processes)
    write_json(run / "recording_pause.json", note)
    print(json.dumps(note, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
