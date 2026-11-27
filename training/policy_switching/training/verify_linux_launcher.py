import argparse
import os
from pathlib import Path
import subprocess
import sys

import psutil

from policy_switching.contracts import write_json
from .config import runtime_paths
from .train import linux_physics_process


def main():
    parser = argparse.ArgumentParser(description="检查实际Linux虚拟环境和进程清单，不启动Isaac")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("本检查必须运行于实际Linux主机")
    runtimes = runtime_paths()
    for runtime in runtimes.values():
        if runtime != Path(sys.executable).absolute():
            raise ValueError("子进程解释器未保留当前虚拟环境路径")
    actual_prefix = subprocess.check_output([str(runtimes["physics"]), "-c", "import sys; print(sys.prefix)"], text=True).strip()
    if Path(actual_prefix) != Path(sys.prefix):
        raise ValueError("子进程丢失当前虚拟环境")
    ignored = {os.getpid(), *(process.pid for process in psutil.Process().parents())}
    processes = [process.info for process in psutil.process_iter(("pid", "exe", "cmdline"))]
    conflicts = [info for info in processes if linux_physics_process(info, runtimes["physics"], ignored)]
    service_names = {"polkitd", "polkit-agent-helper-1", "rtkit-daemon", "bash", "sh", "dash"}
    service_checks = [{"pid": info["pid"], "executable": info["exe"], "conflict":
                       linux_physics_process(info, runtimes["physics"], ignored)}
                      for info in processes if Path(info.get("exe") or "").name in service_names]
    if any(row["conflict"] for row in service_checks):
        raise ValueError("无关系统服务或shell被识别为Isaac")
    report = {"passed": True, "isaac_started": False, "runtime_paths": {key: str(path) for key, path in runtimes.items()},
              "current_prefix": sys.prefix, "child_prefix": actual_prefix, "ignored_ancestor_pids": sorted(ignored),
              "unrelated_live_services": service_checks, "physics_conflicts": conflicts,
              "launch_permitted": not conflicts}
    write_json(args.output.resolve(), report)
    print({"passed": True, "child_prefix": actual_prefix, "conflicts": len(conflicts),
           "unrelated_live_services": len(service_checks), "launch_permitted": not conflicts}, flush=True)


if __name__ == "__main__":
    main()
