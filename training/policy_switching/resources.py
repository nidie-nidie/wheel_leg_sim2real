import csv
import io
import json
import os
import subprocess

import psutil


def isaac_resources():
    if os.name == "nt":
        memory = json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory | Select-Object CommittedBytes,CommitLimit,AvailableMBytes | ConvertTo-Json"], text=True))
        commit_free = memory["CommitLimit"] - memory["CommittedBytes"]
    else:
        virtual = psutil.virtual_memory()
        swap = psutil.swap_memory()
        memory = {"CommittedBytes": int(virtual.total + swap.total - virtual.available - swap.free),
                  "CommitLimit": int(virtual.total + swap.total),
                  "AvailableMBytes": int(virtual.available / (1024 ** 2))}
        commit_free = int(virtual.available + swap.free)
    gpu_rows = list(csv.reader(io.StringIO(subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True))))
    if commit_free < 16 * 1024 ** 3 or memory["AvailableMBytes"] < 6000:
        raise RuntimeError("Isaac连续验证需要至少16GiB提交内存余量及6GB可用物理内存；当前资源不足")
    if not gpu_rows or float(gpu_rows[0][2]) < 4500:
        raise RuntimeError("Isaac连续验证需要至少4500MiB可用显存")
    return {"memory": memory, "commit_available_bytes": commit_free, "gpu_index_total_free_mib": gpu_rows}
