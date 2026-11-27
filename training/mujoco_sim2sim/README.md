# MuJoCo sim2sim

本目录独立保存复旦串联、华工球形闭链的四份最终策略评测与两组连续起身行走测试。旧 `policy_switching` 和 `wheelleg_dreamwaq/sim2sim` 脚本保持原内容；仅复用只读公共接口及既有Python依赖。

架构、信号、任务门槛和实施顺序分别见ARCHITECTURE.md、INTERFACES.md、IMPLEMENTATION_PLAN.md。Actor和当前provisional PACE来源保持封存，所有输出保留其真实验证身份。

现有MuJoCo运行环境：

```powershell
& E:/wheel_leg_rl-main/wheelleg_dreamwaq/sim2sim/mujoco/.venv/Scripts/python.exe -B -m mujoco_sim2sim.parallel --output R:/wheel_leg_rl_runs/mujoco_sim2sim_parallel_20261126_b --workers 3
```

默认输出包含plan、六项128试次轨迹与结果、两份八姿态切换录像、录像子集精确重放核验、REPORT和delivery。输出目录禁止覆盖；已完成测试的目录用于只读复核。

每项128试次分为8个16实例进程独立运行，默认最多3个进程并发，完整保存各分区证据后按来源环境编号合并、重新计算全部指标。合并产生的尾部占位有独立mask，不参与物理和能力统计。`run.py`保留单进程入口。

物理为MuJoCo Newton / implicitfast / 1ms，当前PACE每5ms更新，策略每20ms更新。每环境Actor使用固定单行CPU推理，避免128量化与8录像的矩阵批量大小改变浮点计算路径。MuJoCo与PhysX结果分开报告。

`export_geometry.py`只用于从当前Isaac机构保存真实PhysX凸包，必须在唯一Isaac进程中顺序执行并等待进程退出。实际导出已存 `outputs/mujoco_geometry_20261126`，不需要为每个量化任务重新启动Isaac。
