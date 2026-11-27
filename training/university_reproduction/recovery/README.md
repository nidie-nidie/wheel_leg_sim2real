# 两种机构的旧起身任务复用

保留原八姿态起身任务、110维Actor、34维Critic及RecoveryPPORunner普通PPO；世界模型关闭。仅更换两种独立机构资产和实际执行轴。架构和接口见本目录ARCHITECTURE.md与INTERFACES.md，实施及验收状态见IMPLEMENTATION_PLAN.md。

2026-11-24最终两组预检、8192容量及独立证据审计均通过，正式训练未启动。最终产物、当前身份与有限验证范围见[TRAINING_READINESS_20261124.md](E:/wheel_leg_rl-main/university_reproduction/recovery/TRAINING_READINESS_20261124.md)。

本机5070Ti顺序运行，每次只启动一个Isaac进程。下列是准备和验证入口，不启动正式训练：

```powershell
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -B -m university_reproduction.recovery.run --prepare --output university_reproduction/runs/recovery_prepared --num-envs 8192 --updates 1000
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -B -m university_reproduction.recovery.run --preflight --config university_reproduction/runs/recovery_prepared/fudan/preflight_config.json --output university_reproduction/runs/recovery_fudan_preflight
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -B -m university_reproduction.recovery.run --capacity --config university_reproduction/runs/recovery_prepared/fudan/capacity_config.json --output university_reproduction/runs/recovery_fudan_capacity
```

华工组将路径中的fudan替换为scut。已有输出目录不能覆盖。源码、输入或运行库身份改变后，重新生成配置并保留旧结果。

预检顺序为八初态真实FK、原任务接口核对、512真实零动作控制步及400步失败期限、22次旧PPO更新、新进程恢复1次更新、独立CPU检查网络/优化器/导出。容量验证为8192环境、24控制步及一次PPO更新。它们只验运行链路，不证明已学会起身。

正式训练入口为run.py的--train，必须提供同身份的--preflight-report与--capacity-report。worker自身也执行相同门槛。本轮停在训练前验证，后续获得正式训练指令后再运行。
