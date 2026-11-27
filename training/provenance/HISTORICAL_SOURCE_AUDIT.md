# 四份部署检查点的训练来源复核

复核时间：2026-11-27。依据实际部署包 `sim2real_h723/models/export_20261127_d/export_bundle.json`、其四份 `export.json` 内嵌来源、`university_reproduction/evaluation/sources.py`、R盘原运行配置/启动命令/metadata/完成或独立来源记录及检查点 sidecar。本次重新计算文件大小和 SHA256，没有启动训练、物理仿真、硬件或推送。

四份检查点实际存在，大小、SHA256、sidecar、部署引用均一致；四份原配置与部署 `source.config` 完全相同；四份训练 identity JSON 重新计算摘要均与部署记录一致。完整逐字段数据及每个文件的历史/当前摘要在 `PROVENANCE_AUDIT.json`。

## 原训练入口与配置

四组都是 8192 环境、seed 42、从零训练 1000 次 PPO 更新、每 25 次保存、世界模型关闭。实际物理步长 5ms、策略控制周期 20ms，求解迭代 96/4。两份行走运行 24 个控制步后进行一次 PPO 更新；行走包含原 CENet。起身使用旧独立起身任务。

| 模型 | 原实际进程入口 | 原配置（工作区相对路径） | 原求解器/来源版本 |
|---|---|---|---|
| Fudan 行走 | `python -B -m university_reproduction.common.service` 与 `python -B -m university_reproduction.common.learner`，由 `common.run.execute()` 编排 | `university_reproduction/runs/sequence_configs_20261124/walking/fudan/train_config.json` | PGS；`UniversityCommonWalkingConfigV1` |
| SCUT 行走 | 同上，配置 arm=scut | `university_reproduction/runs/sequence_configs_20261124/walking/scut/train_config.json` | PGS；`UniversityCommonWalkingConfigV1` |
| Fudan 起身 | `python -B -m university_reproduction.recovery.worker --headless --mode train`，由当时的 `recovery.run.execute()` 编排 | `university_reproduction/runs/retrain_fudan_recovery_20261125_a/fudan/train_config.json` | PGS；`UniversityRecoveryConfigV1` |
| SCUT 起身 | `python -B -m university_reproduction.recovery.worker --headless --mode train`，带实际 preflight/capacity 两报告 | `university_reproduction/runs/tgs_reset_20261125_a/configs/scut/train_config.json` | TGS；`UniversityRecoveryConfigV2`，闭链超差隔离/单环境重置/无效学习样本处理 |

以上启动命令来自原 `processes.json` 或 `.process.json`；JSON 证据保存完整命令、运行目录和各配置 SHA。行走共用 `policy_switching.training.learner.CommonWalkingLearner`，原队列入口为 `university_reproduction.launch.sequence`。Fudan 起身来源是 20261125 的重新训练，不能用原队列 `03_fudan_recovery` 的早期运行代替。

## 检查点及训练身份

| 模型 | 实际检查点 | 字节 | SHA256 |
|---|---|---:|---|
| Fudan 行走 | `R:/wheel_leg_rl_runs/university_comparison_20261124_4x1000/training/01_fudan_walking/learner/checkpoints/final.pt` | 2,290,759 | `8b54f4e0d0cc7d197ac9b94d2d72d3724b848f02679eab347fcc02c4a2b42687` |
| SCUT 行走 | `R:/wheel_leg_rl_runs/university_comparison_20261124_4x1000/training/02_scut_walking/learner/checkpoints/final.pt` | 2,310,791 | `bd3ebab72e0be737f33b256ecd90ad8f6f649f20aa8402ef484517efc9b209ea` |
| Fudan 起身 | `R:/wheel_leg_rl_runs/university_comparison_20261125_fudan_recovery_retrain_a/training/fudan_recovery/checkpoint_001000.pt` | 10,223,923 | `df574e28a337664070f3799395b4a6ade83c75ce9a57cc01b91369919d68339a` |
| SCUT 起身 | `R:/wheel_leg_rl_runs/university_comparison_20261125_scut_tgs_reset_a/train/checkpoint_001000.pt` | 18,352,627 | `0893242eecd989c5e8d5b44dad1ce58edcc1e37cc2200fdf59cf051f57edbbab` |

原训练 identity SHA256：

- Fudan 行走：`60006bcdb2ca1e1e9a8119ec8e1ea061f91a5fd4a353a83556e6aba49ac4c518`
- SCUT 行走：`e82d7f6c2be7a00dffff5fa5d2132bbd8d8088e72851e4de1b285791e670ff38`
- Fudan 起身：`a99653acd3e62519de377157b61044ec5139421d25b33e500fa0a88045c8a6bd`
- SCUT 起身：`9e27dd78e0d75bed8b9fc1abc491ba39c8e493ff637636fb427c78a5f259ade2`

两份行走和 Fudan 起身都有原完成记录。SCUT 起身的 1000 次更新完成，原导出在跨设备 FP32 差异门槛处终止；原 `train/failure.json` 保留，原 `completion.json` 缺失。正式部署来源使用 `R:/wheel_leg_rl_runs/scut_recovery_final_source_20261126_a/source_evidence.json` 明确记录 `training_updates_complete=true`、`training_completion_present=false`、`original_export_gate_passed=false`、`same_device_export_verified=true`。该独立后处理没有改变检查点权重；不能把它表述为原导出流程全部通过。

## 源码关联与当前文件差异

行走 identity 来自 `university_reproduction/runs/common_launch_20261124/<arm>/comparison_identity.json` 并结合原 `learner_sources.json`；起身 identity 来自各原运行 `manifest.json`。这些记录保存文件 SHA256 和输入配置，能够把检查点关联到当时记录的源码身份。

| 模型 | 记录的源码/文档引用 | 当前仍逐字相同 | 当前不同 | 当前缺失 |
|---|---:|---:|---:|---:|
| Fudan 行走 | 295 | 292 | 3 | 0 |
| SCUT 行走 | 295 | 292 | 3 | 0 |
| Fudan 起身 | 207 | 198 | 9 | 0 |
| SCUT 起身 | 211 | 211 | 0 | 0 |

两份行走当前不同的三个文件：

- `university_reproduction/ARCHITECTURE.md`
- `university_reproduction/INTERFACES.md`
- `university_reproduction/common/backend.py`

Fudan 起身当前不同的九个文件：

- `university_reproduction/common/backend.py`
- `university_reproduction/recovery/ARCHITECTURE.md`
- `university_reproduction/recovery/INTERFACES.md`
- `university_reproduction/recovery/backend.py`
- `university_reproduction/recovery/environment.py`
- `university_reproduction/recovery/prepare.py`
- `university_reproduction/recovery/run.py`
- `university_reproduction/recovery/verification.py`
- `university_reproduction/recovery/worker.py`

当前 `recovery.prepare.SCHEMA` 是 V2，`validate_config()` 明确拒绝 V1。直接发布当前文件不能同时声称 Fudan V1 训练配置仍可由当前入口原样运行。需要发布说明区分历史来源清单与当前可运行版本；如恢复历史实现，应取得与上述历史 SHA 相同的真实文件。只知道 SHA 无法还原旧文件。

本次只在四个具体运行目录中查找封存 Python 源码，均为零份；运行清单包含摘要，没有封存完整源码字节。当前 SCUT V2 的 211 项记录与本机完全相同，这是当前文件可直接提供的最完整来源关联。记录范围包括可能未实际执行的 Python 文件，文件匹配数量不代表每个文件都参与了训练，也不覆盖记录以外的依赖库全部字节。

## Git 提交的证据范围

当前主工作区 HEAD 为 `84dff0d3c72da20ea2cf3ad526ed4a08a6b93ac0`，提交日期是 2026-10-29。执行 `git log --all -- university_reproduction` 没有返回历史提交，当前 `university_reproduction/` 是未跟踪目录。已核对的四份训练配置、identity、运行和完成记录没有提供可证实的相应历史训练提交。

因此，四份检查点的 `training_identity_sha256` 应继续作为训练文件清单身份保存，不能标成 Git commit。发布到新的 `training` 分支所创建的提交只能表示本次发布快照；可以在该快照中保存原训练摘要与当前差异，不能将当前 HEAD 或新提交追认为 11月24～25日的训练提交。

训练时 Fudan 使用串联机构和虚拟腿轴的 PACE 位置/速度响应，`jacobian_transpose_actuation=false`。后续 Fudan 部署的虚拟代理→Jᵀ→实际闭链轴属于明确的部署适配，不能改写为原训练已经使用 Jᵀ。SCUT 训练动作采用真实电机轴、闭链物理，Actor 观测仍为虚拟腿轴。该区别应在训练分支说明中保留。

## 发布应保留的来源文件

建议随训练代码保留四份完整原配置、四份 identity、检查点 sidecar、原实际启动命令、模型来源 SHA、真实资产/PACE/几何的文件记录及本审计的差异清单。四份检查点是否随分支发布由发布清单明确决定；本次验证仅证明其本机存在和摘要匹配。当前原路径包含 E盘/R盘工作区位置，独立路径适配应产生新的运行配置与新身份，原来源证据应原文保留。

验证工具：`audit_training_provenance.py`。真实执行退出码 0，四组 checkpoint/config/identity 检查全部为 true，记录范围内文件缺失数全部为零。
