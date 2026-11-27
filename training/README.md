# 轮腿机器人训练、评估与模型导出

仓库的 `main` 分支保存 STM32H723 固件部署工程；`training` 分支在本目录保存原训练工程的发布副本。所有命令从本目录执行，除非单独注明。从仓库根目录进入：

```powershell
git switch training
cd training
```

## 四组策略与实际训练来源

四个部署模型均为 8192 个环境、seed 42、从零开始的 1000 次 PPO 更新，每 25 次更新保存检查点，世界模型关闭。一次更新采集 24 个并行控制步。行走使用 DreamWaQ CENet 与 Actor；起身使用原独立 PPO 起身任务。Actor 的更新来自真实仿真器数据。

| 策略 | 训练入口 | 机构与施力 | 历史配置 |
|---|---|---|---|
| 复旦行走 | `university_reproduction.common.run`，编排 `common.service` 与 `common.learner` | 7 刚体串联机构，动作轴 `jIO,jOP,jAG,jGH,左轮,右轮`；PGS | `provenance/fudan/walking/` 中的原配置 |
| 华工行走 | 同一行走入口，`arm=scut` | 27 刚体闭链机构，实际施力轴 `jIO,jIJ,jAG,jAB,左轮,右轮`；PGS | `provenance/scut/walking/` 中的原配置 |
| 复旦起身 | 当时的 `university_reproduction.recovery.run` 与 `recovery.worker` | 串联机构；PGS；原配置 V1 | `provenance/fudan/recovery/` 中的原配置 |
| 华工起身 | `university_reproduction.recovery.run` 与 `recovery.worker` | 闭链机构；TGS；V2 闭链异常单环境重置与无效样本处理 | `provenance/scut/recovery/` 中的原配置 |

两组使用本车同一套上层 PPO、奖励、命令和随机化。复旦原训练没有使用 Jᵀ 施力；Jᵀ 位于其完整闭链回放和部署适配中。华工训练直接在实际电机轴施力。两套方式的部署控制不能混用。

物理步长为 5 ms，策略周期为 20 ms。名义腿部／轮部转矩能力为 18／2.42 Nm。腿部响应采用当前 PACE MIT 数据对应的约 19.9023／0.599512 增益；轮部采用当前 PACE 速度响应。原 PACE 文件、质量估计、限位、姿态库和随机化配置均随源码保留。它们的测量与验收边界见原项目文档。

**历史提交缺失：** 四份训练目录没有对应的可验证 Git 训练提交。不能把本次发布提交追认为当时的训练提交。`provenance/deployment_models.json` 将 `historical_git_training_commit` 保留为 `null`，同时保存真实 checkpoint、配置、训练文件清单的 SHA256 及原启动记录。

当前发布的是本机现行源码加路径适配。相对于历史清单，发布前的本机华工起身 211 项全部吻合；两份行走各有 3 项变化，复旦起身有 9 项变化，详见 [历史来源审计](provenance/HISTORICAL_SOURCE_AUDIT.md)。当前起身入口是 V2，能够准备新的复旦／华工起身配置；它拒绝原复旦 V1 配置。原复旦 V1 的精确旧源码没有找到，历史模型的评估和导出通过其独立冻结来源读取。

华工起身完成了 1000 次训练更新，原训练导出在跨设备 FP32 比对处失败。原 `failure` 与独立 `source_evidence` 保留在来源目录；当前部署使用随后核验的导出，没有改动 checkpoint 权重。

## 目录

| 路径 | 内容 |
|---|---|
| `university_reproduction/common/` | 共用行走学习器入口、物理服务、机构、随机化、预检 |
| `university_reproduction/recovery/` | 独立起身 PPO、V2 物理合同、预检与容量检查 |
| `policy_switching/` | 原共用算法、传动映射、状态与切换辅助组件 |
| `wheelleg_dreamwaq/training/` | 原 DreamWaQ/CENet、起身环境、奖励和任务代码 |
| `dreamwaq_supermimic_official/src/`、`vendor/supermimic/src/` | 原算法／网络组件及 PACE 执行器响应 |
| `fudan_closed_chain_replay/` | 复旦策略经本车 Jᵀ 的闭链回放 |
| `mujoco_sim2sim/` | 独立 MuJoCo 配对评估 |
| `checkpoints/frozen_20261127/` | 四个已部署的真实检查点及原 sidecar |
| `provenance/` | 原配置、历史来源、部署摘要、封存导出输入与历史操作工具原文 |
| `tools/` | 部署模型导出及发布内容核验 |

## 环境安装

实际训练使用两个 Python 环境，分别运行 Isaac 物理与行走学习器。恢复 PPO 在 Isaac 环境运行。下面保留原环境位置；也可以通过 `runtime.json` 或 `WHEELLEG_PHYSICS_PYTHON`、`WHEELLEG_LEARNER_PYTHON`、`WHEELLEG_MUJOCO_PYTHON` 指定其他位置。所有环境变量指向解释器文件。

| 用途 | Python | 已安装版本依据 |
|---|---|---|
| Isaac 物理、起身 PPO、Isaac 评估 | 3.11 | Isaac Sim 5.1.0.0、Isaac Lab v2.3.2（distribution 0.54.2／isaaclab-rl 0.4.7）、Torch 2.7.0+cu128、NumPy 1.26.0、rsl-rl-lib 3.1.2 |
| 行走学习器 | 3.13 | Torch 2.14.1+cu130、NumPy 2.5.4、rsl-rl-lib 5.5.2、tensordict 0.15.6 |
| MuJoCo | 3.11 | MuJoCo 3.14.0、Torch 2.7.0+cpu、NumPy 2.4.6 |
| ONNX 导出 | 3.11 | Torch 2.7.0+cpu、ONNX 1.17.0、ONNX Runtime 1.23.2 |

需要 NVIDIA GPU、兼容驱动和 Isaac Sim 系统依赖；首次创建场景还需要 Isaac 自身资源。第三方出处见 [THIRD_PARTY.md](THIRD_PARTY.md)。环境目录与工具安装包没有上传。

安装 `uv` 后，在本目录执行：

```powershell
git clone https://github.com/isaac-sim/IsaacLab.git wheelleg_dreamwaq/dependencies/IsaacLab-v2.3.2
git -C wheelleg_dreamwaq/dependencies/IsaacLab-v2.3.2 checkout 37ddf626871758333d6ed89cf64ad702aef127d0
uv sync --project wheelleg_dreamwaq --python 3.11 --locked
uv pip install --python wheelleg_dreamwaq/.venv/Scripts/python.exe -r requirements-physics-extra.txt

uv venv --python 3.13 dreamwaq_supermimic_official/.venv
uv pip install --python dreamwaq_supermimic_official/.venv/Scripts/python.exe -r requirements-learner.txt

uv venv --python 3.11 wheelleg_dreamwaq/sim2sim/mujoco/.venv
uv pip install --python wheelleg_dreamwaq/sim2sim/mujoco/.venv/Scripts/python.exe -r requirements-mujoco.txt

uv venv --python 3.11 .venv-export
uv pip install --python .venv-export/Scripts/python.exe -r tools/export_requirements.txt
```

Linux 的虚拟环境解释器在 `bin/python`，请相应修改上述解释器位置，并显式设置三个 `WHEELLEG_*_PYTHON`。可将 `runtime.example.json` 复制为本机忽略的 `runtime.json` 后修改解释器位置；环境变量优先。Isaac 的扩展安装按对应系统发行版完成。当前发布仅检查入口与 CPU 导出，没有在新机器上完整重装上述 GPU 环境。

行走入口自行将随仓库提供的 `supermimic` 源码加入导入路径。这里的四组任务不调用上游 mjlab 仿真任务；原 `dreamwaq_supermimic_official/pyproject.toml` 和锁文件作为历史环境记录保留。完整上游 mjlab、两大学原工程与早期独立实验没有全部并入。

## 配置准备与四组训练

输出目录必须尚不存在。配置准备的输出应位于本目录内，例如下面的 `results/configs/`，以满足配置清单使用项目相对路径的约束。准备过程读取源文件、配置、资产和 PACE 摘要，生成新的训练身份。原 `provenance/` 配置只用于历史追溯。源码或输入发生变化后需要重新准备配置，并重新运行相应预检。

```powershell
$physics = 'wheelleg_dreamwaq/.venv/Scripts/python.exe'
$learner = 'dreamwaq_supermimic_official/.venv/Scripts/python.exe'
$env:WHEELLEG_PHYSICS_PYTHON = (Resolve-Path $physics).Path
$env:WHEELLEG_LEARNER_PYTHON = (Resolve-Path $learner).Path

& $learner -m university_reproduction.common.run --prepare --output results/configs/walking --num-envs 8192 --updates 1000 --seed 42 --save-interval 25
& $physics -m university_reproduction.recovery.run --prepare --output results/configs/recovery --num-envs 8192 --updates 1000 --seed 42 --save-interval 25
& $learner tools/inspect_configs.py --walking results/configs/walking --recovery results/configs/recovery
```

两次命令各生成 `fudan/`、`scut/` 配置。下面分别展示四种策略的完整启动顺序；预检会进行真实短仿真和真实更新，正式训练只接受对应预检证据。

复旦行走：

```powershell
& $learner -m university_reproduction.common.run --preflight --config results/configs/walking/fudan/preflight_config.json --output results/preflight/fudan_walking
& $learner -m university_reproduction.common.run --train --config results/configs/walking/fudan/train_config.json --preflight-report results/preflight/fudan_walking/preflight.json --output results/train/fudan_walking
```

华工行走：

```powershell
& $learner -m university_reproduction.common.run --preflight --config results/configs/walking/scut/preflight_config.json --output results/preflight/scut_walking
& $learner -m university_reproduction.common.run --train --config results/configs/walking/scut/train_config.json --preflight-report results/preflight/scut_walking/preflight.json --output results/train/scut_walking
```

复旦起身：

```powershell
& $physics -m university_reproduction.recovery.run --preflight --config results/configs/recovery/fudan/preflight_config.json --output results/preflight/fudan_recovery
& $physics -m university_reproduction.recovery.run --capacity --config results/configs/recovery/fudan/capacity_config.json --output results/capacity/fudan_recovery
& $physics -m university_reproduction.recovery.run --train --config results/configs/recovery/fudan/train_config.json --preflight-report results/preflight/fudan_recovery/preflight.json --capacity-report results/capacity/fudan_recovery/capacity.json --output results/train/fudan_recovery
```

华工起身：

```powershell
& $physics -m university_reproduction.recovery.run --preflight --config results/configs/recovery/scut/preflight_config.json --output results/preflight/scut_recovery
& $physics -m university_reproduction.recovery.run --capacity --config results/configs/recovery/scut/capacity_config.json --output results/capacity/scut_recovery
& $physics -m university_reproduction.recovery.run --train --config results/configs/recovery/scut/train_config.json --preflight-report results/preflight/scut_recovery/preflight.json --capacity-report results/capacity/scut_recovery/capacity.json --output results/train/scut_recovery
```

## 评估与仿真

Isaac 评估默认读取随本分支封存的四份部署模型。一次评估只选择下面表格中的一个 case；各自使用全新输出目录。

| 模型 | `--case` |
|---|---|
| 复旦行走 | `fudan_walking` |
| 华工行走 | `scut_walking_pgs` |
| 复旦起身 | `fudan_recovery` |
| 华工起身 | `scut_recovery_tgs` |
| 复旦起身→行走 | `fudan_switch` |
| 华工起身→行走 | `scut_switch_tgs` |

```powershell
& $physics -m university_reproduction.evaluation.run --case fudan_walking --no-video --output results/eval/fudan_walking
& $physics -m university_reproduction.evaluation.run --case scut_walking_pgs --no-video --output results/eval/scut_walking
& $physics -m university_reproduction.evaluation.run --case fudan_recovery --no-video --output results/eval/fudan_recovery
& $physics -m university_reproduction.evaluation.run --case scut_recovery_tgs --no-video --output results/eval/scut_recovery
```

先加 `--prepare-only` 可读取模型并封存评估计划，避免启动物理仿真。省略 case 时运行整套独立与切换评估。单项／自选数量的报告与原完整交付评估分别记录。评估中的真值统计和诊断切换条件需要与部署的 IMU／编码器切换控制分别理解；这里的评估工具不代表所有切换判断都已具备实机传感器输入。

MuJoCo 配对评估与复旦闭链回放使用 Isaac 评估保存的真实初态、参数、完成摘要和 cooked geometry；本分支包含所需的原配对输入。先准备计划：

```powershell
& $learner -m mujoco_sim2sim.run --prepare-only --output results/plans/mujoco
& $learner -m fudan_closed_chain_replay.run --prepare-only --output results/plans/closed_chain
```

删除 `--prepare-only` 并使用新的输出目录，即可执行对应仿真。通过 `WHEELLEG_MUJOCO_PYTHON` 指定 MuJoCo 解释器；worker 按运行时配置选择物理解释器。MuJoCo 几何转换需要官方 USD Python 库，自动定位不唯一时使用 `WHEELLEG_USD_LIBRARIES` 指向包含 `pxr/Usd` 的官方扩展目录。配对数据的替换、完整与单项评估区别见 [PORTABLE_COMMANDS.md](PORTABLE_COMMANDS.md)。两种引擎的求解器与时间离散仍有区别；配对重放不代表全部物理数值完全相同。

配对入口的 `--prepare-only` 会检查输入摘要；缺少原配对会话时会报出缺失文件。模型、固定源码和 PACE 的 CPU 检查可以通过下列命令单独执行：

```powershell
& $physics -m university_reproduction.evaluation.sources --output results/eval_sources.json
```

## 导出 H723 部署模型

导出当前四份模型：

```powershell
& .venv-export/Scripts/python.exe tools/export_firmware.py --sources provenance/export_inputs/sources.json --path-map provenance/export_inputs/artifact_locations.json --output generated/frozen_export
```

这一步读取真实 checkpoint、原 sidecar 和真实历史输入，生成确定性推理网络、四份 ONNX、数值验证与 `models/export_bundle.json`。行走输入 `[1,125]`，包含 CENet encoder；起身输入 `[1,110]`；输出均为六维动作。Critic、世界模型和优化器不进入部署推理图。

新训练模型使用 `tools/export_firmware.py --request`，明确四个 checkpoint、原运行目录及真实 history/export 目录。完整请求格式与合同检查见 [导出说明](tools/EXPORT_DEPENDENCIES.md)。新 checkpoint 可以替换同合同下的模型；更改观测、动作顺序、机构、PACE 或网络结构需要同步适配部署合同。

ONNX 随后由仓库根目录的 `sim2real_h723/tools/` 工具完成 ST Edge AI 代码生成、数值比较与四个 Keil target 构建。ST 工具与其运行库按原部署工程说明配置。本目录的导出命令不会覆盖 `main` 使用的模型、固件或构建产物。

## 从固件追溯来源

主分支当前部署基线为 `33fd92f2a110fdd210e6a4bc3fdb8e293b41747a`。固件模型身份中的 checkpoint SHA 可以与 `provenance/deployment_models.json` 和下面表格对应，再读取原训练配置、训练 identity、启动记录和差异审计。

| 模型 | checkpoint SHA256 |
|---|---|
| 复旦行走 | `8b54f4e0d0cc7d197ac9b94d2d72d3724b848f02679eab347fcc02c4a2b42687` |
| 复旦起身 | `df574e28a337664070f3799395b4a6ade83c75ce9a57cc01b91369919d68339a` |
| 华工行走 | `bd3ebab72e0be737f33b256ecd90ad8f6f649f20aa8402ef484517efc9b209ea` |
| 华工起身 | `0893242eecd989c5e8d5b44dad1ce58edcc1e37cc2200fdf59cf051f57edbbab` |

本次发布快照的提交通过 `git rev-parse HEAD` 获取；发布文件清单在 `provenance/source_manifest.json`。以后新训练应同时保留训练使用的提交、工作区未提交状态、生成配置、完整源码身份与 checkpoint sidecar。历史来源保留的绝对路径用于记录原位置；运行定位由相对路径／配置及经过 SHA 检查的资源定位表提供。

`provenance/evaluation_inputs/` 保存历史评估实际使用的完成与来源证据；`provenance/export_inputs/` 是由真实最终检查点和真实历史输入重建的严格兼容导出包。后者不声明原训练整套导出流程通过。原记录提及的中途检查点摘要继续保留，中途权重没有全部上传。本目录中日期命名的原设计和检查记录保留其历史工况；当前运行命令以本 README 为准。

四个固定旧路径、日期或 PID 的历史队列／故障审计工具原文保存在 `provenance/historical_tools/`，以 `.py.txt` 标明归档用途。当前训练、评估和导出入口不依赖它们，避免在新机器误启动旧队列。

```powershell
python tools/verify_publication.py
```

本次实际执行的检查及限制记录在 [VALIDATION.md](VALIDATION.md)。未重新运行四组完整训练；未执行硬件采集或烧录。
