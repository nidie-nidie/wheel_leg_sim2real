# 训练副本路径与入口独立审查

2026-11-27。只读比较原工作区与发布副本；没有修改被审查的路径、配置或训练实现，没有启动物理训练。导出工具为本报告作者实现，不在本报告的独立审查范围。

## 检查结果

当前已读范围未发现需要阻止发布的路径迁移错误。Windows/Linux 分支的实际 GPU 环境重装及物理运行未在本次复核执行；Linux 分支仅完成源码检查。原训练身份与新发布训练身份保持区分，旧配置不能直接冒充当前源码的新预检结果。

| 项目 | 代码证据 | 判断与限制 |
| --- | --- | --- |
| 原工作区路径定位 | `training/university_reproduction/paths.py:16` 的 `project_path` | 原 `E:/wheel_leg_rl-main/` 前缀经过大小写无关判断，后缀定位至当前 training 根目录；原 `R:/wheel_leg_rl_runs/` 定位至 `training/archives/wheel_leg_rl_runs/`。处理 JSON 配置时只转换相应路径字符串。数值保持原值 |
| 运行时选择 | `paths.py:47` 的 `runtime_path` | 优先明确环境变量，再读取 runtime.json；Windows 保留三个角色默认位置；Linux 无配置时使用当前解释器，并用 `.absolute()` 保留虚拟环境符号链接身份。配置的解释器不存在时明确失败 |
| README 两平台 | `training/README.md:48` | Windows 安装和启动命令从 training/ 执行；Linux 提示将 Scripts/python.exe 换成 bin/python，并明确设置三个解释器环境变量。未声称新机器环境已经安装验证 |
| 真实环境依赖身份 | `paths.py:67`、`recovery/prepare.py:22` | 通过所选 physics Python 真实查询 distribution 版本，替代固定Windows site-packages目录；查询失败会传播，不补造版本 |
| 新训练配置身份 | `common/prepare.py:59,65,120` | 源文件、paths.py、实际资产、输入文件和学习器来源进入新身份；正式加载仍实际计算 `comparison_identity(config)`，不一致时要求重新准备 |
| 历史配置与运行配置 | `recovery/environment.py:64` | `comparison_config` 保留原配置内容；给环境的独立 deepcopy 才作路径定位。原 TASK_FILES/数值合同参与新身份的逻辑保留 |
| 行走预检 | `common/run.py` 原/新实际 diff | 正式 preflight/report/SHA 检查保持原实现；本轮只增加 `--save-interval` 参数并传至 prepare，默认25 |
| 起身预检与容量 | `recovery/run.py:103,143,158,223` | preflight 与8192环境capacity门、报告SHA/identity及真实产物检查保留；正式训练仍同时要求两份报告。实际 diff 仅改变解释器选择 |
| 控制数学 | `common/backend.py`、`recovery/environment.py` 原/新实际 diff | 变化为资产路径和配置读入定位；控制计算未变。`common/physics_contract.py`、`policy_switching/training/mapped_control.py` 原/新实际 diff 无差异 |
| PACE/PD | 原/新 `mit_velocity_response.py` | 实际SHA均为 `9319282a06f000f0634c483f81642f2c7700fed110a2697c63083d0c6553bb25`，响应数学/参数读取不变；没有采用旧120/4合同 |

已实际读取发布的 `runtime.example.json`，其中列出 physics、learner、mujoco 三个解释器位置；README:77 说明复制为本机忽略的 `runtime.json` 后修改路径，并明确环境变量优先。`runtime.json` 是可选用户配置；没有配置文件时仍按代码规定选择解释器，缺失解释器会明确失败。

## 原门槛保持的实际比较

实际执行 `git diff --no-index` 对照以下原/新文件：`policy_switching/training/config.py`、`university_reproduction/common/{run,backend,physics_contract}.py`、`university_reproduction/recovery/{prepare,run,environment}.py`、`policy_switching/training/{sources,mapped_control}.py`。

行走通用 `load_config` 的PPO/时序/环境数/源码身份检查没有改动；两组比较训练的 `common/prepare.validate_config` 仍核对原接受配置和源码/物理身份。起身 `prepare.identity` 仍核对源USD层、资产清单、实际组别资产、任务合同与版本。

README 中四条训练命令分别指向相应组的 train_config 和 preflight；起身另提供capacity。评测命令使用原四最终checkpoint和历史来源包；新训练产物的导出明确走 `--request`，没有把当前冻结final评测命令描述为任意新运行检查点的评测。

本报告没有重新运行完整 GPU 预检或训练，也没有以 CLI帮助通过推断训练会收敛。根代理将执行最终入口和配置准备检查；其结果应独立记录。

## 最终补充复核

实际比较了 `evaluation/{sources,run,report}.py`、`mujoco_sim2sim/{run,parallel,model}.py`、`fudan_closed_chain_replay/{run,geometry}.py` 与原工作区实现。

- `evaluation/sources.py:313` 的封存来源分支实际核对四份最终 checkpoint SHA、原训练身份、原完成计数、配置、后端、动作合同、原真实 history/Actor 摘要。SCUT 原导出失败与缺 completion 的事实继续核对；只对明确登记的历史中途权重保留摘要、不读取未发布的权重。它与重建导出用的 `export_inputs` 分开，未把兼容导出包冒充原训练完成证据。
- `evaluation/report.py:70` 将自选项目或自选样本写为 `SelectedPolicyEvaluationReportV1`，并明确 `full_delivery_acceptance_eligible=false`。原完整报告仍要求全部项目、六份录像及每项128试次，未把单项命令升级为原完整交付验收。
- `mujoco_sim2sim/run.py:53` 实际核对配对初态、物理参数 readback、原摘要与 cooked geometry 的 SHA。比较来源合同时只去掉定位与当前运行验证报告字段；原配置、模型/动作数值与身份保留比较。新定位表和原 SHA 检查同时存在。
- 已读 `scut_recovery_tgs/initial.json` 的原 readback 路径为 `R:/wheel_leg_rl_runs/four_policy_evaluation_20261126_b/scut_recovery_tgs/physics/physical_readback_00000000.json`；当前封存目录下对应文件实际存在。`paths.py:13,23` 的 R 盘前缀迁移会定位该封存副本，不要求接收者具有原 R 盘。
- 复旦闭链回放、MuJoCo 分片和模型构建的差异为解释器或资源路径定位；本轮实际 diff 未发现改变映射、PD 响应、初态算法或分片合并数学。README 清楚区分真实 GPU 预检与 CPU/入口检查，也未将新电脑重装或 Linux 运行描述为已经验证。

以上判断仅覆盖已读代码和已存在的封存文件；不替代新机器实际安装、物理预检或完整训练。
