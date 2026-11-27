# 复旦独立流程

学习源码从工作区复旦开源目录只读导入，全部来源SHA记录在`upstream_sources.json`。`upstream.py`检查命名空间来源，原PPO、encoder和runner文件保持原样；各源码原有BSD-3-Clause声明随原文件保留。

本目录文件分工：

| 文件 | 职责 |
| --- | --- |
| FUDAN_DESIGN.md | 设计、后端差异和验收边界 |
| upstream.py | 原WheelLeggedCfg/原RL导入与身份验证 |
| contract.py | 本车硬件合同、单位、轴序、网络与时序 |
| semantics.py | 原25维观测、141维特权观测、奖励、PD与终止公式 |
| serial_environment.py | 真实七体后端与原VecEnv接口封装 |
| isaac_backend.py | 独立Isaac Lab物理读取、施力和随机化 |
| policy.py | 完整125维encoder与28维输入Actor推理、导出 |
| verify.py | 利用真实封存录制核对原数值函数与策略导出 |
| train.py | 身份门禁及原OnPolicyRunner入口 |

CPU核验命令：`dreamwaq_supermimic_official/.venv/Scripts/python.exe -m university_reproduction.fudan.verify`。该入口读取真实封存轨迹并将数值传入原函数进行比较，不运行Isaac、PPO更新或硬件运动。`verification_cpu/verification.json`明确记录测试范围。

准备状态检查：`dreamwaq_supermimic_official/.venv/Scripts/python.exe -m university_reproduction.fudan.train`。默认不启动Isaac。

正式学习入口仅在给定`--train --iterations N --hardware-contract FILE --physical-preflight FILE`后启动；需要当前独立资产清单、原USD来源身份、硬件合同及真实预检全部匹配。预检JSON包含`physical_preflight_passed=true`、`training_started=false`、`asset_sha256`、`asset_manifest_sha256`、`hardware_contract_sha256`、`upstream_sha256`及`implementation_sha256`。最后一项通过`train.implementation_identity()`生成。原runner保存的优化器状态不包含encoder优化器；本入口仅允许全新输出目录，本轮没有提供恢复训练选项。

硬件合同限位数组中null表示无界方向。只有jOP、jGH具有本车真实机械限位；协议范围、训练力矩配置和实机能力分别记录。仿真坐标预检与硬件标定为两个独立标记。

当前CPU公式检查、完整网络推理及导出回读可验证。独立Isaac物理预检由主任务记录；CPU结果不能据此标记物理或策略已经通过。正式训练尚未启动。
