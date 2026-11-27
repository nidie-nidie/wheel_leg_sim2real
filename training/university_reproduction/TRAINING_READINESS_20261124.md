# 两组机构对比的训练前验收

2026-11-24，5070 Ti。两组的训练前流程与8192环境容量检查均通过。正式训练尚未启动，启动命令保留至双方确认后执行。

## 固定的比较条件

两组直接复用本车 `CommonWalkingLearner` 的 RealPPO、CENet、Actor/Critic、奖励、命令和随机化。世界模型关闭。正式配置各8192环境、1000次PPO更新、seed42；每次更新采集24个20ms控制步，再执行5个epoch、8个mini-batch，共40次优化。正式训练从零初始化，不加载预检权重。

| 项目 | 复旦机构组 | 华工机构组 |
| --- | --- | --- |
| 训练机构 | 7刚体、6自由度串联近似 | 27刚体、26树自由度、4处球关节闭合 |
| 四腿动作与施力轴 | jIO、jOP、jAG、jGH | jIO、jIJ、jAG、jAB |
| 连杆响应 | 串联关节直接施力 | 底盘实际轴施力，连杆由物理解算 |
| 上层学习、奖励与观测 | 本车共用实现 | 本车共用实现 |

两组使用当前provisional MIT/轮速PACE响应、18/2.42Nm标称能力及95%～100%能力随机化。质量/惯量80%～120%、原底盘构件COM几何半尺寸±20%、摩擦0.6～1.4和现有电机参数先验保持共同来源。两组8192环境的共同随机化摘要均为 `3eb84a4776c50532bb4e3bf37f3e7d71133cbd11bdbca3094b55aebc7ab10898`。

仅保留jOP的[-92.5°,3°]、jGH的[-3°,92.5°]机械限位及5°缓冲惩罚。原训练源码与原USD保持原文件摘要；大学上游学习算法不参与这两组优化。

## 实际运行结果

| 检查 | 复旦机构组 | 华工机构组 |
| --- | --- | --- |
| 安全动作真实物理运行 | 513控制步、32环境，通过 | 513控制步、32环境，通过 |
| 安全动作保护终止 | 0 | 0 |
| 安全动作最大闭合误差 | 无闭链约束 | 1.447351mm，低于5mm门槛 |
| 八个配对初态、真实速度方向、500步超时边界 | 通过 | 通过 |
| 真实PPO与严格恢复 | 22次更新，再恢复1次 | 22次更新，再恢复1次 |
| 预检中的保护终止／成功重置 | 26／26 | 16／16 |
| 独立容量运行 | 8192环境×24步＝196608真实转移 | 8192环境×24步＝196608真实转移 |
| 容量运行优化次数 | 40 | 40 |
| 容量中的保护终止／成功重置 | 460／460 | 317／317 |
| 全部运行的闭链／异常速度失效 | 0／0 | 0／0 |
| 实际物理参数运行前后回读 | 一致 | 一致 |
| 检查点严格加载、模型与Adam有限 | 通过 | 通过 |
| Actor在真实五帧历史上的导出回读误差 | 0 | 0 |

保护终止分别记录关节越界和接地穿透，并按原阈值终止回合、施加原终止奖励、执行严格FK重置。逐环境ID、控制步、重置代次、实际现场PT摘要与成功重置日志已经配对核验；分类重叠按环境并集计数。闭链超差和异常速度会保存现场并立即停止。

惯量回读使用完整link坐标COM惯量的矩阵∞范数、相对精度1e-5。8192环境实际最大相对误差分别为6.03881e-7和1.18428e-6，反对称、正定、三角不等式及实际主轴检查均通过。原始PhysX回读保留；数值核验没有修改物理安装参数。

独立agent重新核对四份报告的383个封存文件大小/SHA、六份检查点及六份Actor导出，全部通过。训练前验收覆盖工程运行和容量；行走策略效果需要正式训练后独立评估。复旦串联策略后续向完整闭链机构的迁移回放、硬件PACE正式辨识和实机部署另有验收范围。

## 对应文件

| 产物 | 复旦机构组 | 华工机构组 |
| --- | --- | --- |
| 正式配置 | [train_config.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_launch_20261124/fudan/train_config.json) | [train_config.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_launch_20261124/scut/train_config.json) |
| 完整预检 | [preflight.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_preflight_fudan_20261124_launch/preflight.json) | [preflight.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_preflight_scut_20261124_launch/preflight.json) |
| 8192容量 | [capacity_report.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_capacity_fudan_20261124_launch/capacity_report.json) | [capacity_report.json](E:/wheel_leg_rl-main/university_reproduction/runs/common_capacity_scut_20261124_launch/capacity_report.json) |
| 实现身份 | `60006bcdb2ca1e1e9a8119ec8e1ea061f91a5fd4a353a83556e6aba49ac4c518` | `e82d7f6c2be7a00dffff5fa5d2132bbd8d8088e72851e4de1b285791e670ff38` |

架构与控制边界见 [ARCHITECTURE.md](E:/wheel_leg_rl-main/university_reproduction/ARCHITECTURE.md)，数据、时序、随机化和验收接口见 [INTERFACES.md](E:/wheel_leg_rl-main/university_reproduction/INTERFACES.md)。修改共同实现或资产后，正式启动会拒绝旧身份的预检报告。

## 确认后的正式启动命令

每次保持唯一Isaac进程，两组顺序运行。以下命令本轮未执行；输出目录必须全新。

复旦机构组：

```powershell
Set-Location E:/wheel_leg_rl-main
& E:/wheel_leg_rl-main/dreamwaq_supermimic_official/.venv/Scripts/python.exe -B -m university_reproduction.common.run --train `
  --config E:/wheel_leg_rl-main/university_reproduction/runs/common_launch_20261124/fudan/train_config.json `
  --preflight-report E:/wheel_leg_rl-main/university_reproduction/runs/common_preflight_fudan_20261124_launch/preflight.json `
  --output E:/wheel_leg_rl-main/university_reproduction/runs/fudan_common_train_20261124
```

华工机构组：

```powershell
Set-Location E:/wheel_leg_rl-main
& E:/wheel_leg_rl-main/dreamwaq_supermimic_official/.venv/Scripts/python.exe -B -m university_reproduction.common.run --train `
  --config E:/wheel_leg_rl-main/university_reproduction/runs/common_launch_20261124/scut/train_config.json `
  --preflight-report E:/wheel_leg_rl-main/university_reproduction/runs/common_preflight_scut_20261124_launch/preflight.json `
  --output E:/wheel_leg_rl-main/university_reproduction/runs/scut_common_train_20261124
```
