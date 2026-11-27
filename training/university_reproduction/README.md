# 本车算法的两种机构比较

两组使用本车现有带随机化的 `RealPPO + CENet + Actor/Critic`、相同奖励、命令、终止和训练预算。实验入口为 `common/run.py`，架构见 `ARCHITECTURE.md`，接口见 `INTERFACES.md`。

当前发布安装、四种策略的训练／评估命令及模型导出见 [training/README.md](../README.md)。2026-11-24 的原预检记录见 [TRAINING_READINESS_20261124.md](TRAINING_READINESS_20261124.md)。四份第1000次更新的部署检查点、历史配置和来源摘要已经保存在 `../checkpoints/` 与 `../provenance/`。

当前起身入口为 V2，能够准备新的复旦／华工起身配置。原复旦起身 V1 的精确旧源码没有找到；旧模型通过独立冻结来源读取。历史 Git 训练提交缺失，本次发布提交仅表示当前源码快照。新准备过程重新计算源码和输入身份。

| 实验组 | 机构 | 四腿位置控制轴 | 物理执行 |
| --- | --- | --- | --- |
| fudan | 7刚体串联近似 | jIO,jOP,jAG,jGH | 串联轴直接施力 |
| scut | 27刚体完整机构，4处球闭合 | jIO,jIJ,jAG,jAB | 底盘实际轴施力，物理解算连杆 |

两轮均消费相同PACE轮速响应。腿部使用当前MIT/PACE响应及共同参数先验，能力18/2.42Nm，保留jOP/jGH限位和5度缓冲惩罚。每个实验保存各自动作坐标，网络形状相同也不能跨组加载策略。

随机化使用相同15个源构件质量因子、底盘COM、摩擦、电机能力和参数先验。串联机构按同一源因子重新合并七体质量/COM/惯量。共同高度/速度测点为原base构件随机COM，世界速度只做一次机体坐标转换。

准备配置：

```powershell
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -m university_reproduction.common.run --prepare --output university_reproduction/runs/common_prepared --num-envs 8192 --updates 1000
```

每组独立预检（按顺序执行，保持唯一Isaac进程）：

```powershell
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -m university_reproduction.common.run --preflight --config university_reproduction/runs/common_prepared/fudan/preflight_config.json --output university_reproduction/runs/common_fudan_preflight
& dreamwaq_supermimic_official/.venv/Scripts/python.exe -m university_reproduction.common.run --preflight --config university_reproduction/runs/common_prepared/scut/preflight_config.json --output university_reproduction/runs/common_scut_preflight
```

预检包含512控制步真实物理运行、八个配对初态、真实速度方向、时序边界、22次PPO更新、再启动严格恢复1次更新、参数回读和Actor导出。正式训练使用 `--train --config <本组train_config.json> --preflight-report <本组preflight.json> --output <全新目录>`。启动前核对源码和资产摘要，正式网络从零初始化，不继承预检模型。

本目录的 `fudan/upstream.py`、`fudan/FUDAN_DESIGN.md`、`scut/source_contract.py`、`scut/SCUT_DESIGN.md` 保存大学上游实现的参考说明；本实验学习器由 `common/learner.py` 直接继承本车 `CommonWalkingLearner`。

原USD和原训练代码保持独立。资产清单 `asset_manifest.json` 保存三份副本及质量合并来源。RTX图片在 `runs/previews_20261124_b/`，仅表示同姿态可视化，物理与学习预检结果另有实际报告。

倒地起身复用位于独立的 [recovery](E:/wheel_leg_rl-main/university_reproduction/recovery/README.md) 目录，架构、接口、文档复核、代码复核及预检均单独记录。起身沿用旧110维Actor、34维Critic及普通PPO，关闭世界模型；不使用本页行走的CENet观测或检查点。起身训练资格以该目录实际预检报告为准。
