# 依赖与参考来源

本目录包含本车训练源码以及运行时需要的部分第三方源码。各文件已有许可声明继续有效；本次整理没有为其他作者的代码重新授权。

| 项目 | 来源与版本 | 本次提供内容 |
|---|---|---|
| Isaac Lab | https://github.com/isaac-sim/IsaacLab ，v2.3.2，提交 `37ddf626871758333d6ed89cf64ad702aef127d0` | 安装配置；完整源码需要按 README 安装 |
| Isaac Sim | NVIDIA Isaac Sim 5.1.0.0 | Python 安装依赖；运行时及 NVIDIA 资源由其发行渠道提供 |
| SuperMimic | 原工作区 `dreamwaq_supermimic_official/vendor/supermimic`，提交 `abc124c1bd5976341034668af3d12c087f2f1f55` | 原 `src/`、构建元数据、LICENSE；本任务训练使用其中的网络组件 |
| mjlab | 原工作区 `dreamwaq_supermimic_official/vendor/mjlab_research`，提交 `dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd` | 构建元数据与 LICENSE；其完整训练任务未并入这四组本车实验 |
| 复旦机构参考 | https://github.com/yly-true/fudan_rl_wheel_leg | 原参考来源清单保留在 `university_reproduction/fudan/`；本次四组使用本车共用 PPO |
| 华工机构参考 | https://github.com/scutrobotlab/wheeled-legged_RL ，提交 `1a26356d6f591734d4f6f666f5cead1a6925da67` | 原参考来源清单保留在 `university_reproduction/scut/`；本次四组使用本车共用 PPO |

`university_reproduction/fudan/upstream.py`、`scut/source_contract.py` 是早期独立参考源码检查入口；运行它们需要对应完整上游 checkout。四组本车训练使用 `common/run.py` 与 `recovery/run.py`，不通过这些上游算法入口。

`wheelleg_dreamwaq/pyproject.toml`、两份 `uv.lock` 和 vendor 构建文件保留原项目的环境记录。README 中分别说明本次四组实际需要的物理、学习器、评估与导出环境；不能用单个 Python 环境混装所有依赖。

