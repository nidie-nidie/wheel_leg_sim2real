# 本次发布的实际验证

日期：2026-11-27。验证对象为本次 `training/` 发布副本，使用本机已有的真实 Python 环境、原检查点与原评估输入。没有重新训练、启动 Isaac/MuJoCo 物理步、操作电机或烧录固件。

## 命令入口与配置

以下 17 项子进程均实际退出 0，命令及解释器完整记录在 [entrypoints.json](provenance/publication_checks/entrypoints.json)：

| 检查 | 实际结果 |
|---|---|
| 行走、起身、Isaac 评估、来源检查、MuJoCo、闭链回放、模型导出 `--help` | 7 项通过 |
| 行走 `common.run --prepare` | 两组新配置；8192 环境、1000 次更新、seed 42、间隔 25 |
| 起身 `recovery.run --prepare` | 两组 V2 新配置及各自预检／容量配置，同一预算 |
| `tools/inspect_configs.py` | 四种正式配置通过实际严格加载，源码／输入身份重算 |
| `evaluation.sources` | 四个真实最终 checkpoint 严格 CPU 加载通过，无待验证项 |
| `evaluation.run --prepare-only --case ... --num-envs 8 --no-video` | 四种独立策略各通过一次计划准备 |
| `mujoco_sim2sim.run --prepare-only` | 8 项计划及来源读取通过 |
| `fudan_closed_chain_replay.run --prepare-only` | 16 项计划及来源读取通过 |

另用 Python 3.13 对 426 个 Python 文件完成 AST 语法解析；原 SuperMimic 包含 Python 3.12 以后的类型参数语法，因此不能统一交给物理环境的 Python 3.11 解析。上表各命令仍分别使用其实际运行角色对应的解释器。

暂存复核还发现并重新生成了早期身份已过期的 `configs/published_walking`／`configs/published_recovery` 示例；最终四份示例由当前源码准备，随后再次通过 `tools/inspect_configs.py` 严格加载。README 仍要求新运行重新准备配置和物理预检。

另外实际读取六项 MuJoCo 量化 case 的配对输入，每项 128 条原初态／物理参数／姿态数据；未推进物理步。见 [portable_dependencies.json](provenance/publication_checks/portable_dependencies.json)。新配置准备必须输出到 `training/` 内，以满足项目相对路径清单要求。

## 模型导出与独立复核

实际执行 `tools/export_firmware.py --sources ... --path-map ... --output ...`，以及包含四角色的 `--request` 入口。四个真实 checkpoint 与 sidecar、来源配置、机构资产、动作与观测身份均通过检查。最新严格导出记录见 [export_final.json](provenance/publication_checks/export_final.json)。

在原真实 history 输入上，checkpoint 输出与原部署 golden 动作逐项相同，纯推理包装输出与 checkpoint 输出逐项相同。ONNX Runtime 最大绝对误差：

| 模型 | 最大绝对误差 |
|---|---:|
| 复旦行走 | 7.152557373046875e-7 |
| 复旦起身 | 7.152557373046875e-7 |
| 华工行走 | 1.6689300537109375e-6 |
| 华工起身 | 9.5367431640625e-7 |

四份故意改错观测轴的输入全部被拒绝。另把导出代码、来源包和真实 checkpoint 复制到不同目录，实际重新导出成功，未读取外部原检查点。数值与重定位记录见 [export_numeric_and_relocation.json](provenance/publication_checks/export_numeric_and_relocation.json)。

随后由另一个 agent 独立严格加载四个 checkpoint，复核 40 项资源映射、原 history、golden 动作及错误轴拒绝；最终实现摘要见 [independent_export.json](provenance/publication_checks/independent_export.json)。真实 history 是否能证明来自同一个 checkpoint，单独按原 SHA 证据标记；缺少该证据的三组没有推定为同源。

复核说明：

- [来源与路径适配复核](provenance/publication_checks/PORTABILITY_REVIEW.md)
- [模型导出独立复核](provenance/publication_checks/EXPORT_INDEPENDENT_REVIEW.md)
- [发布范围复核](provenance/publication_checks/SCOPE_REVIEW.md)

这些 JSON 中的绝对路径记录实际检查时的文件位置，属于只读运行证据；运行入口使用 README 里的相对路径与配置。

## 暂存与封存

发布前核对 Git 文件范围仅新增 `training/`，固件目录相对 `origin/main` 没有变化。检查凭据／私钥模式、意外环境文件、日志与大文件；未发现凭据命中或超过 100 MiB 的文件。实际磁盘生成的 Python 缓存与 `results/` 被 Git 忽略。

`tools/snapshot_manifest.py --write` 生成最终文件大小／SHA256 清单，`tools/verify_publication.py` 复核清单与四个部署 checkpoint。清单不包含它自身；提交号由 Git 解析，避免把待创建的发布提交伪装成历史训练提交。`training/.gitattributes` 保持文件字节，避免 Git 换行转换破坏原 SHA。

实际运行 `git diff --cached --check` 时，原 CRLF 文件会产生行尾告警；启用 `core.whitespace=cr-at-eol` 后剩余 17 项文件末尾空行提示。未为消除格式提示改写历史源码／证据字节；该格式检查没有判为通过。配置、导出、SHA 与暂存范围检查独立通过。

## 仍需的依赖与证据

- 新机器需自行安装 README 指定的 Python、Torch、NVIDIA 驱动、Isaac Sim 与固定版本 Isaac Lab；未执行新机器 GPU 环境重装或完整训练。
- MuJoCo 与官方 USD Python 扩展需另行安装；Linux 只有源码路径分支复核，没有本次 Linux 实际运行证据。
- ST Edge AI、授权运行库与 Keil 工具链由部署工程配置，本次没有重新生成 ST 网络代码或构建固件。
- 四份历史训练的 Git commit 未记录；复旦 V1 起身的精确旧源码缺失；39 份历史中途权重未随分支上传。原配置、摘要、差异和最终权重已保留，不能用新发布提交补造这些记录。
- 当前冻结评估入口专门核验这四份历史模型。新训练模型按导出请求格式读取；更改网络、观测归一化、动作轴或机构后，需要重新完成相应语义验证，现有四模型数值通过不覆盖任意新合同。
- 本次检查证明发布入口、输入读取与既有模型导出可用，没有重新验证 GPU 物理响应、训练收敛、整车切换或实机效果。
