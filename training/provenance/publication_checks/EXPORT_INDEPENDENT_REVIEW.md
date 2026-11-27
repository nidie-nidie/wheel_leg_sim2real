# 训练发布模型导出独立复核

2026-11-27。审查对象为 `outputs/sim2real_github_publish_20261127/wheel_leg_sim2real/training/` 发布副本。本报告作者未修改被审查的导出源码，没有启动物理仿真、训练、ST 生成、Keil 构建或硬件。

结论：当前四份冻结第1000次检查点及其导出输入未发现剩余阻塞。严格导出器相对原 `sim2real_h723/tools/export_bundle.py` 的实际差异只有 `ROOT` 从 `parents[2]` 调整为 `parents[1]`。本结论不表示任意自定义观测、机构或训练源码的新模型已具备部署兼容性。

## 实际独立 CPU 核验

实际执行：

```powershell
& E:/wheel_leg_rl-main/sim2real_h723/.venv/Scripts/python.exe E:/wheel_leg_rl-main/outputs/training_publication_20261127/review_export_tools.py
```

退出码0。证据在 `independent_export_review_a/review.json`，包含本次工具与输入的 SHA256。

| 核验项 | 实际结果 |
|---|---|
| 位置表全部40项 | 实际读取并核验 bytes/SHA256 |
| 四份最终权重 | 与已核实四个原始 checkpoint SHA256 一致，更新数均为1000 |
| 原 basename sidecar | 严格加载器核对文件名、大小、SHA；起身另核对组别、identity和更新数 |
| 四份真实 history | 与原固件封存的 `golden_history.npy` 逐元素相等 |
| 当前 checkpoint 推理 | 与原固件封存的 `golden_actions.npy` 逐元素相等 |
| 推理图包装 | 每个模型64条输入逐行执行，与同一 checkpoint 的原网络输出完全相等 |
| 错误观测轴负例 | 四个模型全部被真实合同检查拒绝 |
| 资产与清单 | wrapper显式读取资产，校验配置引用、manifest及对应variant SHA |

作者另提供的真实ONNX及迁移目录导出证据已只读核对：`export_verification_final_a/verification.json` 包含两入口四模型、错误观测轴拒绝和完整迁移目录导出退出0。本独立 CPU 检查没有把作者结果冒称为本作者重新执行全部ONNX导出。

## 发现与修复回查

1. 原 `history_same_checkpoint_confirmed` 仅比较更新次数，不能识别同一配置下的不同训练分叉。作者已改成只接受原deployment明确的checkpoint SHA与所选权重一致；缺少该证据保持false。当前独立复算四个输入均false，真实history仍可以作为推理测试集，报告保留实际来源。
2. 原资产核验依赖可删减的metadata列表。作者已补 `verify_source_assets()`，显式验证实际asset、配置asset_manifest及其对应variant摘要；四个真实来源经过该入口通过。
3. 精简 `export_inputs` 用于重构检查点导出，其元数据不足以替代原评估完成证据。现已采用独立 `evaluation_inputs` 保存原完成记录、SCUT原failure及独立source_evidence，默认评估加载器明确指向后者。已读最终 `evaluation_sources_final_a.json`：verified=4、pending=0、未启动Isaac。两类包的来源语义在README中分开说明。

## 代码与接口边界

- `export_firmware.py` 只在全新独立目录输出；禁止写入当前 `sim2real_h723/`。导出请求严格要求四个唯一family/task。每个checkpoint独立加载其参数，行走CENet与Actor来自同一checkpoint。
- 原config、训练identity与来源JSON保持原字节；位置表按原路径查找，再独立核验实际文件摘要。Windows原路径只作定位表键，已发布位置使用相对路径。Windows不同根目录的真实导出通过；Linux只读逻辑已查，未在Linux执行。
- 原导出器继续检查轴顺序、动作参考、单位、周期、PACE身份、能力合同、网络形状及完整有限性。两任务 `common_control` 必须一致；`--previous` 最多允许一个角色的checkpoint变化。
- 新工具从指定checkpoint重新生成确定性Actor，保存 `history_origin`；该行为不补造原训练completion，也不把相同更新次数当成history来源证明。
- `pack_export_inputs.py` 保存原文件、SHA和显式位置表，复用已发布checkpoint和大资产；普通用户使用已发布输入包，无需本机原E/R盘封存目录。
- README的安装、导出参数与CLI一致，明确CPU导出与GPU训练依赖分开、历史提交缺失、当前起身V2拒绝原Fudan V1、未完成新机器全环境重装。导出文档也明确改动观测/归一化/机构源码时需要额外语义审查。

## 快照和选择评估

`snapshot_manifest.py` 从Git发布集合生成training相对路径、文件大小和SHA，排除manifest自身，拒绝空集合及解析后逃出training目录的路径。`verify_publication.py` 拒绝重复/空文件集合，并核对四份权重、sidecar及原训练提交未验证状态。`.gitattributes` 的 `* -text` 保持封存文件字节，不让换行转换悄悄改变历史摘要。最终source_manifest需在其他作者全部冻结后生成，当前未提前声称最终快照验收通过。

`evaluation/report.py` 对单case、自选数量或省略录像输出 `SelectedPolicyEvaluationReportV1`，`full_delivery_acceptance_eligible=false`；只有七个定量角色齐全、各128样本并有六份视频时才进入原完整交付报告。统计分母读取真实 `summary.sample_count`，未将单case包装成原完整交付验收。

## 保留限制

SHA与真实历史推理核验能够证明本批四模型的文件身份和数值一致性。它们不能单独证明任意未来模型在所有状态下使用相同观测归一化、几何映射、状态估计或控制源码。新训练必须保留对应源码与输入身份，变更上述语义时单独适配。当前工具不声明实板能力、硬件参数已辨识或新训练一定收敛，也没有将发布提交冒充历史训练提交。
