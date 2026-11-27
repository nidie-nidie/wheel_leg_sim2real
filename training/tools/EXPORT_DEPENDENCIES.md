# 训练检查点导出到 H723

`export_firmware.py` 在 CPU 上加载真实检查点，核验原 sidecar、配置/观测/动作/执行器/机构身份，恢复原 FP32 网络，生成 TorchScript、固定 ONNX 和逐层数值证据。输出目录必须全新，位于根目录 `sim2real_h723/` 之外。当前已部署模型和固件保持原状。

安装导出依赖：

```powershell
python -m pip install -r training/tools/export_requirements.txt
```

该 requirements 只适用于 CPU 模型导出。Isaac 物理训练需要训练环境的依赖。

## 导出已封存的四个真实模型

从仓库根目录运行：

```powershell
python training/tools/export_firmware.py --sources training/provenance/export_inputs/sources.json --path-map training/provenance/export_inputs/artifact_locations.json --output training/generated/frozen_export
```

文件定位表保存原位置、发布相对位置、bytes 和 SHA256。每个原文件都按原字节保留，运行时仅调整文件定位。检查点中的原 config/identity、历史 manifest 和完成记录保持原文。四个来源均经 `H723CompatibleCheckpointSourceV1` 的严格入口进入模型导出，不依赖本机 R 盘。

## 导出新训练的四个检查点

创建 JSON 请求，路径相对于该 JSON 所在目录解释：

```json
{
  "schema": "H723TrainingFirmwareExportRequestV1",
  "models": [
    {"family":"fudan","task":"walking","checkpoint":"runs/fudan_walking/learner/checkpoints/final.pt","run_directory":"runs/fudan_walking","export_directory":"runs/fudan_walking/learner/export_final"},
    {"family":"fudan","task":"recovery","checkpoint":"runs/fudan_recovery/checkpoint_001000.pt","run_directory":"runs/fudan_recovery","export_directory":"runs/fudan_recovery/export"},
    {"family":"scut","task":"walking","checkpoint":"runs/scut_walking/learner/checkpoints/final.pt","run_directory":"runs/scut_walking","export_directory":"runs/scut_walking/learner/export_final"},
    {"family":"scut","task":"recovery","checkpoint":"runs/scut_recovery/checkpoint_001000.pt","run_directory":"runs/scut_recovery","export_directory":"runs/scut_recovery/export"}
  ]
}
```

```powershell
python training/tools/export_firmware.py --request training/export_request.json --output training/generated/new_export
```

行走需要 checkpoint、原 basename 的 `.sha256.json`、真实训练导出的 `deployment.json/validation_history.npy`。起身需要 checkpoint、原 basename 的 `.json`、运行的 `manifest.json/environment/service_metadata.json` 和真实导出的 `deployment.json/history.npy`。新工具从指定检查点重新生成确定性 TorchScript，history 的实际来源保存在 `history_origin`，不把其他更新的历史声明为当前检查点实时产生的数据。

`completed_updates` 来自实际 checkpoint，可以选择已完整保存的中途更新。输入必须包含全部四个唯一 family/task 角色。同一家两个任务的底层控制必须一致。可选 `--previous <export_bundle.json>` 仅用于最多一个模型角色发生变化的严格替换核对。

新请求的资产路径使用 `training/` 为根目录。迁移原历史配置时可以提供相同格式的 `--path-map`；表中的文件必须与原 SHA256 和大小一致。不能通过修改原配置或打开 verified 标志改变历史身份。

## 文件与控制依赖

| 文件 | 用途 |
| --- | --- |
| `tools/export_bundle.py` | 原固件导出器的训练副本；仅训练根目录定位改变，保留严格模型/合同/SHA 和数值检查 |
| `university_reproduction/evaluation/sources.py` | 原 `_FrozenPolicy`、checkpoint 读取兼容器、动作合同检查；该路径无需启动 Isaac |
| `policy_switching/artifacts/switch_common_nonwheel60_mujoco_all8_20261123_a/models/environment_00/model.xml` | 共同几何来源，冻结 SHA256 `107b1f7123973dd6d7a9abd3e08d1a842908f15a7ccf5e6b7c38c1d569d8e2c0` |
| `dreamwaq_supermimic_official/src/supermimic_isaac/mit_velocity_response.py` | 原响应实现，冻结 SHA256 `9319282a06f000f0634c483f81642f2c7700fed110a2697c63083d0c6553bb25` |
| `outputs/pace_audit_20261124/fitted_model/mit_velocity_model.json` | 冻结 PACE 模型 SHA256 `eed84e538375a41239246503868b5398eb138e020079ce5c2a829d01a284e8b4` |
| `checkpoints/frozen_20261127/{family}/{task}/` | 已部署四模型真实 checkpoint 及原 sidecar |
| `provenance/export_inputs/` | 历史导出/真实 history/元数据/资产的原字节、严格来源 envelope 和相对位置表 |

行走导出 CENet encoder 与 Actor，输入为 `[1,125]`；起身仅导出 Actor，输入 `[1,110]`；两者输出 `[1,6]`。世界模型、Critic、优化器、探索标准差不进入 ONNX 推理图。两家动作轴、执行器和部署传动路径继续分开。

本工具只接受当前网络结构、观测和共同控制合同。修改网络结构、观测处理、动作坐标、控制周期、PACE 或几何时，需要独立适配相应固件合同。

来源校验明确验证资产文件、配置引用的资产清单及其中对应机构的资产摘要。观测合同字段和现有严格导出检查可以验证已声明接口；检查点权重及64条数值历史无法单独证明任意新训练源码在全部状态下使用了相同归一化或相同机构数学。更改这些源码时，应保留训练代码、输入与配置身份并单独审查其部署适配。本次发布四个真实最终模型已经完成与原部署推理结果的比较。

历史数据是否对应同一个检查点，仅在原 deployment 明确记录且匹配检查点 SHA256 时标记确认；更新次数相同不能证明同一分叉模型。缺少该证据时保持 false，同时允许已封存真实历史作为推理数值测试集。

输出 `training_export.json`、严格 `sources.json`、四个模型的原始推理证据，以及 `models/export_bundle.json`。ONNX 导出不包含 STM32 实板验收；`st_verified/firmware_rebuilt/hardware_verified` 保持 false。后续真实 ST 生成、数值验证和 Keil 构建使用根目录部署工具，选择新目录，不覆盖现有权重。

导出报告记录当前发布仓库的 Git HEAD 和工作区 dirty 状态；压缩包缺少 Git 元数据时明确保存 null。当前发布提交用于标识导出源码，历史训练提交未记录时保持 null，原训练身份由 checkpoint SHA256 与 `training_identity_sha256` 追溯。

`pack_export_inputs.py` 是发布来源的封存工具，需要真实原导出和已保存的原 basename 检查点；普通使用者可以直接消费已发布封存内容，无需重新运行该工具。
