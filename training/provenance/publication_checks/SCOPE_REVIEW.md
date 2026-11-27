# training 发布范围最终只读复核

2026-11-27。检查发布副本 `outputs/sim2real_github_publish_20261127/wheel_leg_sim2real`，未编辑训练源码、固件源码、Git索引或凭据配置，未启动硬件或训练。

本次扫描未发现需要阻止发布的凭据、私钥、大文件或意外环境目录。`git diff --name-status origin/main -- sim2real_h723` 的实际输出为空，固件目录保持原main内容。

## 实际文件范围

| 项目 | 结果 |
|---|---|
| training实际文件 | 747项，253,255,364字节 |
| Git拟发布文件 | 741项，253,100,128字节 |
| 凭据文本模式 | 0命中；覆盖私钥头、GitHub/AWS类token、URL内口令、JWT及含短字面值的口令/API密钥赋值 |
| 敏感文件名 | 0命中；覆盖.env、私钥、证书容器、凭据文件名等 |
| 大于等于100MiB的拟发布文件 | 0 |
| 最大文件 | `university_reproduction/fudan/assets/training_serial.usdc`，35,541,256字节 |
| 意外运行/安装产物 | 未发现EXE、DLL、RAW、日志、压缩包、视频、AXF/HEX/MAP或对象文件 |
| 缓存 | 3个`__pycache__`目录、6个`.pyc`，全部被Git忽略，不进入发布集合 |

四份原始checkpoint总计33,178,100字节，位于 `checkpoints/frozen_20261127/{family}/{task}/`。另外两个290,473字节的`actor.pt`属于历史评估来源证据，没有把中途训练checkpoint成批上传。

大文件主要为本车USD资产、四份checkpoint和配对仿真输入。`archives/wheel_leg_rl_runs/four_policy_evaluation_20261126_b`中的初态、物理参数及摘要由MuJoCo配对评估/闭链回放入口明确引用；`outputs/mujoco_geometry_20261126`保存对应cooked几何，属于已选择的运行输入。未发现虚拟环境、site-packages、安装器、完整训练输出目录或原始实板采集数据混入。

## 来源说明

README与`provenance/README.md`明确保留四次历史训练Git提交缺失事实。它们区分原训练identity、当前发布快照、新路径适配后应重新准备的配置，以及原Fudan V1精确源码未找到的限制。SCUT原导出失败和独立后处理没有被写成原完整训练导出已通过。当前封存模型使用原SHA追溯，没有把本次发布提交冒充历史训练提交。

`evaluation_inputs`与`export_inputs`的语义已分开：前者保留原评估完成证据，后者用于真实checkpoint与真实history的兼容导出。历史E/R盘路径作为证据保留，实际定位由相对位置表与摘要检查完成。

## 证据与限制

本次实际命令退出0，逐文件清单、大小、SHA、Git发布集合成员标记及模式扫描结果在 `FINAL_SCOPE_SCAN.json`。复核脚本为 `final_scope_scan.py`，报告包含其自身SHA。

模式扫描无命中仅表示本次识别模式未发现敏感数据，不证明任意编码形式的敏感信息都不存在。文件数量对应扫描时刻；`source_manifest.json`尚待所有作者冻结后生成，最终manifest及Git发布集合一致性需要随后单独核对。
