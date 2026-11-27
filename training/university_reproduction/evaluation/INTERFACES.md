# 四策略评测接口

## 输入与身份

`sources.py` 对 `fudan/scut × walking/recovery` 提供只读来源；每项包含原始检查点、sidecar、配置、原完成记录或显式最终来源独立证据包、模型导出、物理与动作合同和SHA256。预先完成的三份模型在准备时核验，华工起身仅在1000次更新完整保存并经所选来源分支核验后加载第1000次检查点。

评测准备输出 `plan.json`，包含固定来源、128环境、逻辑姿态编号、独立随机源和任务列表。任务为四项原求解器能力测试、华工共同TGS行走归因测试、两项连续切换。配置只能在评测前创建；已运行目录禁止覆盖。

`PolicyPair` 分别提供 `recovery(history[N,110])`、`walking(history[N,125])`，返回有限float32原始动作 `[N,6]`。网络冻结且无需Critic。行走的CENet和Actor必须来自同一checkpoint。

## 观测与动作

`Observations.observe(frame_id,state,command,applied_targets=None)` 使用共同后端的训练状态定义，构造起身22维与行走25维帧，再分别更新5帧历史。同一控制帧重复调用返回同一结果，不重复推进历史。同帧输入改变直接拒绝。`applied_targets` 为上个20ms周期传给后端的未量化、未延迟请求目标，与训练原始动作对应。不能从被动轴反馈取代华工训练采用的实际轴→f/J虚拟反馈。

`Targets.decode(action,reference)`、`encode(targets,reference)` 使用冻结的原尺度，不裁剪动作。腿目标为弧度、轮目标为策略正方向rad/s；右轮实际方向转换由共同物理后端统一执行。组合先解码两个策略目标、在同一坐标插值，再编码到固定后端的实际参考。记录原始输出、物理目标和两套等效previous_action。

## 后端与结果

评测只继承/包装现有物理后端，不修改训练文件。每个物理子步保留真实故障位与峰值；首次失败锁定该环境终点。失败后的隔离或技术重置明确记录，不计入该测试轨迹，不影响其他环境结果。

`worker --plan ... --case <冻结任务名称> --output ...` 在唯一Isaac进程中执行，任务、机构、求解器从plan对应任务读取；摄像由显式参数开启。启动前拒绝错误组别、求解器任务组合、缺失最终模型、SHA或合同变化。

多相机录像关闭时先解除全部annotator，再统一销毁render product，随后关闭物理环境与应用；不能在仍有其他annotator使用共享渲染节点时删除单个product。

`metrics.summarize(trace, results, task)` 只使用NumPy汇总真实控制记录，`task` 为 `walking`、`recovery` 或 `switch`。`trace` 各字段均以 `[控制帧, 环境, ...]` 排列：

| 字段 | 定义 |
| --- | --- |
| `height_m`、`tilt_rad` | 训练任务参考高度和真实倾斜角；高度沿用 `original_base_component_randomized_com` |
| `linear_velocity[...,3]`、`angular_velocity[...,3]` | ControlFrame中的真实线速度和角速度 |
| `world_linear_velocity[...,3]` | 任务参考点的世界线速度，起身条件使用其世界水平分量，移动跟踪仍使用ControlFrame速度 |
| `root_position_w[...,3]`、`heading_rad` | 同一任务参考点世界位置；根连杆局部负y方向对应的控制前向世界航向 |
| `command[...,3]` | 本控制周期实际使用的前向速度、转向角速度和高度目标 |
| `wheel_support[...,2]` | 左右轮各自真实向上接触力至少1N，布尔值 |
| `nonwheel_weight_fraction` | 真实非轮向上承重总和除以本环境实际重量 |
| `phase` | `RECOVERY=0`、`TRANSFER=1`、`WALK_STAND=2`、`WALK=3`、`DONE=4`、`FAILED=5` |
| `step` | 本行所属控制阶段已执行的控制步，执行前阶段计数加1，以1开始 |
| `active` | 执行前仍存活且本控制周期未发生物理故障的真实行；姿态保护首次失败的真实当步仍保留，失败后的行不参与状态质量统计 |

`results` 为每环境记录列表，包含 `environment`、`initial_pose`、最终 `reason`、控制器 `success`、`walk_steps`、`recovery_steps`、`first_failure_control_step`。无失败时首次失败步为null，发生失败时使用整个会话从1开始的控制步；原始guard子步现场另外保存。控制器结果与轨迹完整性、物理质量门槛共同确定每条试次的 `passed`，不能仅凭控制器 `success` 通过。

`summary.json` 保存 `completed`（工具完成）、`accepted_fixed_samples`、`accepted`、`gate_observations`、来源身份、每姿态/总体成功率与双侧95% Wilson区间、每环境可重算结果、阶段统计、首次失败原因、各指令指标和有效覆盖、`evaluation_schedule_prefix`、20秒扩展结果、起止物理摘要、视频及控制步证据路径。仅全部128条试次通过时两个接受字段为真。失败及未执行段的 `passed=false`，仍计入初始试次分母；没有样本的指标使用null。8环境录像会话具有独立参数和初态身份，不能替代128条量化结果。

`run.py` 负责只读监控当前训练，确认进程退出、原`completion.json`或显式`UniversityRecoveryFinalSourceEvidenceV1`及第1000次checkpoint后顺序评测；每个子任务独立目录和日志。任一策略能力失败继续完成其他能力测试，并保留对应组合的真实失败结果；工具错误保留现场后定位，不伪造通过。
# 最终检查点独立证据包

`final_checkpoint.py`仅接收本次华工TGS第1000次检查点。输出`UniversityRecoveryFinalSourceEvidenceV1`及新的export目录，引用原始failure、manifest、metrics、全部checkpoint摘要、真实保存历史、同设备CPU/CUDA推理比较和跨设备数值差异。`completed=true`仅表示独立证据包完成；`training_updates_complete=true`、`training_completion_present=false`及`original_export_gate_passed=false`分别描述原训练状态。来源加载器显式识别该schema，禁止将其改写成原训练completion。正式测试仍加载相同SHA的原始checkpoint，所有历史来源均封存大小与SHA。
