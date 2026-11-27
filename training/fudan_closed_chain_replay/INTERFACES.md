# 完整闭链回放接口

case 保存 `policy_arm`、`mechanism=scut`、`task`、`sources`（策略原始身份）、`physical_case`（完整机构来源）、`engine`、`num_envs`、`env_indices`、`video`、实施摘要。训练与运行资产分别保存，不修改 source 中的 arm 或 action_contract。

`MappedResponse` 包装原 `MitVelocityResponse`，接收 `[N,6]` 虚拟目标和真实电机 q/dq，腿部由冻结 f/J 转为虚拟反馈后计算原响应，再返回实际轴 Nm。`prime` 使用 f(qm)；`reset` 保留逐环境语义；`steps/history/wheel_state/contract` 保持底层接口，contract 明确虚拟代理、映射位置和 hardware_verified=false。保存每个5ms控制周期的 q/dq、虚拟反馈、J、虚拟/映射力矩、理想功率残差、限幅前后实际力矩，失效现场保留。

理想虚功恒等式使用同一J、实际速度及虚拟力矩以float64独立重算Jdq和Jᵀtau验证；实际float32反馈/施力保持原算法，另记录其功率差及各轴绝对功率和归一化残差。净功率存在相消，不能用净功率作为唯一舍入尺度。两类残差分开保存，非有限值仍立即失败。

`IsaacBackend` 以原完整机构评测后端创建物理和严格重置，策略参考单独设置。`MuJoCoBackend` 以旧只读 build_models/load_case 创建同一完整机构参数，策略来源单独加载。两者公开 CPU 状态、目标参考、step(action,live)、measurements、audit、close；引擎原始状态和故障证据不可伪造。非存活试次不得重新进入同次成功统计。

通用 worker 复用现有 Observations、Controller、summarize。起身最大400控制步、行走站稳最大250步、切换25步、行走1000步；保留现有连续保持、超时优先及七段命令定义。每个试次保存结果、首次失败、阶段事件和真实轨迹，全部128保留分母。短测必须标记 smoke_only，不能产生正式验收通过。

模型/参数/初态/检查点在运行前后核对摘要；读取冻结来源时保持严格检查。文档、实现均经独立 agent 顺序复核后才能正式运行。所有改动仅在本目录，既有训练、大学对照和旧 MuJoCo 评测代码保持原内容。

MuJoCo量化case增加parent_case和acceptance_eligible=false的16实例子case，env_indices同时写入外层和physical_case；父case保持128。每组结果保存source_environment，合并要求来源0..127恰好出现一次、源参数逐行相等、实施/来源/产物摘要完整，子组completed与tool_completed为true且非smoke。子组accepted必须为false。父级重新运行原summarize，不能用子组百分比平均替代。轨迹补齐保存recorded/padding，mapping_recorded在补齐位置为false，原始有限或非有限字段不改写；事件转换为父来源索引。父summary封存子组清单与合并文件，completion封存父summary；正式报告只消费父case及录像。
