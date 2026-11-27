# 共用学习器与物理后端接口

## 数据与计数

共用现有 `common_walking_v1` PhysicsClient/服务协议，消息数组使用float32或bool：

| 字段 | 维度 | 定义 |
| --- | --- | --- |
| frame | N×25 | 本车角速度3、投影重力3、命令3、虚拟腿位置偏差4、六轴速度6、上次动作6 |
| critic | N×79 | frame25、速度3、原base构件随机COM高度1、真实施力占能力6、物理上下文37、回合剩余1、前次动作6 |
| velocity_target | N×3 | 当前真实机体线速度的CENet监督 |
| action | N×6 | 未裁剪策略样本；四腿位置增量、两轮速度目标 |
| terminal | 与observation相同 | 刚执行动作之后、命令变化和重置之前 |
| observation | 与terminal相同 | 下步命令或自动重置后的观测 |
| reward/terminated/truncated | 各N | 本车共同任务；物理失败优先于超时 |

PPO一次更新为24控制步，控制20ms，物理5ms×4，5epoch×8mini-batch。正式配置使用相同环境数、随机种子、更新次数。预检优化有独立目录和显式身份，不计入正式训练。

## 后端

`common/backend.py` 提供 `SharedPhysicsBackend(arm,num_envs,device,seed,run_dir)`：

- `robot/scene/sim/joint_names/body_names`为真实Isaac对象与名称。
- `reset(ids,seed_ids)`恢复冻结站立库并返回真实FK误差。
- `step(action)`执行四个物理子步，返回施力、闭合、碰撞及速度诊断。
- `state()`返回本车虚拟状态、共同原base构件COM高度/速度、机体角速度和投影重力，并保留合并root COM诊断。几何COM点速度由真实link twist计算。
- `audit()`从PhysX读取全部实际参数并核对创建计划。
- `close()`清理本后端资源。

复旦动作顺序 `[jIO,jOP,jAG,jGH,jwheel_left,jwheel_right]`，华工动作顺序 `[jIO,jIJ,jAG,jAB,jwheel_left,jwheel_right]`。每组保存 `action_schema`、各自 `action_reference_rad`、共同 `observation_reference_rad`、轮方向、资产SHA。实际/虚拟位置和速度转换只改变状态表示；华工施力保持实际轴PD。两膝限位分别[-92.5,3]和[-3,92.5]度，控制统一使用rad。

奖励中的力矩平方项为各组实际施力轴的 `sum(tau_actual**2)`，Critic的六维施力也采用各组实际轴顺序。腿部状态及速度使用共同虚拟坐标；当前奖励不把实际轴力矩与虚拟轴速度相乘。两组力矩平方反映各自执行方式的施力代价，属于执行方式差异；不能解释成相同虚拟轴的力矩误差。

当前provisional PACE的四通道按既有实际电机角色绑定：串联jIO/jOP/jAG/jGH分别消费jIO/jIJ/jAG/jAB通道，两组使用相同模型；串联轴接入属于执行器等效近似，保留适用范围身份，不宣称实机传动已标定。响应在5ms执行，反馈不延迟，目标按模型约定延迟；最后加入现有摩擦先验并按实际能力限幅。原生Implicit PD为零，全部实际力矩写入目标自由度并回读，不重复叠加执行器。

## 随机化与Critic

37维上下文沿用15源实体质量因子、底盘COM偏移3、Kp6、Kd6、能力6、摩擦1。15个因子按 `ENTITY_MASSES_KG` 的固定名称顺序抽样；串联后端按 `asset_manifest.json` 的合并归属重算实际七体参数，保留来源因子。固定MIT增益相对本次实际名义增益偏差为零，轮内部PID未辨识，轮增益特征按该模型固定参数身份记零。两组使用相同随机数流及分布，并核对对应源因子一致，禁止为缺失连杆随意填充质量状态。

PhysX惯量接口为COM处、link坐标表达的完整3×3矩阵，底层使用float32主轴分解及矩阵回构。源double计划保持有限、对称、正定及三角不等式检查；实际回读沿用原相对精度要求`rtol=1e-5`，按每个环境、每个刚体检查`||I_actual-I_plan||∞ ≤ 1e-5·||I_plan||∞`，所有范数计算使用double，避免接近零的非对角元素成为相对误差分母。此相对精度为完整张量的工程核验要求，float32 epsilon倍数仅作诊断记录，不宣称固定epsilon倍数是主轴分解的通用误差上界。原质量、COM和材料检查保持；实际矩阵还须通过反对称舍入界、正定、三角不等式和实际主轴四元数对角化检查。保存原始计划与PhysX回读、逐体误差和所用精度界，数值核验不修改安装到仿真的任何参数。

## 身份与启动

`common/prepare.py`生成两组相同学习合同、不同后端合同和源码摘要。`common/run.py`提供准备检查、物理服务、学习器、预检和正式启动。正式启动要求同版本预检报告、实现/资产/姿态/模型摘要、真实PPO通过以及仅本机CUDA设备。

checkpoint保存学习源码、物理参数和动作身份。恢复必须同后端同合同；物理重建与原学习器相同，按完整rollout边界重置回合。导出Actor为125→6，附带对应动作合同，真实导出回读误差<1e-6。原训练入口与原配置不增加大学算法分支。

预检报告采用`UniversityCommonWalkingPreflightV2`：安全动作物理预检保持零保护终止；随机探索分别记录`joint_limit/penetration/loop_closure/excess_velocity`及其联合终止数。`recovered_guard_terminations`仅在这些环境通过真实FK重置后产生，必须等于联合终止数。闭链或异常速度终止、程序异常及参数/施力错误均拒绝启动。预检的每个保护子步保存触发环境的步前/步后状态、接触与逐碰撞体最低点、目标与施力；正式训练保存各类首次现场、全部计数和峰值。训练链路通过状态与未训练策略控制质量分别报告。

预检的`reset_events.jsonl`仅在真实FK重置成功后追加，包含环境ID、控制/物理步、来源初态索引、重置前后代次和完整FK报告；保护子步中的环境ID与重置代次必须逐项匹配到同一控制步末尾的成功重置。`excess_velocity`保持线速度50m/s、刚体角速度200rad/s、关节速度1000rad/s阈值，返回逐环境失败位，四个物理子步累计后在控制步末终止并重置对应回合；健康环境继续。行走返回`terminated=True`且`truncated=False`，起身另保存失败原因bit3并使用原失败奖励；这些终态不添加timeout bootstrap。闭链超差在保存现场后立即抛出异常，停止后续物理步；非有限反馈、施力或参数不一致、重置验证失败仍立即停止。完整预检报告继续检查超速计数并拒绝含超速的准备结果。
