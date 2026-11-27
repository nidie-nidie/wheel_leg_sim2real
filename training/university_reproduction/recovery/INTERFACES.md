# 倒地起身接口

日期：2026-11-25。

华工起身的 TGS、物理合同、子步隔离及 `extras.learning_valid` 以 [TGS与闭链恢复设计](TGS_RESET_DESIGN_20261125.md) 为准。配置显式增加 `physics_contract` 字段并进入身份摘要，旧版本恢复被拒绝。复旦和行走保持原物理行为。

## 配置与身份

`prepare.py` 读取已接收的旧起身配置，生成 `UniversityRecoveryConfigV2`。外层保存 `arm`、`num_envs`、`seed`、`updates`、`run_kind`、`physics_contract`、源码和输入文件清单、资产和动作身份、身份摘要；内层 `legacy` 保存原起身合同，运行目录和环境数按本次任务设置。原PPO、奖励、成功条件和观测合同逐项比较，额外字段或不一致值直接拒绝。

配置准备函数允许 `save_interval` 参数，必须为正整数，写入 `legacy.ppo.save_interval`，默认保留原间隔100。本次显式设置25。校验时仅此运行存档字段可与已接收来源不同，其余 `legacy` 必须完全一致；间隔仍进入身份摘要。预检更新数至少为22，并覆盖一次周期存档后的一次更新；间隔25时为26。原Runner直接使用该字段保存，最后一次更新另按原逻辑保存，重合时只保存一份。输出目录可位于R盘，路径及SHA封存按解析后的绝对根目录执行。

允许的组为 `fudan` 和 `scut`，运行身份为 `preflight`、`capacity` 和 `train`。正式训练入口需要同身份的完整预检及所需容量报告。准备配置不启动仿真。输出目录必须为新目录，恢复明确提供同组检查点。

## 后端与姿态

`RecoveryPhysicsBackend(arm,num_envs,device,seed,run_dir,pose_bank,record_guard_events=True)` 派生共同物理后端。复旦动作零参考采用旧起身 `REFERENCE`；华工初始化时用冻结几何、同支路、无投影逆解取得对应实际参考，正向回代误差不超过1e-5rad。然后安装旧八姿态为本任务 `_bank_q/_bank_dq/_bank_root/_bank_body`，安装前后核验动作参考和动作合同不变。初态根状态使用link位姿和link速度；本批姿态速度均为零。刚体文件XYZW转换为PhysX检查所需WXYZ。源文件和审计依赖逐项核对SHA256。共同基类构造期间的站立重置标记为构建检查；倒地重置另记bank身份和阶段。

`reset(ids,pose_ids)` 使用真实关节/root写入和PhysX FK回读。环境编号唯一、姿态编号为0至7。位置误差不超过1e-4m，角度误差不超过1e-3rad，关节位置/速度和根速度误差不超过1e-4，闭合不超过5mm，重置穿透不低于-1mm。失败保存现场，不调整初态或门槛。

`step(action)`、`state()`、`audit()` 和 `close()` 使用共同后端原实现。状态包含虚拟关节、各组实际施力、原base构件COM高度和速度、投影重力、角速度、膝关节位置和真实接触力。作用轴、PACE、随机化和资产限制见本目录架构文档及共同后端接口。

## 旧任务适配

`ComparisonRecoveryEnvironment` 提供原 `RecoveryPPORunner` 使用的环境接口：`num_envs`、`device`、`cfg.is_finite_horizon=True`、`clip_actions=None`、`unwrapped`、`step()`、`_get_observations()`、`environment_state_dict()`、`restore_environment_state()`、`check_workers()` 和 `rollout_barrier()`。

适配器继承 `MultiPoseRecoveryEnv`，保留原 `SinglePoseRecoveryEnv` 的 `_get_rewards`、`_get_observations`、`_add_rollout`、`check_workers`，以及原多姿态 `_get_dones` 和 `rollout_barrier` 的完整继承调用。含零参数 `super()` 的原方法在真实子类上调用。初始化、物理/重置接口、状态存档和关闭由适配器覆盖，构造时不调用旧DirectRLEnv初始化。实际 `sim/scene/robot/contacts` 均来自共同后端；只读属性按真实对象提供。适配层负责提供原方法使用的张量及真实数据；不得创建空的物理检查或伪造日志统计。

`_read_state()` 消费 `backend.state()`，保持世界速度到机体及ControlFrame的一次转换。`_root_com_linear_velocity_w()` 返回该状态的 `task_com_velocity_w`，`_root_com_position_w()` 返回 `task_com_position_w`，成功判据与奖励均使用原base构件的同一测点。

`_inspect_physics()` 将共同后端逐子步的真实失败位映射为旧任务位：闭合bit0、穿透bit1、限位bit2、异常速度bit3；原方法加入400步期限bit4。有限超速保存现场并返回失败位，在本控制步末通过原任务失败、奖励、`terminated=True/truncated=False`和逐环境严格重置处理；同一步出现的失败原因按位保留，不添加timeout bootstrap。华工有限闭合超差先保存现场，再逐子步隔离，控制末失败重置，并输出 `learning_valid=False`；其他入口保留闭链全局停止。非有限值、施力或参数不一致、重置失败停止。逐环境最小高度与最大闭合指标必须来自真实后端读数。

一次 `step()` 顺序为：用执行前真实重力保存当前势函数并保存前两次动作；执行四个实际物理子步；递增回合长度和全局控制步；调用旧终止/奖励/观测；保留重置前终态、奖励和各姿态归属；重置完成环境、PACE内部状态和动作历史；返回新观测。新回合历史填充本次真实重置观测。成功保持和剩余时间比例分别为保持步数/50及(400-回合长度)/400。

| 返回字段 | 形状 | 语义 |
| --- | --- | --- |
| 环境obs.policy | N×110 | 五帧22维Actor观测 |
| 环境obs.critic | N×34 | 旧起身Critic训练观测 |
| 环境reward | N | 旧奖励及原有两项附加惩罚 |
| 环境terminated/truncated | 各N | 成功或失败、全零截断；期限包含在失败中 |
| extras.observations | policy/critic | 自动重置后的观测 |
| extras.terminal_observations | policy/critic | 自动重置前观测；闭链隔离行为有限占位，不能作为真实终态 |
| extras.learning_valid | N bool | 闭链异常控制步为false，PPO全部优化项排除此行 |
| extras.terminal_observation_valid | N bool | 闭链隔离行为false，禁止作为动力学终态样本 |
| extras.success/failure/pose_ids | N | 重置前的本回合归属 |

实际环境 `reset()` 返回 `(obs, extras)`，`step()` 返回 `(obs,reward,terminated,truncated,extras)`，由原 `RslRlVecEnvWrapper(clip_actions=None)` 转换为Runner四元接口。不得返回 `time_outs`。rollout边界的非终态价值计算仍由旧Runner完成。Actor没有CENet，不使用行走125/79维接口。

## 验证产物

`run.py --prepare` 生成两组配置；`--preflight --config ... --output ...` 顺序启动真实物理、旧Runner及恢复验证；`--capacity` 进行独立容量检查；`--train` 为显式正式训练入口。配置准备函数接受本次存档间隔，正式队列使用已封存配置，不在运行期间修改。

预检报告分开保存来源/资产、八初态FK、物理保护、真实400步期限、Actor输入隔离、PPO更新与有限梯度、同组恢复、跨组拒绝和导出回读。每项报告绑定实际文件大小及SHA256，失败项保留失败状态。容量报告保存真实环境数、24控制步、196608转移、40次mini-batch优化及保护重置证据；不能以小环境结果替代8192容量结果。

报告文件封存先将根目录与文件路径都解析为绝对路径，再记录根目录下的相对路径、大小和SHA256。命令行接受相对或绝对输出目录，两者不得改变封存结果。报告生成失败不追认为容量报告通过，保留已完成worker的原始记录，修正后按新源码身份重新验证。
