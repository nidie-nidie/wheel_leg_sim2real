# 华工 V14 DreamWaQ 本车适配

日期：2026-11-24。准备入口只检查来源、配置和资产；验证入口只运行物理与网络前向。PPO 学习必须使用显式 `--train`，本轮不执行。

## 官方来源与继承

上游为 `https://github.com/scutrobotlab/wheeled-legged_RL.git`，固定提交 `1a26356d6f591734d4f6f666f5cead1a6925da67`。`source/agent_rl` 的38份公开文件已从同一提交展开；不引入其他工作区算法。

环境直接继承 `agent_tasks.direct.wheelbipe.wheelbipe_V14.env.WheelbipeV14Env`，其继承关系为 V14→V13→Wheelbipe25V3→Isaac Lab DirectRLEnv。配置继承官方 `WheelbipeV14FlatDreamWaqEnvCfg`。算法、网络及 rollout storage 直接导入官方 `agent_rl` 原文件。

保留官方动作处理、20ms 策略周期、5ms 物理/IdealPD 更新、观测噪声/延迟、奖励公式及权重、终止流程、DreamWaQ CENet、24步采集和原 PPO 更新定义。硬件能力和可用结构通过本目录配置声明。

## 轴与控制

策略四个腿动作绑定 `jIO,jIJ,jAG,jAB`，其后为 `jwheel_left,jwheel_right`；数组顺序由适配层明确保持。四腿均为实际底盘电机位置目标，目标为官方 `default_joint_pos + 0.5 * action`，保留官方目标边界与动作延迟；轮目标为官方速度缩放与边界。

腿部 IdealPD 参数使用已选本车名义值 `19.902319902319903/.5995115995115995`，能力18Nm；轮部使用软件速度反馈的同一名义阻尼 `.5995115995115995`，能力2.42Nm。此处使用 IdealPD，不加载 PACE 代理；控制定义属于所选华工路线。所有原生被动关节 K/D=0，不添加虚拟膝目标、传动目标逆解或 Jᵀ 控制。机械限位保留资产中的 jOP/jGH 上下界。armature保留所选上游配置：主动腿 `.015795 kg·m²`、被动 `.0001 kg·m²`、轮0；它们属于名义配置，尚未由本车PACE独立辨识。主动腿17rad/s、轮60rad/s执行器速度参数保留上游值，实际硬件允许速度待核验。

## 机构索引适配

独立 `RoleArticulation` 只把官方 front/rear/wheel 查询角色转换为本车真实名称，PhysX 仍使用真实26关节、27刚体。官方 front1 对应 jIO/jAG，rear1 对应 jIJ/jAB；front2、front3、front4、rear2 分别用于绑定本车被动连杆 jOP/jGH、jJM/jBE、jMK/jEC、jKN/jCF。这些角色只服务索引和成对统计，不能解释为两个机构几何相同。

本车没有 spring、guide、gimbal；配置关闭对应系统，并移除仅作用于这些部件的事件。只有明确列为不存在的角色允许返回空列表，其余未知查询或数量错误立即报错。奖励与接触查询通过相同角色映射获得真实传感器索引。全部非轮碰撞部件进入 undesired contact，base_link 仍为接触终止对象。

`_validate_v14_bookkeeping` 核对本车完整26关节、27刚体、四腿两轮及关闭的可选部件，替代官方硬编码12腿关节/2弹簧检查。`_setup_scene` 保留官方场景与地面创建顺序，仅创建独立的角色 Articulation。

## 完整闭链重置

官方六杆解析逆解对应华工机构，本车使用已封存、包含完整26关节/27刚体的8份真实站立就绪姿态。准备过程保存每份来源 SHA、真实记录帧和轴/刚体顺序。该入口使用站立来源；此前地面姿态不混入平地DreamWaQ重置库。

重置以同一真实来源帧的26维q、root pose、root COM及27份body pose为一个整体抽样。官方reset事件产生的平移增量和局部转动增量围绕该来源COM施加；内部关节速度统一为零。使用完整PhysX cooked hull计算全部碰撞体的最低高度，仅在必要时向上平移整个机构，使计划构型最低点达到1mm净空；保存原始最低点、抬高量、参考点和最终root/body目标。

实际写入只调用Articulation的root pose、root COM velocity和全部26维关节接口，再使缓存失效并执行forward。27份期望body pose只用于净空计算和读回比较，不逐刚体覆盖物理结果。预检直接读取PhysX的27份link transforms，与计划位置/姿态逐项比较，并检查真实闭合和最低碰撞点；树机构无法重现来源几何时保留残差，超过完整读回或物理门槛即停止。

合法姿态库重置是本车几何适配差异；其覆盖不等于官方长度/角度连续重置分布完全相同。正式训练前必须在报告中给出实际采样分布与初始化通过率。

官方absolute_height继续读取link原点高度。本车CAD原点、COM和四个底盘髋轴中点存在差异；预检同时保存这三种高度及完整初态几何，不能依据link高度单独认定站立。参考点、离散重置分布、Isaac Lab版本和PhysX后端均作为本车移植差异记录，真实物理预检未通过时保持训练未验收。

## 观测接口与加载检查

官方 DreamWaQ 配置声明 policy28、policy_hist140、critic32、prev_critic32、critic_hist32、状态估计4。适配层保持这些声明，并明确关闭从 Flat 配置继承的额外39维 privileged block；原配置存在32维声明与该 block 同时启用的冲突，此项作为配置兼容修正记录，验证使用真实张量 shape 断言。

所有算法输入继续使用官方字段顺序、缩放和 CENet 历史。网络及算法源码均保存 SHA256；不能从其他 checkpoint 宽松读取或复制旧训练权重。

## 文件与验收

- `source_contract.py`：验证官方提交及源码摘要、设置隔离导入路径、生成准备报告。
- `roles.py`：纯名称/角色定义与严格转换；同时支持配置和传感器查找。
- `config.py`：继承官方 DreamWaQ 配置，绑定本车 USD/执行器/事件/声明维度。
- `environment.py`：直接继承官方环境，适配角色 Articulation、场景创建、完整重置、机构检查。
- `run.py`：默认准备；`--verify` 显式初始化 Isaac 并执行真实前向/物理检查；`--train` 才创建官方 runner 并调用 learn。
- `verify.py`：检查固定来源、角色顺序、完整姿态库、真实网络接口，不运行优化器。

训练资产固定为 `assets/training_closed_chain.usdc`。来源/资产/适配代码/软件版本写入每次输出的 manifest。静态准备与语法检查可在不启动 Isaac 的条件下完成；真实导入、初始化、步进和网络前向由根进程统一在5070Ti执行。Windows入口在AppLauncher之前显式导入真实torch/tensordict依赖，保持本机已经成功使用的加载顺序。完成准备不表述为训练完成或 sim2real 验收。

## 正式训练阻断

本车模型的root X轴为左右方向，官方任务按Y轴区分左右、X轴作为前进方向；root原点距离髋部约1.27m。任务frame、左右/前进观测、奖励参考点及连续重置分布尚未完成本车适配，因此当前禁止正式训练。

`--train`必须同时提供 `--preflight` 正式JSON。其schema为`SCUTV14FormalPreflightV1`，`source_commit`、`asset_sha256`和完整`implementation_sha256`须与当前准备报告一致；`physics_verified`、`network_interface_verified`、`task_frame_verified`、`reset_distribution_verified`必须全部为true。本轮准备/静态检查/副本图片均不生成这些验收标记。
