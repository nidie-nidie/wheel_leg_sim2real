# 独立 MuJoCo sim2sim 评测接口

`model.py`读取当前USD及配对Isaac参数，生成每实例MJCF和来源/参数/几何/初态核验报告。仅可使用有证据的初始速度，惯量按COM处link坐标完整矩阵转换，保留浮点三角边界处理的量级及证据。

`Backend(case, output)`运行CPU Torch批推理与独立MuJoCo实例。公开 `count`、`device`、`action_reference_rad`、`observation_reference_rad`、`control_steps`、`physics_steps`、`joint_names`、`body_names`。`state()`返回与 `evaluation.Observations`一致的CPU Tensor字典。`measurements()`返回 `(state, measured)`，measured字段沿用evaluation接口，包含height_m、tilt_rad、linear_velocity、world_linear_velocity、angular_velocity、root_position_w、heading_rad、wheel_support、nonwheel_weight_fraction、ready。

传动forward和J乘实际关节速度固定逐行N=1，周期残差及phi0、tilt、heading的三角函数也固定逐环境相同形状；健康实例筛选只决定执行哪些行，不改变单行计算形状。分区与录像回归要求初态、真实控制前缀及全部记录字段逐元素相等，不放宽数值门槛。

`step(action, live)`接收[N,6]有限动作及[N]布尔存活掩码，保存故障前现场并仅停止故障实例；每控制周期按1/5/20ms时序执行。返回 `failures`各[N]掩码、`loop_error_m`、`collider_minimum_height_m`、`motor_saturation_fraction`、`torque_nm`、`unclipped_torque_nm`、`joint_position`、`joint_velocity`和四项maximum速度/限位峰值，以及首次故障证据。`audit()`核对参数不变并返回身份及实际计时。`render(index,width,height)`仅渲染冻结或实时MjData，不推动物理。`close()`关闭Renderer。

每case含name、arm、task、num_envs、source_case、Isaac源文件摘要、sources、video及solver配置；video为两组switch的前8试次参数重放。MuJoCo任务solver统一Newton，训练来源PGS/TGS单独记录。sources沿用现有严格prepare_source，拒绝错误checkpoint或运行合同。

`worker.evaluate`复用两个独立Actor、Observations、Controller和summarize，完整保存control_step×environment轨迹、results、stage_events、summary和故障证据。工具错误输出failure及partial_trajectory后抛出，不填写任务通过。trace的active包含首次姿态失败真实行、排除首次物理故障行及其后行；results的首次失败控制步从1开始。

`run.py`准备冻结plan并顺序运行六个128量化任务和两个8环境组合录像。录像再次运行同一初态子集，核对定量轨迹与控制结果；交付REPORT和delivery。静态比较与真实物理检查完成后方可量化运行。

`parallel.py`在同一冻结plan中增加各量化case的8个16实例分区条目，用既有worker独立执行，最多8个进程。分区summary明确acceptance_eligible=false；主case的完整128结果由merge严格重建。合并轨迹维持原字段和dtype，额外padding_mask标识非真实尾行，stage_events/results的environment换为source_environment。父summary的actual_physics_steps必须标明全局调度时钟与各实例真实计数的区别，不将各进程运行时间叠成物理时间。所有分区完整退出且来源/参数摘要一致后才生成主case summary。任一工具错误停止该case并保存分区结果，不填写完整通过。两组录像使用原worker并对量化前8的真实前缀精确比较。
