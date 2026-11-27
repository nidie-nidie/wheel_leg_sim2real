# H723 实施记录（2026-11-27，通信修复版）

## 当前修复版

本轮依据用户批准的 [通信修复合同](docs/COMMUNICATION_REPAIR_20261127.md) 完成以下修改。当前证据位于 `../outputs/sim2real_h723_fix_20261127/`；下文“修复前历史记录”保留当时结果，不能替代当前源码身份。

| 修正范围 | 当前实现 |
|---|---|
| CAN发送并发 | 两侧任务保留，整个HAL FIFO提交保存/恢复PRIMASK，初始化与提交结果分别统计。 |
| CAN接收 | 消费中断入口积压帧；HAL成功、经典标准数据帧、8B、设备及载荷身份检查通过后才更新。接收区64B，避免异常DLC越界。 |
| 来源目标编码 | 通用编码器保持严格检查；生产MIT位置与LK A2保留训练已有协议饱和，只编码一次，不从反解float再次量化。非法增益、前馈及非有限值不提交。 |
| PS2/START | 板端使用统一模式/0x5A解码，REMOTE恢复AboveNormal。手动请求按START会话保存，暂停和新会话清理旧请求，旧周期不能消费新请求。 |
| 日志收尾 | 运行期间等待目录提交不扣收尾预算；已提交操作继续计时。快速START不再仅因该等待使日志FAILED。 |
| Flash/USB | USB逻辑服务先建立；Flash准备失败后INFO仍返回原因，存储请求返回未就绪且不调用Flash。 |

上电仍按dev在INS准备后逐轴使能十次；START开启/暂停策略，暂停时DM五参数全零、LK A1零转矩。△请求起身、○请求行走，方向按住/松开。没有增加健康、ACK、机械标定或日志就绪使能门，没有改变模型、训练PD、动作尺度或力矩合同。

当前生产源码身份为 `03e358c717e1707340aa7f2839912a727a473eadd7cf38eafd51d61be2da5097`，详见 `firmware/generated-assets/provenance.json`。模型包仍为 `models/export_20261127_d/export_bundle.json`，SHA为 `72166bd404bdb8f652896a91ce049e3eb542b7edf5d62c831acbc125b80c3398`。

| 本轮实际执行 | 结果与证据 |
|---|---|
| 通信/轴变换/PS2生产函数 | 5555条断言，四纯模块AC6编译通过；`final_communication.log`、`build/communication_host/verification.json` |
| 严格协议和来源饱和 | 4143条断言，协议/BSP/Motor三单元AC6编译通过；`can_final/verification.json` |
| 原Torch与生产DLL编码 | 12360个轴目标的整数码及对应位置/速度字段相同；该Torch方法不生成MIT其他字段；`can_source_comparison_c/comparison.json` |
| 数值核心 | 生产不变量、FFI及六模块AC6编译通过；`final_numeric.log`、`build/numeric/build_manifest.json` |
| 日志/USB真实文件后端 | 37337条断言，五生产单元AC6编译通过；`final_log_build.log`、`log_after/build_result.json` |
| 独立PC解码与导出 | 四会话3个SEALED/1个PARTIAL，42个响应CRC与四份导出字节/SHA相同；`LOG_REGRESSION_RESULT.json` |
| 四份完整Keil固件 | 实际UV4/AC6编译链接，全部0错误/0警告；`four_target_build.log`、`build/keil/<target>/build_result.json` |

断言数包含逐页检查，不代表独立场景数。历史CAN owner用例只验证独立模块，当前固件不链接该所有者，不能解释为双任务总线实测。Torch表示值有两项负零与线协议整数0解码正零的位差异，数值及目标位置/速度字段相同，首次严格位比较失败证据保留。

日志已验证普通封存、6秒快速START等待、18次重复START和pending期限。快速再次START时，旧会话仍收尾、新会话未准备好的区间可能暂未记录，控制继续；不声称每个START都有完整会话。pending用例在真实文件写入后延迟收集完成结果，并推进逻辑时间，不代表实板I/O卡死测试。

三位agent交叉复核报告为 `CAN_REMOTE_INDEPENDENT_REVIEW.md`、`LOG_USB_INDEPENDENT_REVIEW.md` 和 `final_build_audit/`。最终产物审计核对当前源码/构建输入、官方fromelf重导、嵌入身份、两份模型权重与内存布局。修复版归档为 `releases/H723_four_firmwares_comm_fixed_20261127.zip`，原归档和审计保留。

本轮没有HAL fake/mock、连接板卡、烧录或运动。CAN提交成功不能证明电机收到或执行；PRIMASK/ISR最长时间、总线吞吐、5ms期限、W25持续记录/掉电、USB断连/续传和实板推理仍需实测。基础200Hz快照只保存抽样状态和聚合标志，不是完整CAN事件或完整控制计算记录。

## 修复前历史记录

以下为本轮修复前的已执行记录。其中旧断言数、来源摘要与构建产物对应历史版本；当前验收以以上新证据为准。

已创建独立四目标Keil工程、生产C核心和板级适配。两组各用本组起身/行走模型，auto/manual分别编译。本次通信与启动遵循 [dev控制层替换合同](docs/DEV_CONTROL_REPLACEMENT.md)，独立审查及新构建证据位于 `../outputs/sim2real_h723_review_20261127/dev_control/`；各目标实际结果位于 `build/keil/<target>/build_result.json`。

## 当前已执行证据

| 层级 | 实际执行结果 | 范围 |
|---|---|---|
| 模型导出与ST生成 | 四源与纯推理包装逐元素相同，四ONNX及四份官方ST host输出以真实64行历史通过既有FP32准则；ST最大误差7.15e-7～1.49e-6 | 无MCU实板推理结论 |
| 替换接口 | 第975次Fudan行走替换验证，仅该模型SHA变化，三份来源保持 | 正式初始包仍是四个1000来源 |
| 协议、轴变换和PS2模块 | 5477项主机断言及AC6对象编译，首帧START按dev规则消费；测试包含独立历史CAN所有者用例 | 本次固件不链接历史CAN所有者；当前实际发送由dev两侧任务实现 |
| 数值核心 | 实际Fudan回放环境0前128控制步/512响应步：PACE目标/延迟/力矩与两历史差0；角度max9.54e-7rad、J max1.14e-6；估计器布尔值384项相同 | host C与Python比较；不扩为SCUT/ARM执行 |
| 数值与状态机 | host用例及AC6编译覆盖自动/手动阶段；历史健康模块保留独立回归 | 本次固件不链接历史健康模块 |
| 记录核心 | 32808项断言（大部分是逐页边界检查），生产C＋独立PC文件解析；真实AC6六单元 | 文件后端，无HAL fake，无实板写入/USB结论 |
| Keil完整固件 | 四目标实际UV4/AC6编译链接，全部0错误/0警告；官方fromelf从AXF重导HEX与产物逐字节相同 | 已含真实ST适配及本组两模型，无实板 |

最新数值证据为`../outputs/sim2real_h723_review_20261127/dev_control/numeric_replay_a/numeric_comparison.json`。本次重新构建生产C与FFI，并绑定当前源、头、编译工具、命令日志与DLL SHA。真实128步/512响应步回放中响应力矩、量化和延迟目标、两套历史差值为0，角度与J误差约1e-6；估计器384项布尔值一致。

模型包为`models/export_20261127_d/export_bundle.json`，SHA256 `72166bd404bdb8f652896a91ce049e3eb542b7edf5d62c831acbc125b80c3398`。独立重算161个唯一文件/238个引用均匹配。每份两模型FP32参数598716B，不包含运行库和业务代码。

具体证据位于`build/communication_host/`、`build/communication_arm/`、`build/numeric/`、`build/logging/`、`build/arm_sources/<variant>/`及`firmware/MDK-ARM/`。当前SHA应与各报告核对；源码改变后需要相应重建，不以一次历史通过代替。

## 独立复核和修正

三位agent分别检查控制合同、底层实现和构建集成，并对其他人的实现进行独立复核。本轮证据位于`../outputs/sim2real_h723_review_20261127/`：

- `DEV_BOTTOM_IMPLEMENTATION.md`、`dev_bottom_compile/source_comparison.json`：Motor协议、INS快照旁路、13个PS2低层函数、FDCAN3初始化和两侧发送任务的来源比较。
- `DEV_CONTROL_BUILD_INTEGRATION.md`：唯一初始化入口、六任务、两模型选择和身份资产。
- `DEV_CONTROL_LINKED_VERIFICATION.json`：当前四目标AXF、HEX、map和嵌入身份。
- `dev_control/independent_final_review.json`：独立核对当前全量源码、构建输入、模型参数、内存和最终产物。

日志store、USB和队列放入AXI；两个AI arena各1536B。六个静态任务合计24KiB任务存储，INS、左右发送、遥控、控制、日志独立调度。实际Flash和各RAM区域用量以本次四个map为准，实板运行时间和高水位单独验证。

工程采用明确ARMASM选项、每目标显式组选择、H723真实DP-FPU链接属性及精确AXI段选择；业务C保留SP/full FP语义。四目标分别只有本组两个模型及唯一身份资产。

最终产物见`build/keil/<target>/`的HEX、AXF、map、`build_result.json`和SHA侧车。本轮四目标各保存165条构建输入身份，编译日志全部0错误/0警告。`DEV_CONTROL_LINKED_VERIFICATION.json`记录真实HEX重导及嵌入manifest/几何逐字节核验；独立复核另查当前全部源码、模型权重和两块arena。资产绑定已验证的AI manifest；链接结果存于侧车，嵌入资产的`final_link=false`表示链接前的资产生成状态。

GPIO/PWM/FDCAN3/BMI088业务初始化沿用dev；INS完成原准备条件后，左右各自使能三轴十次，每条间隔1ms。START开启运行策略，暂停执行DM五零参数和LK零转矩；按键模式请求锁存至策略周期。LK完整16位反馈组合和2.42Nm配置在源码比较单列，其他设备交互复用参考函数。

## 保留的外部依赖

1. 已使用用户提供的签名安装器实际安装ST Edge AI Core4.1.0-20732 / STM32CubeAI12.1.0-RC9，四网络analyze/host validate/generate全部退出0，产物位于`models/st_build_20261127_c`。官方H7 MDK库为AC5.06u7生成，工程以AC6真实编译链接验证兼容性；每网络activation1536B、每固件两块独立arena共3072B。
2. 官方H7 DFP4.1.3已实际安装至`R:/Keil_v5/ARM/PACK/Keil/STM32H7xx_DFP/4.1.3`，381个归档文件逐一匹配。H723VG条目提供真实`STM32H72x-73x_1024.FLM`，片内1MiB。来源见`ST_GENERATED_REVIEW.md`、`st_installation_provenance_20261127.json`和`KEIL_DFP_INSTALLATION_AUDIT.json`；调试探针未连接。
3. `h723_hardware.c`使用旧Sim2Real轴软件参考sign=1、zero=0、scale=1，INS到模型base为(y,-x,z)。真实MSVC配置探针及AC6编译已通过，验证状态false保留为元数据。原BMI088偏置只由原驱动处理一次。
4. 实板网络数值、5ms WCET、CAN新鲜率/实际命令模式、W25吞吐/掉电、USB续传和整车行为均未验收。当前PACE的外部转矩能力、真实限流对应力矩也未由本次软件工作证明。

本轮执行源码、主机数值和真实Keil构建检查；没有连接或烧录板卡。原sim2sim和训练来源保持原样。
