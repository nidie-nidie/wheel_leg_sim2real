# H723 双策略部署工程

此文保存原开发工作区的说明与历史构建记录。GitHub 发布版的文件范围、依赖安装和独立构建步骤见[仓库根目录说明](../README.md)。发布版保留当前部署网络与必要运行库；完整 ST 安装环境、开发虚拟环境、原训练工程和历史交付压缩包未随仓库提供。

目标板：达妙DM-MC02 / STM32H723VGT6。最终使用Keil μVision + Arm Compiler 6构建和烧录。原训练、sim2sim与参考dev工程保持原样，本目录独立管理部署。

当前控制合同：[dev 控制层替换](docs/DEV_CONTROL_REPLACEMENT.md)。沿用 dev 上电自动使能与 START 启动/暂停，策略输出替换原控制算法。四个目标的本次构建证据以 `build/keil/<target>/build_result.json` 为准。ST主机验证使用各自封存的64条真实历史，最大输出绝对误差为7.15e-7～1.49e-6；实板测试单独记录。

当前修复交付为 `releases/H723_four_firmwares_comm_fixed_20261127.zip`，包含四份HEX、Keil工程、各组两模型、源码与复核证据。修复内容及本次验证见 [实施记录](IMPLEMENTATION_REPORT.md)；原交付包保留。

## 四个目标

| Keil target | 本固件模型 | 切换 | 电机输出 |
|---|---|---|---|
| fudan_auto | Fudan起身+行走 | IMU/编码器估计门控 | 虚拟PACE代理→Jᵀ→DM MIT转矩/LK A1 |
| fudan_manual | 同上 | △起身、○行走 | 同上 |
| scut_auto | SCUT起身+行走 | IMU/编码器估计门控 | DM MIT位置20/0.6、LK A2速度 |
| scut_manual | 同上 | △起身、○行走 | 同上 |

每份只含两个模型。START 启动/暂停策略，方向键按住前后±0.35m/s、转向±0.5rad/s，松开归零。自动版按传感器逻辑切换；手动版△请求起身、○请求行走。

Actor输入包含五帧IMU、编码器、指令和前一步目标，行走包含原CENet；没有Critic、真值高度、接触力或世界模型入口。自动门控的高度/速度由平地双轮无滑动假设估计，其实机准确性仍需验证。原四模型使用真值门控的仿真结果不替代该验证。

## 工程入口与文件

- `firmware/MDK-ARM/sim2real_h723.uvprojx`：Keil四目标。
- `ARCHITECTURE.md`、`INTERFACES.md`：架构与接口依据。
- `firmware/App/h723_app.c`：START、策略推理、控制发布与记录集成。
- `firmware/App/h723_board.c`：dev 底层函数、左右发送任务与传感器快照。
- `firmware/App/h723_hardware.c`：既有软件参考坐标与来源身份，实测状态独立保存。
- `models/export_20261127_d/export_bundle.json`：四份正式初始模型来源和ONNX。
- `firmware/generated-assets/`：四目标manifest和INCBIN；改变代码、配置或模型后重新生成。
- `tools/LOG_FORMAT.md`：Flash、USB帧、掉电与PC解析格式。
- `IMPLEMENTATION_REPORT.md`：本次证据、复核和剩余项。

## Keil 构建

在工作区根目录执行。当前本机Keil位于`R:/Keil_v5`，Python位于本项目`.venv`。命令行和μVision使用同一份工程。

1. 本机已使用用户提供的官方签名安装器安装ST Edge AI Core4.1.0-20732，STM32CubeAI12.1.0-RC9。完整安装位于`toolchain/STEdgeAI/4.1`；配套头文件和MDK/STM32H7运行库来自同一次安装。实际H7库由官方Arm Compiler5构建，最终兼容性通过本工程Arm Compiler6真实链接检查。保留安装器、许可证、命令日志和摘要。
2. 对实际工具执行以下生成命令，其中三个工具参数填写真实文件路径：

```powershell
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/build_ai.py `
  --bundle sim2real_h723/models/export_20261127_d/export_bundle.json `
  --output sim2real_h723/models/st_build_next `
  --stedgeai sim2real_h723/toolchain/STEdgeAI/4.1/Utilities/windows/stedgeai.exe `
  --runtime-library sim2real_h723/toolchain/STEdgeAI/4.1/Middlewares/ST/AI/Lib/MDK/STM32H7/NetworkRuntime1210_CM7_Keil.lib `
  --runtime-include sim2real_h723/toolchain/STEdgeAI/4.1/Middlewares/ST/AI/Inc
```

生成器实际执行analyze、host validate和generate，并比较封存的真实历史。输出目录必须全新。当前已经成功生成的目录为`models/st_build_20261127_c`；每个网络的真实activation为1536B，两网络分别使用独立内存。

3. 生成与所选模型包匹配的身份资产，再构建：

```powershell
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/prepare_firmware_assets.py `
  --ai-manifest sim2real_h723/models/st_build_20261127_c/ai_manifest.json
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/prepare_firmware_assets.py --check `
  --ai-manifest sim2real_h723/models/st_build_20261127_c/ai_manifest.json
& sim2real_h723/tools/build_keil.ps1 -KeilRoot R:/Keil_v5 -Target all `
  -PythonExe E:/wheel_leg_rl-main/sim2real_h723/.venv/Scripts/python.exe `
  -AiManifest E:/wheel_leg_rl-main/sim2real_h723/models/st_build_20261127_c/ai_manifest.json
```

替换包时给`prepare_firmware_assets.py --bundle <新export_bundle.json所在目录> --ai-manifest <该包的新ST清单>`，并给构建器相同清单。构建器根据AI manifest绑定的实际包再次核对，拒绝旧权重/新manifest混用、过期资产及来源变化。嵌入manifest的`final_link=false`是链接前资产状态，最终成功状态及AXF/HEX SHA由构建侧车文件声明。

4. 使用Keil打开工程，选择所需target。最终检查本目标AXF、HEX、map、模型身份、Flash/RAM、任务栈水位和实板推理期限后再执行用户安排的烧录。构建脚本不下载程序、不擦除板上数据、不使能电机。

四目标使用C11、FP32 hard float、`-ffp-mode=full -ffp-contract=off`；链接器使用H723实际DP-FPU CPU属性以兼容官方运行库，业务C仍编译为SP指令。ARMASM启动/资产使用明确的ARMASM模式，每目标显式选择自己的模型组和唯一身份资产。片内Flash为1MiB，W25专用于日志。内存用量以本次各目标map为准，两块AI arena各1536B。

官方Keil H7设备包已下载归档至`toolchain/packages/Keil.STM32H7xx_DFP.4.1.3.pack`并安装至`R:/Keil_v5/ARM/PACK/Keil/STM32H7xx_DFP/4.1.3`，381个包文件的摘要均与归档一致。STM32H723对应片内算法为`STM32H72x-73x_1024.FLM`。实际调试连接和烧录未测试。

## 硬件配置和控制核对

`h723_hardware.h/.c`保存每轴方向、协议零点、尺度/坐标基准及IMU到模型的旋转。轴配置沿用旧Sim2Real软件参考sign=1、zero=0、scale=1；物理测量状态保留false元数据。原INS输出先转为当前模型base，观测层再恢复控制坐标；BMI088偏置处理只执行原驱动已有的一次。

四腿实际顺序`jIO,jIJ,jAG,jAB`，CAN命令ID依次2、1、3、6；双轮0x144/0x145。两模型观测都转换为虚拟腿`jIO,jOP,jAG,jGH`。SensorFrame保留机构base IMU及native轮方向，观测层单独Rz90°及右轮取负。实际轴名重排不能代替传动和零点变换。

Fudan在映射后执行一次来源18/2.42Nm命令限制；SCUT沿用真实内部环及原驱动设置，不假称FF限制能约束内部PD输出。±54Nm只作DM协议编码范围。用户现有限流约0.5不由本固件覆盖，单位/寄存器仍未核验。没有新增正常动作裁剪、轮速上限、滤波或变化率限制。

已知源PACE是provisional。SCUT实机使用真实电机响应；Fudan虚拟代理属于控制器，现有数据没有验证其后实际外部转矩响应。LK ARX系数不是已识别的内部PID。

左右任务沿用 dev 的三轴依次发送、每条间隔1ms；上电INS.ins_flag后，每个电机使能十次。START暂停时DM五参数全部为零，LK发送A1零转矩。HAL FIFO提交串行化，接收校验成功状态、帧格式和反馈身份后才更新。初始化、提交拒绝和接收异常分项诊断。MIT位置与LK A2目标保留来源协议饱和并只编码一次；其他无效输入明确拒绝。LK两处16位字段组合及训练2.42Nm数值适配单独核对。

相关GPIO与PWM初始化沿用dev，板级保留400MHz和W25引脚配置。构建工作不连接或操作实物。

## checkpoint 替换

复制`models/sources.json`生成自己的来源文件，更新其中待替换模型及其对应训练合同，保持另一模型来源不变；原冻结输入不要覆盖。运行：

```powershell
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/export_bundle.py `
  --sources <新的sources.json> --output <全新模型目录> `
  --previous sim2real_h723/models/export_20261127_d/export_bundle.json
```

导出器检查组别、任务、历史、观测/动作坐标、控制路径、参考和来源身份。随后必须重新ST生成、资产生成、Keil构建该组auto/manual两份，确认另一检查点SHA未变。MCU不直接读取`.pt`，替换模型需要重新烧录所选固件。已有真实第975次Fudan行走替换实验只用于接口验证，正式初始包仍为第1000次来源。

## 板载记录与PC读取

日志分区已格式化、策略暂停时后台自动预备新会话；START开启后200Hz记录遥控和六轴编码器快照，暂停后收尾。快速再次START时，等待暂停许可的目录提交保留状态，后续暂停继续封存；未预备会话期间记录未启动。满盘/队列溢出停止接收后续记录并报告丢失，保留有效前缀；记录器不改变START或通信。基础快照不代表每条CAN事件已记录。Flash初始化/探测失败时USB INFO仍返回错误，其他存储操作返回未就绪。编程、回读、USB和掉电吞吐仍需实板验收。

首次使用或明确要清空历史时，PC格式化命令需显式确认；该命令擦除日志分区，不是常规读取步骤。以下COM号使用占位符，实际执行前选择板子的端口和该固件manifest：

```powershell
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/log_client.py `
  --port <实际COM号> --format --confirm ERASELOG `
  --manifest sim2real_h723/firmware/generated-assets/fudan_auto/manifest.json `
  --output <格式化结果.json>
```

读取和续传：

```powershell
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/log_client.py --port <实际COM号> --list
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/log_client.py `
  --port <实际COM号> --session <列表中的session_id> --output <原始会话.bin>
& sim2real_h723/.venv/Scripts/python.exe sim2real_h723/tools/log_decode.py `
  <原始会话.bin> --session-metadata <原始会话.bin.download.json> --output <派生结果.json>
```

PC保留原始字节，逐块CRC及整会话SHA核对后写complete；采样序号/时间或页CRC不符时保留partial。读取协议没有使能/切换指令。分区格式化及全会话SHA超时是可配置软件期限，未当作实测耗时。
