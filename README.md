# Wheel Leg Sim2Real — STM32H723

本仓库保存轮腿机器人 STM32H723 部署工程：复旦方式与华工方式，各自提供自动切换、遥控手动切换，共四个 Keil 目标。每份固件包含起身、行走两个网络。工程保留当前训练合同、执行器路径、传感器观测、遥控通信及 W25Q64JV 日志实现。

## 打开工程

工程文件：`sim2real_h723/firmware/MDK-ARM/sim2real_h723.uvprojx`。

需要 Keil MDK、Arm Compiler 6.24 及 STM32H7xx DFP 4.1.3。当前生成的网络 C、权重、ST H7 运行库和头文件均已包含，直接编译不需要安装整个 ST Edge AI 工具。第三方文件保留各自许可证。

四个目标为 `fudan_auto`、`fudan_manual`、`scut_auto`、`scut_manual`。

ST-Link 烧录算法为 `STM32H72x-73x_1024`：片内 Flash 起始 `0x08000000`、大小 `0x00100000`；RAM for Algorithm 起始 `0x20000000`、大小 `0x00008000`。

## 命令行构建

在仓库根目录执行，Python 需要 3.10 或更新版本，KeilRoot 使用实际 Keil 安装目录：

```powershell
python sim2real_h723/tools/prepare_firmware_assets.py --ai-manifest sim2real_h723/models/st_build_20261127_c/ai_manifest.json
& sim2real_h723/tools/build_keil.ps1 -KeilRoot R:/Keil_v5 -Target all -PythonExe (Get-Command python).Source
```

第一条命令根据发布副本的模型清单生成对应固件身份资产。模型摘要、生成 C、网络合同、传感器几何和源码身份仍由原工具严格检查。发布清单使用仓库相对路径；原始训练 checkpoint、外部仿真环境和原工具安装路径仅作为历史来源记录，并未上传。

Python 工具依赖见 `sim2real_h723/requirements.txt`；USB 日志客户端另需 `pyserial`。只编译当前 Keil 工程不需要 PyTorch。`export_bundle.py`、`build_ai.py` 及数值研究工具还依赖原训练工作区，用于模型重新导出和开发验证；本仓库的当前模型构建使用上述两个命令。

## 控制与日志

上电初始化和电机使能沿用 `rm_test` 的 dev 参考实现。START 启动、暂停策略。手动版使用 △ 请求起身、○ 请求行走。方向键按住给出前后或转向命令，松开归零。自动版使用 IMU 与编码器构建的传感器切换逻辑。

复旦方式通过虚拟关节执行器代理及 Jacobian 转置生成实际轴转矩；华工方式使用实际电机坐标的 MIT 位置和轮速控制。两种路径的详细合同见 `sim2real_h723/INTERFACES.md` 与 `sim2real_h723/docs/DEV_CONTROL_REPLACEMENT.md`。

Flash 日志准备完成后，START 开启策略时记录遥控与六轴编码器快照，暂停后收尾。日志导出使用板载 USB CDC，协议与首次格式化说明见 `sim2real_h723/tools/LOG_FORMAT.md`。首次格式化会清空整个日志分区。

## 性能与验证边界

当前配置为策略 50 Hz、控制计算 200 Hz。两网络一次合计 161,647 次 ST 运算计数，400 MHz 下计算规模有希望满足 50 Hz；当前应用 `-O0`、ICache 关闭，且首个控制子周期需要在 5 ms 内完成。实板推理耗时及持续运行频率尚未测量。细节见 `sim2real_h723/docs/PERFORMANCE_ESTIMATE_20261127.md`。

发布工作保留网络、控制和通信算法。此次没有添加测速固件接口，也没有自动执行硬件擦除、烧录或运动。

## 仓库内容

包含部署源码、Keil 工程、板级依赖、当前四个生成网络、必要 ST 运行库、传感器几何、工具、文档及软件验证输入。训练代码、训练 checkpoint、原始 PACE 采集、完整工具安装器、Python 环境和历史模型未上传。

