# 第三方文件

`sim2real_h723/firmware/board` 中的参考电机、遥控及板级通信实现来自 `120090162/rm_test` 的 dev 分支，参考提交 `55a063a0cbca567c79ca5727e6186cf9ab62a035`。原 MIT 许可证保留在该目录的 `LICENSE`，Copyright (c) 2025 GrassFan_Wang。

STM32 HAL、USB、CMSIS、DSP 及 FreeRTOS 文件保留各自原有版权说明和许可证。

ST Edge AI 4.1.0 生成网络及 H7 运行库使用随附 ST 条款，见 `sim2real_h723/toolchain/STEdgeAI/4.1/LICENSE.txt`、`sim2real_h723/toolchain/STEdgeAI/Licenses/Package_license.txt` 和各网络生成目录的 `LICENSE.txt`。

Keil STM32H7xx DFP 4.1.3 的 PDSC、烧录算法及对应许可证位于 `sim2real_h723/toolchain/packages/Keil.STM32H7xx_DFP.4.1.3`。工具安装器和完整开发环境未包含在仓库中。
