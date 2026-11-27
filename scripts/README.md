# 发布副本的模型清单重定位

仓库中的当前模型清单已使用 `sim2real_h723/...` 相对于仓库根目录的路径；正常编译无需执行本工具。

维护者从原工作区复制新的部署模型后，可以使用 Python 3.10 或更新版本执行：

```powershell
python scripts/relocate_model_metadata.py --source-project E:/wheel_leg_rl-main/sim2real_h723 --report outputs/model_metadata_relocation.json
```

工具只调整发布副本当前模型身份 JSON 中可访问依赖的路径、大小和摘要，保留摘要依赖顺序，并拒绝循环依赖、缺失当前依赖和文件身份不符。固件源码、网络 C/H/ONNX、运行库和真实验证数据保持原始字节。原始执行命令与未发布的训练检查点、工具安装和仿真来源路径仍为历史记录，不代表这些文件随仓库提供。

重定位后，按项目说明重新生成 Keil 工程与固件身份资产，再执行编译。`--report` 保存每个变更清单的前后 SHA256，以及没有重新验证的历史来源引用。
