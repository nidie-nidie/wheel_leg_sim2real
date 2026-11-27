# 华工 V14 Flat DreamWaQ 本车入口

固定上游提交 `1a26356d6f591734d4f6f666f5cead1a6925da67`，直接继承官方环境并导入官方DreamWaQ网络/PPO。四底盘实际轴 `jIO,jIJ,jAG,jAB` 接收位置目标，两轮接收速度目标；本目录不加载PACE或Jᵀ控制。

在仓库根目录使用PowerShell执行，输出目录每次采用新名称。

```powershell
& wheelleg_dreamwaq/.venv/Scripts/python.exe -m university_reproduction.scut.verify
& wheelleg_dreamwaq/.venv/Scripts/python.exe -m university_reproduction.scut.run --prepare --output university_reproduction/scut/outputs/prepare_01
```

准备阶段检查官方来源、算法摘要、完整8份站立姿态、资产和适配源码摘要，不初始化Isaac或优化器。已展开的 `source/agent_rl` 来自同一个官方提交。副本资产由根目录 `university_reproduction/assets.py` 管理，保持原USD不变。

根进程确认没有其他Isaac进程后，在本机5070Ti进行真实预检：

```powershell
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
& wheelleg_dreamwaq/.venv/Scripts/python.exe -m university_reproduction.scut.run --verify --output university_reproduction/scut/outputs/verify_01 --num-envs 8 --control-steps 32 --headless --device cuda:0
```

预检运行原网络前向，并使用零动作保持默认关节目标。它保存原始完整关节/刚体状态、link/COM/髋轴中点高度、实际动作轴顺序、闭合误差、最低碰撞高度、奖励和真实终止计数。闭合超过5mm或渗透超过10mm时保存失败证据并终止。尚未进行本车真实初始化、步进和网络前向验收。

`--train --iterations <正整数> --preflight <正式报告.json>` 仅在正式报告与当前source/asset/全部implementation身份一致，且物理、网络接口、task frame和reset distribution四项均已验收时构造官方runner及优化器。本轮没有该正式报告，禁止启动训练。

当前本车root-X左右轴与官方任务Y左右/X前进定义不同，CAD root与髋部相距约1.27m；任务frame及奖励参考点尚未适配。重置改为抽样同一帧的q/root/27body完整配对，围绕来源COM施加原随机量，并按全碰撞几何上抬至1mm净空；预检保存27body实际读回，仍需真实验证。配置保留的上游armature、速度参数属于名义值，不能作为已实测硬件参数。静态准备通过不代表动态、训练或sim2real验收完成。
