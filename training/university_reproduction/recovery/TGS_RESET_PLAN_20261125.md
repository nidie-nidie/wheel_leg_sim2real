# 华工起身 TGS 和逐环境闭链恢复实施计划

按 `writing-plans` 流程实施。文档、独立复核、代码、独立复核、真实验证依次执行。

- [ ] 更新起身架构与接口，独立 agent 复核 `TGS_RESET_DESIGN_20261125.md`。
- [ ] `common/backend.py` 增加显式可选物理合同和逐子步隔离入口，原默认保持；新 `common/physics_contract.py` 提供严格求解器回读。
- [ ] `recovery/prepare.py`、`backend.py`、`environment.py`、`worker.py` 冻结华工新合同和任务版本，输出学习有效位、隔离与回合恢复证据。
- [ ] 新 `recovery/guarded_ppo.py` 使用真实 RSL storage 实现有效样本过滤、GAE 截断及有效样本归一化，原 PPO 优化公式不复制。
- [ ] 更新 `recovery/verification.py` 和 `run.py` 的恢复/预检证据，保留严格物理检查；增加独立真实诊断入口。
- [ ] 独立 agent 复核修改后的代码和文档；修正具体问题。
- [ ] CPU 生产实现检查；本机无其他 Isaac 进程后进行真实隔离验证及 TGS 新预检/8192 容量验证。
- [ ] 将报告、配置、日志和检查点存入新的 R 盘目录，记录实际范围与剩余问题。
