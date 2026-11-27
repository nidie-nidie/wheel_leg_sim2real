# 历史训练来源

`deployment_models.json` 使用仓库根目录相对路径，索引四份已经部署的第1000次检查点与对应历史来源。权重位于 `../checkpoints/frozen_20261127/<family>/<task>/`，保留原检查点文件名，sidecar 的 `file`、字节大小和 SHA256 与实际权重相同。

每组子目录包含原训练配置、原身份清单或运行 manifest、原 checkpoint sidecar、实际启动进程记录和原完成记录。SCUT 起身保存原 `failure.json` 和独立 `source_evidence.json`：1000次更新完成，原跨设备导出门槛没有通过，同设备导出核验由独立后处理完成。所有原始 JSON 按字节复制，保留原 E盘/R盘路径与 SHA256；这些历史绝对路径只用于来源追溯。

当前发布训练代码包含独立路径和环境配置适配。新准备过程应重新计算当前代码、输入和依赖身份。这里的历史配置与原预检报告不能作为新环境已通过训练资格验证的依据。

`HISTORICAL_SOURCE_AUDIT.md` 与 `historical_source_audit.json` 保存发布前对原工作区的只读来源核验。四份 checkpoint/config/identity 均与部署引用吻合；SCUT 起身的记录范围内文件全部吻合，旧行走和 Fudan 起身的当前文件差异已列明。原具体运行目录没有封存完整 Python 源码字节，因此文件摘要不能还原已经改变的历史实现。

没有可证实的历史训练 Git commit。新的 `training` 分支提交表示本次发布快照，四份 `training_identity_sha256` 表示原训练记录中的文件集合身份。
