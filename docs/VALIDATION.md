# 交付验证

验证日期：北京时间2026-12-13；目录：`/root/hujiajun/SlimeRL_Github`。

| 项目 | 结果 |
|---|---|
| 官方A0分块32启动参数 | PASS；仅路径根目录归一化，其他参数与原实验逐项一致 |
| 任意目录下配置重定位 | PASS；测试独立`SLIMERL_ROOT`，配置无原项目运行路径依赖 |
| 联合损失/Actor损失/异步pipeline/后台校验/恢复/事务核心文件 | PASS；与pod原工作副本逐字节一致，SHA-256见provenance |
| Python/CUDA/venv独立复制与路径修复 | PASS；113处链接/文本入口修复，原目录未修改 |
| 实际训练驱动导入 | PASS；Torch2.13.0+cu130、Slime、Megatron、SGLang、TE、Apex、SpecForge、奖励函数及LW10主驱动可加载 |
| 异步/后台提交/恢复/分块等价CPU测试 | **27 passed**；排除2个Frozen专属参数分支 |
| 忙碌GPU和已有Ray集群启动保护 | **2 passed**；不会触发Ray启动/停止 |
| 官方Actor/Drafter与数据独立复制 | PASS；输入目录为实际副本，非指向原实验的软链接 |
| 官方模型/数据SHA-256 | PASS；按固定来源清单逐文件核验 |
| 运行环境隔离 | PASS；sys.path及已加载共享库均无原项目路径 |
| GitHub重新克隆 | PASS；新克隆通过配置和核心哈希检查，远端提交与pod一致 |
| SGLang源码对照 | PASS；安装包3221个Python文件中，除生成版本文件与被排除的非训练辅助脚本外，实际源码与交付工作树一致 |
| 新路径GPU端到端训练 | **未执行**；当前Frozen仍在运行，本次不占用其GPU或重启Ray |
| Docker示例构建 | 未执行；提供的是环境快照接收示例 |

CPU测试覆盖真实loss实现的分块4/8/16/32对照、packing/有效mask、activation checkpoint开关、参数梯度与AdamW更新、TP2词表分片soft CE一致性，以及后台校验成功/失败、committed推进、pending批次恢复和staleness检查。它不能替代真实8卡长序列GPU实验。

导入检查使用`CUDA_VISIBLE_DEVICES=''`，因此Torch提示“No CUDA runtime is found”是隐藏GPU后的预期探测信息；CUDA_HOME仍指向复制后的toolkit。DeepEP未安装提示不影响本次dense Qwen3-8B配置。保留的`--ref-load`路径在当前KL=0、无reference actor配置下不会被读取；本次没有复制该闲置Megatron参考checkpoint。

完整本机验证原始日志保存在pod `local/cpu-tests.log`、`local/launcher-guard-tests.log`、`local/import-check.log`、`local/assets-validation.json`。Git内提供代码与验证结论，避免把运行日志和主机凭据带入仓库。

源码来自上游工作树，排除了.git、缓存、权重/数据、测试临时产物和一个包含固定mTLS私钥样例的上游网关测试文件。该排除不涉及训练入口。原始依赖文件清单保留来源，排除项见`provenance/upload_scan.json`。
