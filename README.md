# SlimeRL：LW10 联合训练（损失分块32）

这是 pod 上已运行的 **Qwen3-8B + 官方 DFlash-b16、A0/D0 起步、异步 staleness=1、后台校验、objective/forward chunk=32** 实验的交付副本。用于代码审阅和同配置复现。主入口只有 `scripts/run.sh`；保留上游目录中的历史示例不代表推荐启动命令。

## 快速开始

参考机器为 Ubuntu 24.04、x86_64、8×NVIDIA L20X（每卡约140 GiB）、驱动580.105.08。训练占4卡（TP2/DP2），rollout占4卡。容器 `/dev/shm` 至少256 GiB，宿主内存需容纳128 GiB Ray object store及模型/检查点；原机器约2 TiB内存。其他GPU/驱动组合尚未做完整端到端验证。

```bash
cd /path/to/SlimeRL
# 1. 用有仓库权限的GitHub账号登录gh，下载完整环境Release。
bash scripts/download_runtime.sh
# 也可以同架构机器直接复制已验证环境：
# bash scripts/import_runtime.sh /path/to/original/SlimeRL
# 或解压提供者导出的 runtime.tar.gz，然后修复搬迁路径：
# tar -xzf /path/to/runtime.tar.gz -C .
# python3 scripts/relocate_runtime.py --from-root "$(cat local/exported-runtime-root.txt)"

# 2. 准备官方初始权重与固定数据视图。
python3 scripts/copy_assets.py /path/to/original/SlimeRL
# 没有原目录时，可从固定revision下载并按SHA-256核验：
# source activate.sh
# mkdir -p "$TMPDIR"
# python scripts/download_assets.py --models --data

# 3. 先做检查，不启动Ray，不分配GPU。
bash scripts/run.sh check
python3 scripts/validate_bundle.py
source activate.sh
mkdir -p "$TMPDIR"
python scripts/preflight.py --imports --hash-assets

# 4. 在空闲8卡机器上后台启动。复现完整512步，可能耗时数天。
mkdir -p logs
nohup bash scripts/run.sh start > logs/launcher.log 2>&1 < /dev/null &
tail -f logs/launcher.log
```

目标 pod 上 `/root/hujiajun/SlimeRL_Github` 会预置独立环境与官方模型/数据；在该目录无需重复执行导入。**本次整理不启动新训练**；当前 Frozen 仍在运行，启动器会拒绝占用已有 Ray/GPU。

## 交付目录

| 路径 | 内容 |
|---|---|
| `worktrees/slime-lw10/` | 实际实验Slime工作副本，含联合损失、异步、后台提交、恢复与测试 |
| `worktrees/Megatron-LM-slime/` | 实际Megatron代码 |
| `worktrees/sglang-v0.5.18/` | 实际SGLang工作树 |
| `worktrees/{TransformerEngine,apex,torch_memory_saver}-sglang0518/` | 本地CUDA扩展对应源码 |
| `upstream/SpecForge/` | 草稿模型实现与原采样/损失参考 |
| `upstream/verl-dapo-reproduction/` | 使用的官方DAPO奖励解析器 |
| `environment/` | 293个Python包版本、系统清单、容器示例与环境交付说明 |
| `provenance/` | 原启动参数、核心文件哈希、上游commit与修改补丁、模型revision/哈希 |
| `docs/` | 代码导览、实验配置、损失公式、运行与恢复说明 |
| `.venv-rl-sglang0518-cu130/`, `.runtime/` | 独立二进制环境；存在于pod交付目录，Git忽略 |
| `checkpoints/`, `data/` | 官方输入资产；存在于pod交付目录，Git忽略 |

源码可直接审阅；环境二进制/模型不提交到普通Git历史。完整环境提供于GitHub Release `runtime-cu130-py312-20261213`（分卷附件，校验和随附）；也可通过 `scripts/export_runtime.sh`、`scripts/copy_assets.py` 或固定revision下载交付。`requirements-observed.txt` 是环境清单，**不是**保证能够单条 `pip install` 重建的锁文件；环境包含本地编译、修改过的扩展，优先使用完整环境快照。

## 默认实验

- Actor：`Qwen/Qwen3-8B`；Drafter：`z-lab/Qwen3-8B-DFlash-b16`，完整5层训练。
- 每轮256题×8轨迹=2048；最大回答8192 tokens；GBS2048。
- Actor LR `1e-6`；Drafter LR `1.5e-4`；固定学习率；LW10。
- 每条回答最多64 anchors；forward/objective分块均32；位置权重γ=7。
- staleness=1，首次填充为0；下一批预取1；最多1个后台待校验提交。
- 从官方 A0/D0 fresh起步，512次更新。恢复使用本副本自己的 `committed` 指针。
- 训练种子42、题目打乱3407、生成采样271828。全部CLI见 `bash scripts/run.sh check`。

细节见 [代码与损失函数](docs/CODE_GUIDE.md)、[运行说明](docs/RUNNING.md)、[环境说明](environment/README.md) 和 [验证记录](docs/VALIDATION.md)。

## 来源与许可

各vendored目录保留上游LICENSE/NOTICE；本仓库根LICENSE沿用Slime Apache-2.0。各第三方组件遵循自身许可。模型和数据的许可随下载资产保留。源码来自pod的工作副本，而不是仅凭上游commit重新拉取：原实验的本地修改随包保留。源码中的历史实验名不表示当前启动方式。
