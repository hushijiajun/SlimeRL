# 代码导览与联合损失

## 优先阅读

1. `worktrees/slime-lw10/async_s1/config.py` 与 `baseline/argv.json`：完整冻结参数；新副本默认objective chunk=32。
2. `worktrees/slime-lw10/slime/backends/megatron_utils/online_dflash_joint/runtime.py`：anchor采样、teacher特征捕获、DFlash前向、词表并行soft CE和位置权重归一化。
3. `worktrees/slime-lw10/slime/backends/megatron_utils/loss.py`：Actor目标与草稿损失合并。
4. `worktrees/slime-lw10/tools/joint_dflash_lw10_async_s1.py`：训练驱动，A0初始化、训练、发布、校验与恢复；它复用同目录的`joint_dflash_lrx_e0s10000_lw10_long512.py`、`joint_dflash_lrx_e0s10000_long512.py`、`d6_c_joint_updates_lrfix.py`。
5. `worktrees/slime-lw10/async_s1/pipeline.py`：单批预取与staleness检查。
6. `worktrees/slime-lw10/async_s1/background_commit.py`、`recovery.py`：后台验证和只从已提交状态恢复。
7. `worktrees/slime-lw10/slime/backends/megatron_utils/online_dflash_joint/pair_transaction.py`：Actor/Drafter成对发布事务。
8. `worktrees/slime-lw10/async_s1/baseline/project_tools/frozen_official_dapo_l8k_lp.py`：官方DAPO解析加8192/1024/0.5长度惩罚。

## 损失函数

\[
\mathcal L_{joint}=\mathcal L_{actor}+10\,\mathcal L_{draft}
\]

\[
\mathcal L_{draft}=\frac{\sum_{a,i}w_{a,i}\,[-\sum_v p_T(v\mid a,i)\log p_D(v\mid a,i)]}{\max(\sum_{a,i}w_{a,i},1)},\quad
w_{a,i}=m_{a,i}\exp(-(i-1)/7),\quad i=1,\ldots,15.
\]

每个response最多64个anchor，均匀无放回取点。DFlash块长16，offset0是已知anchor，不计预测损失；offset1–15参与有效mask加权。教师为当前Actor分布，softmax温度1，停止梯度。教师在`a+i-1`位置的logits对应目标token `a+i`；避免因果位置偏移。教师隐藏状态、logits与借用的embedding/lm_head不接收草稿CE梯度。归一化在每个packed microbatch内执行，再经过既有训练缩放与梯度累积。

objective chunk=32按32个anchor块分组计算损失，不是每步只用32个anchor，也不改变64-anchor采样上限。forward chunk=32控制草稿前向分组，开启activation checkpoint。分块改变计算组织及浮点求和顺序；数学目标不变，实际训练轨迹仍可能变化。

## 异步与后台校验

当前更新与下一批rollout重叠；两者结束后才发布新权重，避免生成中切换Actor/Drafter对。后台校验与下一轮计算重叠；队列最多1项，下一次提交前等待上一项完成，故内存、磁盘和失败处理有明确边界。

`published_pending_verification`表示在线权重已发布；只有验证成功后`active_pair.json`才指向`committed`。恢复要求Actor/Drafter、optimizer、scheduler、RNG、消费批次游标和持久化pending batch一致。

## 本次整理的改动边界

联合损失、Actor损失、流水线、后台校验、恢复和事务核心文件保持逐字节一致，见`provenance/core_sha256.json`。修改集中在路径定位、默认chunk32、环境迁移、启动前检查和文档。训练CLI经路径归一化后与原A0分块32实验逐项一致。没有把过去A96/A128权重误设成起点。
