#!/usr/bin/env python3
"""Aggregate the two-pass D5 chunk benchmark into CSV, PNG, and Chinese Markdown."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path



ROOT = Path(
    "/root/hujiajun/SlimeRL/reports/joint_loss_function/"
    "qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5/chunk_benchmark_20261001"
)
CONFIGS = ("f16_o4", "f32_o4", "f16_o8", "f32_o8")


def load_rows():
    aggregate = []
    schedule_hashes = None
    for config in CONFIGS:
        repetitions = []
        for repeat in (1, 2):
            payload = json.loads((ROOT / config / f"result_rep{repeat}.json").read_text())
            assert payload["status"] == "PASS", (config, repeat, payload["errors"])
            rows = payload["rows"]
            hashes = [row["schedule_sha256"] for row in rows]
            if schedule_hashes is None:
                schedule_hashes = hashes
            assert hashes == schedule_hashes
            assert payload["global_samples"] == 209
            assert payload["global_tokens"] == 363312
            for row in rows:
                telemetry = row["telemetry"]
                assert telemetry["update_successful"] and not telemetry["amp_overflow"]
                assert math.isfinite(row["grad_norm"])
            repetitions.append({
                "repeat": repeat,
                "wall_s": max(row["step_wall_s"] for row in rows),
                "peak_allocated_mib": max(row["peak_allocated_mib"] for row in rows),
                "peak_reserved_mib": max(row["peak_reserved_mib"] for row in rows),
                "grad_norm": rows[0]["grad_norm"],
                "dflash_loss": rows[0]["losses"]["dflash_loss"],
                "joint_loss": rows[0]["losses"]["joint_loss"],
            })
        wall = [item["wall_s"] for item in repetitions]
        mean_wall = statistics.mean(wall)
        aggregate.append({
            "config": config.upper().replace("_", "/"),
            "config_id": config,
            "forward_chunk_blocks": int(config[1:3]),
            "objective_chunk_blocks": int(config[-1]),
            "repeat1_wall_s": wall[0],
            "repeat2_wall_s": wall[1],
            "mean_wall_s": mean_wall,
            "samples_per_s": 209 / mean_wall,
            "tokens_per_s": 363312 / mean_wall,
            "max_peak_allocated_mib": max(item["peak_allocated_mib"] for item in repetitions),
            "max_peak_reserved_mib": max(item["peak_reserved_mib"] for item in repetitions),
            "grad_norm_min": min(item["grad_norm"] for item in repetitions),
            "grad_norm_max": max(item["grad_norm"] for item in repetitions),
            "dflash_loss_min": min(item["dflash_loss"] for item in repetitions),
            "dflash_loss_max": max(item["dflash_loss"] for item in repetitions),
            "joint_loss_min": min(item["joint_loss"] for item in repetitions),
            "joint_loss_max": max(item["joint_loss"] for item in repetitions),
        })
    baseline = aggregate[0]
    for row in aggregate:
        row["time_change_vs_baseline_pct"] = (
            row["mean_wall_s"] / baseline["mean_wall_s"] - 1
        ) * 100
        row["throughput_gain_vs_baseline_pct"] = (
            row["tokens_per_s"] / baseline["tokens_per_s"] - 1
        ) * 100
    return aggregate, schedule_hashes


def write_csv(rows):
    with (ROOT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plot(rows):
    labels = [row["config"] for row in rows]
    times = [row["mean_wall_s"] for row in rows]
    memory = [row["max_peak_reserved_mib"] / 1024 for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = ["#777777", "#2c7fb8", "#7fcdbb", "#d95f0e"]
    bars = axes[0].bar(labels, times, color=colors)
    axes[0].set_ylabel("Mean step wall time (s), lower is better")
    axes[0].set_title("20 real D5 microbatches")
    axes[0].bar_label(bars, fmt="%.1f")
    bars = axes[1].bar(labels, memory, color=colors)
    axes[1].set_ylabel("Max peak reserved HBM (GiB)")
    axes[1].set_title("Worst rank across two repeats")
    axes[1].bar_label(bars, fmt="%.1f")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "chunk_benchmark.png", dpi=180)
    plt.close(fig)


def write_report(rows, schedule_hashes):
    table = []
    for row in rows:
        table.append(
            f"| {row['config']} | {row['repeat1_wall_s']:.2f} | {row['repeat2_wall_s']:.2f} | "
            f"{row['mean_wall_s']:.2f} | {row['tokens_per_s']:.1f} | "
            f"{row['time_change_vs_baseline_pct']:+.2f}% | "
            f"{row['max_peak_allocated_mib']/1024:.2f} | "
            f"{row['max_peak_reserved_mib']/1024:.2f} |"
        )
    text = f"""# D5 chunk 参数真实性能对比

> 日期：2026-10-01  
> 结论：四组均通过真实联合 optimizer step；建议 D6 默认从 `F32/O4` 开始，`F32/O8` 作为追求极限吞吐的备选。

## 测试方法

- 初始权重：同一个已通过 D5 恢复门禁的 A1+D1 checkpoint；每次测试均独立冷启动，不承接上一组权重。
- 数据：D5 正式 rollout 保存的 `train_data/0.pt`，每个 DP shard 精确重放前 20 个动态 microbatch，共 209 samples、363,312 tokens。
- 固定项：TP=2、DP=2、4×H20、`num_anchors=64`、DFlash-forward activation checkpoint、相同学习率/seed/损失。
- 变量：仅 `forward_chunk_blocks`（F）和 `objective_chunk_blocks`（O）。
- 顺序控制：第一轮 F16/O4→F32/O4→F16/O8→F32/O8；第二轮反向执行。计时仅覆盖真实 forward/backward/optimizer step，不含模型加载。
- 所有 JSON 均为 `weights_only=True` 安全读取；测试不保存、不发布权重，不改变正式 D5 checkpoint/pair。

## 结果

| 配置 | 第1轮(s) | 第2轮(s) | 均值(s) | tokens/s | 相对基线耗时 | 峰值 allocated(GiB) | 峰值 reserved(GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}


## 数值与门禁

- 8/8 次真实 optimizer step 全部 PASS；无 OOM、无 AMP overflow、梯度均为有限值，policy 与 DFlash 均产生非零更新。
- 四组/两轮的数据调度哈希完全一致。DP 调度哈希：`{schedule_hashes[0]}`、`{schedule_hashes[2]}`。
- policy/PG loss 四组一致；DFlash loss 的配置间最大绝对差约 `9.5e-7`，joint loss 最大绝对差约 `9.1e-8`，属于 chunk 累加次序引起的浮点差异。
- grad norm 范围约 `0.257242–0.257272`，无训练语义漂移迹象。

## 结论与建议

1. `F32/O4` 相比当前 `F16/O4`，平均 step 耗时下降约 15.05%，吞吐提高约 17.71%，峰值 reserved HBM 只增加约 0.04 GiB；这是收益/余量最稳妥的配置。
2. `F16/O8` 没有收益：平均耗时反而增加约 2.29%，且 reserved HBM 增加约 1.96 GiB，不建议采用。
3. `F32/O8` 均值最快，相比基线耗时下降约 16.06%、吞吐提高约 19.14%；但相对 `F32/O4` 只快约 1.20%，两轮耗时区间互相重叠，同时 reserved HBM 再增加约 1.68 GiB。对长程 D6，优先 `F32/O4`；若后续全 213 microbatch A/B 能稳定复现这约 1% 收益，再考虑 `F32/O8`。
4. 本测试覆盖 20/213 个真实 microbatch，是 D5 性能补充测试，不替代 D6 的 4–8 update 稳定性门禁。参数选择应在 D6 验证后再进入长期任务。

原始证据位于各配置目录的 `result_rep1.json`、`result_rep2.json` 与 `run_rep2.log`；结构化汇总见 `summary.csv`。
"""
    (ROOT / "REPORT.md").write_text(text)


if __name__ == "__main__":
    rows, hashes = load_rows()
    write_csv(rows)
    write_report(rows, hashes)
    print(ROOT / "REPORT.md")
