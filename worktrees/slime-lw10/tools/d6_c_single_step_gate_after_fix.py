#!/usr/bin/env python3
"""Run one real D6-C joint optimizer step from D5 without save or publish."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import ray
import torch

from d6_c_joint_updates import validate_runtime_transition
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.misc import Box


ROOT = __import__("slimerl_paths").root_path('')
INPUT = (
    ROOT
    / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/"
    "d6/c/dumps/stage1/train_data/1.pt"
)
OUTPUT = (
    ROOT
    / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/"
    "d6/c/diagnostics/single_step_after_fix_20261002/SINGLE_STEP_GATE.json"
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _frozen_data_refs() -> tuple[list[Box], dict]:
    payload = torch.load(INPUT, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 2 or payload.get("rollout_id") != 1:
        raise RuntimeError("unexpected frozen train-data schema or rollout id")
    samples = payload["samples"]
    layouts = sorted(payload["dp_shards"], key=lambda row: row["data_parallel_rank"])
    if len(samples) != 2048 or [row["data_parallel_rank"] for row in layouts] != [0, 1]:
        raise RuntimeError("single-step gate requires the frozen 2048-sample DP=2 batch")

    by_position = {int(sample["rollout_position"]): sample for sample in samples}
    if sorted(by_position) != list(range(len(samples))):
        raise RuntimeError("frozen rollout positions are not a complete 0..2047 permutation")
    ordered = [by_position[index] for index in range(len(samples))]
    full_lengths = [int(sample["total_lengths"]) for sample in ordered]
    raw_reward = payload["raw_reward"]
    sample_fields = (
        "tokens",
        "response_lengths",
        "rewards",
        "truncated",
        "loss_masks",
        "rollout_ids",
        "rollout_log_probs",
        "source_names",
    )

    refs = []
    shard_summary = []
    for layout in layouts:
        positions = [int(value) for value in layout["partition"]]
        local = [by_position[position] for position in positions]
        shard = {
            key: [sample[key] for sample in local]
            for key in sample_fields
        }
        shard["sample_indices"] = [int(sample["sample_index"]) for sample in local]
        shard["rollout_mask_sums"] = torch.stack(
            [sample["rollout_mask_sums"].reshape(()) for sample in local]
        ).float()
        shard["partition"] = positions
        shard["total_lengths"] = full_lengths
        shard["raw_reward"] = raw_reward
        for key in ("global_batch_sizes", "num_microbatches", "micro_batch_indices"):
            shard[key] = layout[key]
        refs.append(Box(ray.put(shard)))
        shard_summary.append(
            {
                "data_parallel_rank": layout["data_parallel_rank"],
                "samples": len(local),
                "num_microbatches": layout["num_microbatches"],
                "response_tokens": sum(int(sample["response_lengths"]) for sample in local),
            }
        )
    return refs, {"samples": len(samples), "dp_shards": shard_summary}


def _assert_pre_step(rows: list[dict]) -> None:
    if len(rows) != 4:
        raise RuntimeError(f"expected four training ranks, got {len(rows)}")
    for row in rows:
        if set(row["lrs"]["policy"]) != {1e-6}:
            raise RuntimeError(f"policy LR mismatch before step on rank {row['rank']}: {row['lrs']}")
        if set(row["lrs"]["dflash"]) != {1.5e-4}:
            raise RuntimeError(f"DFlash LR mismatch before step on rank {row['rank']}: {row['lrs']}")


def run(args) -> dict:
    # Allocate only the four trainer GPUs. There is deliberately no rollout manager,
    # SGLang engine, checkpoint save, HF export, or publish call in this gate.
    args.rollout_external = True
    args.rollout_global_dataset = None
    args.dump_details = None
    args.save_debug_rollout_data = None
    args.save_debug_train_data = None
    configure_logger()
    placements = create_placement_groups(args)
    init_tracking(args)
    actor = None
    input_sha = _file_sha256(INPUT)
    input_stat = INPUT.stat()
    started = time.perf_counter()
    try:
        actor, critic = create_training_models(args, placements, None)
        if critic is not None:
            raise RuntimeError("single-step gate must not create a critic")
        before = actor.get_joint_runtime_state()
        _assert_pre_step(before)
        refs, input_summary = _frozen_data_refs()
        train_started = time.perf_counter()
        ray.get(actor.async_train(1, refs))
        train_elapsed = time.perf_counter() - train_started
        after = actor.get_joint_runtime_state()
        transition = validate_runtime_transition(before, after, expected_increment=2048)
        errors = []
        for row in after:
            metrics = row["last_train_step_metrics"]
            telemetry = row["last_joint_step_telemetry"]
            losses = metrics["losses"]
            dflash_loss = float(losses.get("dflash_loss", math.nan))
            if not math.isfinite(dflash_loss) or dflash_loss <= 0:
                errors.append(f"rank {row['rank']}: invalid DFlash loss {dflash_loss}")
            for role in ("policy", "dflash"):
                ratio = float(telemetry["updates"][role]["update_to_weight_norm"])
                if not math.isfinite(ratio) or ratio <= 0:
                    errors.append(f"rank {row['rank']}: invalid {role} update ratio {ratio}")
                if role == "policy" and ratio > 1e-4:
                    errors.append(f"rank {row['rank']}: policy update ratio too large {ratio}")
        if _file_sha256(INPUT) != input_sha or INPUT.stat().st_mtime_ns != input_stat.st_mtime_ns:
            errors.append("frozen train-data input changed during the gate")
        result = {
            "schema_version": 1,
            "status": "PASS" if not errors else "FAIL",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "train_elapsed_seconds": train_elapsed,
            "source_checkpoint": str(args.load),
            "source_rollout_id": 1,
            "frozen_input": str(INPUT),
            "frozen_input_sha256": input_sha,
            "input_summary": input_summary,
            "no_rollout_manager": True,
            "no_save_export_or_publish": True,
            "transition": transition,
            "errors": errors,
        }
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        if errors:
            raise RuntimeError("single-step gate failed: " + "; ".join(errors))
        return result
    finally:
        if actor is not None:
            actor.release()
        finish_tracking(args)


if __name__ == "__main__":
    result = run(parse_args())
    print(
        json.dumps(
            {
                "status": result["status"],
                "train_elapsed_seconds": result["train_elapsed_seconds"],
                "errors": result["errors"],
            },
            sort_keys=True,
        )
    )
