#!/usr/bin/env python3
"""Replay a bounded slice of the real D5 train dump for chunk-size benchmarks."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import torch


CHUNK_CONFIGS = {
    "f16_o4": (16, 4),
    "f32_o4": (32, 4),
    "f16_o8": (16, 8),
    "f32_o8": (32, 8),
}


def _sample_lookup(payload: dict, shard: dict) -> tuple[list[dict], list[int]]:
    samples = payload["samples"]
    partition = shard.get("partition")
    if partition is not None:
        by_position = {int(sample["rollout_position"]): sample for sample in samples}
        return [by_position[int(position)] for position in partition], list(map(int, partition))

    sample_indices = shard.get("sample_indices")
    if sample_indices is None:
        raise ValueError("DP shard has neither partition nor sample_indices")
    by_index = {int(sample["sample_index"]): sample for sample in samples}
    return [by_index[int(index)] for index in sample_indices], list(map(int, sample_indices))


def reconstruct_shard(payload: dict, dp_rank: int, microbatch_limit: int) -> dict:
    """Rebuild one DP shard and compact its first N exact microbatch schedules."""
    matches = [
        shard for shard in payload["dp_shards"]
        if int(shard["data_parallel_rank"]) == int(dp_rank)
    ]
    if not matches:
        raise ValueError(f"DP rank {dp_rank} is absent from train dump")
    shard = matches[0]
    schedule = shard["micro_batch_indices"]
    if microbatch_limit <= 0:
        raise ValueError("microbatch_limit must be positive")
    if microbatch_limit > len(schedule):
        raise ValueError(
            f"requested {microbatch_limit} microbatches, but DP rank {dp_rank} has only {len(schedule)}"
        )

    local_samples, _ = _sample_lookup(payload, shard)
    selected_schedule = schedule[:microbatch_limit]
    old_to_new: dict[int, int] = {}
    selected_local_indices = []
    remapped_schedule = []
    for microbatch in selected_schedule:
        remapped = []
        for old_index_value in microbatch:
            old_index = int(old_index_value)
            if old_index not in old_to_new:
                old_to_new[old_index] = len(selected_local_indices)
                selected_local_indices.append(old_index)
            remapped.append(old_to_new[old_index])
        remapped_schedule.append(remapped)

    selected = [local_samples[index] for index in selected_local_indices]
    keys = sorted(set().union(*(sample.keys() for sample in selected)))
    batch = {
        key: [sample.get(key) for sample in selected]
        for key in keys
        if key != "data_parallel_rank"
    }
    batch["micro_batch_indices"] = remapped_schedule
    return batch


def _move_tensors_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, list):
        return [_move_tensors_to_device(item, device) for item in value]
    return value


def _schedule_sha256(schedule: list[list[int]], positions: list[int]) -> str:
    raw = json.dumps({"schedule": schedule, "positions": positions}, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _add_args(parser):
    parser.add_argument("--d5-benchmark-input", required=True)
    parser.add_argument("--d5-benchmark-output", required=True)
    parser.add_argument("--d5-benchmark-config", choices=tuple(CHUNK_CONFIGS), required=True)
    parser.add_argument("--d5-benchmark-microbatches", type=int, default=20)
    return parser


def main() -> None:
    import torch.distributed as dist
    from megatron.core import mpu

    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.initialize import init as initialize_megatron
    from slime.backends.megatron_utils.model import initialize_model_and_optimizer, train_one_step
    from slime.utils import accelerator
    from slime.utils.arguments import parse_args

    args = parse_args(add_custom_arguments=_add_args)
    expected = CHUNK_CONFIGS[args.d5_benchmark_config]
    actual = (
        args.online_dflash_forward_chunk_blocks,
        args.online_dflash_objective_chunk_blocks,
    )
    if actual != expected:
        raise ValueError(f"config {args.d5_benchmark_config} expects chunks {expected}, got {actual}")

    local_rank = int(os.environ["LOCAL_RANK"])
    accelerator.set_device(local_rank)
    dist.init_process_group("nccl")
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    args.data_parallel_size = (
        args.world_size
        / args.tensor_model_parallel_size
        / args.pipeline_model_parallel_size
        / args.context_parallel_size
    )
    initialize_megatron(args)
    args.no_load_optim = True
    args.no_load_rng = True
    args.override_opt_param_scheduler = True
    args.save_debug_train_data = None

    model, optimizer, scheduler, _ = initialize_model_and_optimizer(args)
    if optimizer is None or scheduler is None:
        raise RuntimeError("benchmark requires the production optimizer and scheduler")

    payload = torch.load(args.d5_benchmark_input, map_location="cpu", weights_only=True)
    dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
    rollout = reconstruct_shard(payload, dp_rank, args.d5_benchmark_microbatches)
    device = accelerator.current_device()
    rollout = {key: _move_tensors_to_device(value, device) for key, value in rollout.items()}
    iterator = DataIterator(rollout, rollout["micro_batch_indices"])

    local_sample_count = len(rollout.get("response_lengths", []))
    count_tensor = torch.tensor(local_sample_count, device=device, dtype=torch.long)
    dist.all_reduce(count_tensor, group=mpu.get_data_parallel_group(with_context_parallel=False))
    global_sample_count = int(count_tensor.item())
    local_tokens = int(sum(int(value) for value in rollout.get("total_lengths", [])))
    token_tensor = torch.tensor(local_tokens, device=device, dtype=torch.long)
    dist.all_reduce(token_tensor, group=mpu.get_data_parallel_group(with_context_parallel=False))
    global_tokens = int(token_tensor.item())

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    torch.cuda.synchronize()
    started = time.monotonic()
    losses, grad_norm = train_one_step(
        args,
        rollout_id=0,
        step_id=0,
        data_iterator=[iterator],
        model=model,
        optimizer=optimizer,
        opt_param_scheduler=scheduler,
        num_microbatches=args.d5_benchmark_microbatches,
        step_global_batch_size=global_sample_count,
    )
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = time.monotonic() - started
    telemetry = getattr(optimizer, "_slime_last_joint_step_telemetry", None)
    row = {
        "rank": dist.get_rank(),
        "tp_rank": mpu.get_tensor_model_parallel_rank(),
        "dp_rank": dp_rank,
        "config": args.d5_benchmark_config,
        "forward_chunk_blocks": actual[0],
        "objective_chunk_blocks": actual[1],
        "microbatches": args.d5_benchmark_microbatches,
        "local_samples": local_sample_count,
        "global_samples": global_sample_count,
        "global_tokens": global_tokens,
        "schedule_sha256": _schedule_sha256(
            rollout["micro_batch_indices"],
            [int(value) for value in rollout.get("rollout_position", [])],
        ),
        "losses": {key: float(value) for key, value in losses.items()},
        "grad_norm": float(grad_norm),
        "telemetry": telemetry,
        "step_wall_s": elapsed,
        "seconds_per_microbatch": elapsed / args.d5_benchmark_microbatches,
        "samples_per_second": global_sample_count / elapsed,
        "tokens_per_second": global_tokens / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, row)
    if dist.get_rank() == 0:
        errors = []
        if telemetry is None:
            errors.append("joint step telemetry is absent")
        elif telemetry.get("amp_overflow") or not telemetry.get("update_successful"):
            errors.append("optimizer overflow or failure")
        if not torch.isfinite(torch.tensor(row["grad_norm"])):
            errors.append("non-finite gradient norm")
        output = {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
            "config": args.d5_benchmark_config,
            "forward_chunk_blocks": actual[0],
            "objective_chunk_blocks": actual[1],
            "microbatches": args.d5_benchmark_microbatches,
            "global_samples": global_sample_count,
            "global_tokens": global_tokens,
            "input": args.d5_benchmark_input,
            "rows": gathered,
        }
        output_path = Path(args.d5_benchmark_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps({"status": output["status"], "output": str(output_path)}, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
