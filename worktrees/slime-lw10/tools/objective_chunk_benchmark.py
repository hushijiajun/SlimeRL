#!/usr/bin/env python3
"""Replay a bounded slice of the real train dump for LW10 objective chunks for chunk-size benchmarks."""

from __future__ import annotations

import gc
import math
import json
import os
import time
from pathlib import Path

import torch


CHUNK_CONFIGS = {"f32_o4": (32, 4), "f32_o8": (32, 8), "f32_o16": (32, 16)}


from d5_chunk_benchmark import reconstruct_shard, _move_tensors_to_device, _schedule_sha256


def _add_args(parser):
    parser.add_argument("--objective-benchmark-input", required=True)
    parser.add_argument("--objective-benchmark-output", required=True)
    parser.add_argument("--objective-benchmark-config", choices=tuple(CHUNK_CONFIGS), required=True)
    parser.add_argument("--objective-benchmark-microbatches", type=int, default=20)
    return parser


def main() -> None:
    import torch.distributed as dist
    from megatron.core import mpu

    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.initialize import init as initialize_megatron
    from slime.backends.megatron_utils.model import initialize_model_and_optimizer, train
    from slime.utils import accelerator
    from slime.utils.arguments import parse_args

    args = parse_args(add_custom_arguments=_add_args)
    expected = CHUNK_CONFIGS[args.objective_benchmark_config]
    actual = (
        args.online_dflash_forward_chunk_blocks,
        args.online_dflash_objective_chunk_blocks,
    )
    if actual != expected:
        raise ValueError(f"config {args.objective_benchmark_config} expects chunks {expected}, got {actual}")

    local_rank = int(os.environ["LOCAL_RANK"])
    accelerator.set_device(local_rank)
    dist.init_process_group("nccl")
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    args.data_parallel_size = (
        args.world_size
        // args.tensor_model_parallel_size
        // args.pipeline_model_parallel_size
        // args.context_parallel_size
    )
    if (args.world_size, args.tensor_model_parallel_size, args.pipeline_model_parallel_size, args.context_parallel_size) != (4, 2, 1, 1):
        raise ValueError("Replay requires the original TP2 DP2 training topology")
    initialize_megatron(args)
    if args.no_load_optim or args.no_load_rng or args.finetune or args.reset_optimizer_states:
        raise ValueError('Replay requires model, optimizer and RNG restoration')
    args.save_debug_train_data = None

    model, optimizer, scheduler, loaded_iteration = initialize_model_and_optimizer(args)
    if loaded_iteration != args.start_rollout_id - 1:
        raise ValueError("Checkpoint iteration does not match requested starting update")
    if optimizer is None or scheduler is None:
        raise RuntimeError("benchmark requires the production optimizer and scheduler")

    if Path(args.objective_benchmark_output).exists():
        raise FileExistsError(args.objective_benchmark_output)
    payload = torch.load(args.objective_benchmark_input, map_location="cpu", weights_only=True)
    dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
    rollout = reconstruct_shard(payload, dp_rank, args.objective_benchmark_microbatches)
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

    restored_scheduler_steps = scheduler.num_steps
    if restored_scheduler_steps != args.start_rollout_id * args.global_batch_size:
        raise ValueError("Restored scheduler does not match starting update")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    torch.cuda.synchronize()
    started = time.monotonic()
    train(
        rollout_id=args.start_rollout_id,
        model=model,
        optimizer=optimizer,
        opt_param_scheduler=scheduler,
        data_iterator=[iterator],
        num_microbatches=[args.objective_benchmark_microbatches],
        global_batch_sizes=[global_sample_count],
    )
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = time.monotonic() - started
    metrics = optimizer._slime_last_train_step_metrics
    losses, grad_norm = metrics["losses"], metrics["grad_norm"]
    telemetry = getattr(optimizer, "_slime_last_joint_step_telemetry", None)
    row = {
        "loaded_iteration": loaded_iteration,
        "restored_scheduler_steps": restored_scheduler_steps,
        "rank": dist.get_rank(),
        "tp_rank": mpu.get_tensor_model_parallel_rank(),
        "dp_rank": dp_rank,
        "config": args.objective_benchmark_config,
        "forward_chunk_blocks": actual[0],
        "objective_chunk_blocks": actual[1],
        "microbatches": args.objective_benchmark_microbatches,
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
        "seconds_per_microbatch": elapsed / args.objective_benchmark_microbatches,
        "samples_per_second": global_sample_count / elapsed,
        "tokens_per_second": global_tokens / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, row)
    if dist.get_rank() == 0:
        errors = []
        for other in gathered:
            t = other["telemetry"]
            if not t or t.get("amp_overflow") or not t.get("update_successful") or not math.isfinite(other["grad_norm"]) or not all(math.isfinite(v) for v in other["losses"].values()):
                errors.append(f"Invalid training result on rank {other['rank']}")
        if telemetry is None:
            errors.append("joint step telemetry is absent")
        elif telemetry.get("amp_overflow") or not telemetry.get("update_successful"):
            errors.append("optimizer overflow or failure")
        if not torch.isfinite(torch.tensor(row["grad_norm"])):
            errors.append("non-finite gradient norm")
        output = {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
            "config": args.objective_benchmark_config,
            "forward_chunk_blocks": actual[0],
            "objective_chunk_blocks": actual[1],
            "microbatches": args.objective_benchmark_microbatches,
            "global_samples": global_sample_count,
            "global_tokens": global_tokens,
            "input": args.objective_benchmark_input,
            "rows": gathered,
        }
        output_path = Path(args.objective_benchmark_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps({"status": output["status"], "output": str(output_path)}, indent=2))
    dist.barrier()
    dist.destroy_process_group()
    if any(not r["telemetry"] or r["telemetry"].get("amp_overflow") or not r["telemetry"].get("update_successful") or not math.isfinite(r["grad_norm"]) or not all(math.isfinite(v) for v in r["losses"].values()) for r in gathered):
        raise RuntimeError("Benchmark produced invalid training state")


if __name__ == "__main__":
    main()
