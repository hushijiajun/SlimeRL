#!/usr/bin/env python3
"""D3 real-actor TP2/SP gate without an optimizer update."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path
from collections.abc import Mapping

import torch
import torch.distributed as dist
from megatron.core import mpu
from transformers import AutoTokenizer

from slime.backends.megatron_utils.initialize import init as initialize_megatron
from slime.backends.megatron_utils.data import DataIterator, get_batch
from slime.backends.megatron_utils.model import initialize_model_and_optimizer
from slime.backends.megatron_utils.online_dflash_joint.runtime import (
    begin_dflash_capture,
    consume_dflash_capture,
    _root_with_dflash,
)
from slime.utils import accelerator
from slime.utils.arguments import parse_args
from slime.utils.types import RolloutBatch


def _sha256_tensor(value: torch.Tensor) -> str:
    array = value.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _load_real_samples(raw_dir: Path, count: int, max_response_tokens: int, tokenizer) -> list[dict]:
    candidates = []
    for path in sorted(raw_dir.glob("*.json")):
        record = json.loads(path.read_text())
        output_ids = record.get("output_ids") or []
        prompt_ids = record.get("input_ids") or record.get("prompt_token_ids")
        if not prompt_ids and record.get("prompt"):
            prompt_ids = tokenizer.apply_chat_template(
                record["prompt"], tokenize=True, add_generation_prompt=True
            )
            if isinstance(prompt_ids, Mapping):
                prompt_ids = prompt_ids["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
        if prompt_ids and len(output_ids) >= 2:
            candidates.append((len(prompt_ids) + min(len(output_ids), max_response_tokens), path, prompt_ids, output_ids))
    if len(candidates) < count:
        raise RuntimeError(f"only {len(candidates)} usable real responses under {raw_dir}")
    selected = sorted(candidates, key=lambda item: (item[0], str(item[1])))[:count]
    samples = []
    for _, path, prompt_ids, output_ids in selected:
        response_ids = output_ids[:max_response_tokens]
        tokens = [int(value) for value in prompt_ids] + [int(value) for value in response_ids]
        samples.append(
            {
                "sample_id": path.stem,
                "tokens": tokens,
                "prompt_length": len(prompt_ids),
                "response_length": len(response_ids),
            }
        )
    return samples


def _partition(samples: list[dict]) -> list[dict]:
    dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    if len(samples) % dp_size:
        raise RuntimeError(f"sample count {len(samples)} is not divisible by DP={dp_size}")
    per_rank = len(samples) // dp_size
    return samples[dp_rank * per_rank : (dp_rank + 1) * per_rank]


def _make_batch(samples: list[dict]) -> dict:
    device = accelerator.current_device()
    rollout = RolloutBatch(
        {
            "tokens": [torch.tensor(sample["tokens"], dtype=torch.long, device=device) for sample in samples],
            "loss_masks": [
                torch.ones(sample["response_length"], dtype=torch.float32, device=device)
                for sample in samples
            ],
            "total_lengths": [len(sample["tokens"]) for sample in samples],
            "response_lengths": [sample["response_length"] for sample in samples],
            "multimodal_train_inputs": None,
            "micro_batch_indices": [list(range(len(samples)))],
        }
    )
    iterator = DataIterator(rollout, rollout["micro_batch_indices"])
    return get_batch(
        iterator,
        ["tokens", "loss_masks", "multimodal_train_inputs", "total_lengths", "response_lengths"],
        128,
        False,
    )


def _gather_objects(value):
    output = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(output, value)
    return output


def _run_round(args, model, samples: list[dict], batch_size: int, round_id: int) -> dict:
    local_samples = _partition(samples[:batch_size])
    batch = _make_batch(local_samples)
    root = model[0]
    root.zero_grad_buffer()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before_allocated = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    dist.barrier()
    started = time.monotonic()
    capture_id = begin_dflash_capture(root)
    output = root(
        input_ids=batch["tokens"],
        position_ids=None,
        attention_mask=None,
        labels=None,
        packed_seq_params=batch["packed_seq_params"],
        loss_mask=batch["full_loss_masks"],
    )
    hidden = consume_dflash_capture(root)
    capture = getattr(_root_with_dflash(root), "_slime_dflash_capture")
    # A zero-valued policy surrogate traverses full recompute without changing model values.
    (output.float().sum() * 0.0).backward()
    dist.barrier()
    elapsed = time.monotonic() - started
    after_allocated = torch.cuda.memory_allocated()
    after_reserved = torch.cuda.memory_reserved()
    peak_allocated = torch.cuda.max_memory_allocated()
    actor_nonzero_grads = 0
    draft_nonzero_grads = 0
    for name, parameter in root.named_parameters():
        if parameter.grad is None or not torch.count_nonzero(parameter.grad):
            continue
        if "online_dflash" in name:
            draft_nonzero_grads += 1
        else:
            actor_nonzero_grads += 1
    result = {
        "rank": dist.get_rank(),
        "tp_rank": mpu.get_tensor_model_parallel_rank(),
        "dp_rank": mpu.get_data_parallel_rank(with_context_parallel=False),
        "batch_size_global": batch_size,
        "round": round_id,
        "capture_id": capture_id,
        "sample_ids": [sample["sample_id"] for sample in local_samples],
        "packed_tokens": int(batch["tokens"].numel()),
        "hidden_shapes": [list(value.shape) for value in hidden],
        "hidden_checksums": [_sha256_tensor(value) for value in hidden],
        "logits_shape": list(output.shape),
        "logits_checksum": _sha256_tensor(output),
        "capture_duplicate_records": int(capture.duplicate_records),
        "capture_pending_values": len(capture.values),
        "actor_nonzero_grad_tensors": actor_nonzero_grads,
        "draft_nonzero_grad_tensors": draft_nonzero_grads,
        "elapsed_s": elapsed,
        "memory_allocated_before_mib": before_allocated / 2**20,
        "memory_allocated_after_mib": after_allocated / 2**20,
        "memory_reserved_before_mib": before_reserved / 2**20,
        "memory_reserved_after_mib": after_reserved / 2**20,
        "memory_peak_mib": peak_allocated / 2**20,
    }
    del output, hidden, batch
    root.zero_grad_buffer()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _validate(all_results: list[dict], batch_sizes: list[int], rounds: int) -> dict:
    errors = []
    for batch_size in batch_sizes:
        rows = [row for row in all_results if row["batch_size_global"] == batch_size]
        for round_id in range(rounds):
            current = [row for row in rows if row["round"] == round_id]
            by_dp = {}
            for row in current:
                by_dp.setdefault(row["dp_rank"], []).append(row)
            logical_ids = []
            for dp_rank, replicas in sorted(by_dp.items()):
                if len(replicas) != 2:
                    errors.append(f"batch={batch_size} round={round_id} dp={dp_rank}: expected two TP replicas")
                    continue
                replicas.sort(key=lambda row: row["tp_rank"])
                if replicas[0]["sample_ids"] != replicas[1]["sample_ids"]:
                    errors.append(f"batch={batch_size} round={round_id} dp={dp_rank}: TP sample mismatch")
                if replicas[0]["hidden_checksums"] != replicas[1]["hidden_checksums"]:
                    errors.append(f"batch={batch_size} round={round_id} dp={dp_rank}: SP gathered hidden mismatch")
                logical_ids.extend(replicas[0]["sample_ids"])
            if len(logical_ids) != batch_size or len(set(logical_ids)) != batch_size:
                errors.append(f"batch={batch_size} round={round_id}: DP omission/duplicate")
            for row in current:
                if row["capture_duplicate_records"] or row["capture_pending_values"]:
                    errors.append(f"rank={row['rank']} batch={batch_size} round={round_id}: recompute capture duplicate/pending")
                if row["actor_nonzero_grad_tensors"] or row["draft_nonzero_grad_tensors"]:
                    errors.append(f"rank={row['rank']} batch={batch_size} round={round_id}: zero surrogate produced nonzero gradients")
        for rank in sorted({row["rank"] for row in rows}):
            rank_rows = sorted((row for row in rows if row["rank"] == rank), key=lambda row: row["round"])
            post = [row["memory_allocated_after_mib"] for row in rank_rows]
            if len(post) > 1 and max(post[1:]) - min(post[1:]) > 64.0:
                errors.append(f"batch={batch_size} rank={rank}: HBM allocated drift exceeds 64 MiB: {post}")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors}


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    accelerator.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    args.data_parallel_size = (
        args.world_size
        / args.tensor_model_parallel_size
        / args.pipeline_model_parallel_size
        / args.context_parallel_size
    )
    initialize_megatron(args)
    args.num_rollout = 0
    args.no_load_optim = True
    args.no_load_rng = True
    model, optimizer, scheduler, _ = initialize_model_and_optimizer(args)
    if optimizer is not None or scheduler is not None:
        raise RuntimeError("D3 capture gate must not construct an optimizer")
    raw_dir = Path(args.d3_raw_response_dir)
    batch_sizes = [int(value) for value in args.d3_batch_sizes.split(",")]
    tokenizer = AutoTokenizer.from_pretrained(
        args.hf_checkpoint, trust_remote_code=True, local_files_only=True
    )
    samples = _load_real_samples(
        raw_dir, max(batch_sizes), args.d3_max_response_tokens, tokenizer
    )
    results = []
    for batch_size in batch_sizes:
        for round_id in range(args.d3_rounds):
            results.append(_run_round(args, model, samples, batch_size, round_id))
    gathered = _gather_objects(results)
    if dist.get_rank() == 0:
        flat = [row for rank_rows in gathered for row in rank_rows]
        gate = _validate(flat, batch_sizes, args.d3_rounds)
        gate.update(
            {
                "batch_sizes": batch_sizes,
                "rounds": args.d3_rounds,
                "world_size": dist.get_world_size(),
                "tensor_parallel_size": mpu.get_tensor_model_parallel_world_size(),
                "data_parallel_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
                "sequence_parallel": bool(args.sequence_parallel),
                "real_response_source": str(raw_dir),
                "max_response_tokens": args.d3_max_response_tokens,
                "results": flat,
            }
        )
        output = Path(args.d3_output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(gate, indent=2) + "\n")
        print(json.dumps({"d3_gate": gate["status"], "errors": gate["errors"]}, indent=2))
    dist.barrier()
    dist.destroy_process_group()


def add_d3_args(parser):
    parser.add_argument("--d3-raw-response-dir", required=True)
    parser.add_argument("--d3-batch-sizes", default="8,32")
    parser.add_argument("--d3-rounds", type=int, default=3)
    parser.add_argument("--d3-max-response-tokens", type=int, default=512)
    parser.add_argument("--d3-output-json", required=True)
    return parser


if __name__ == "__main__":
    # parse_args consumes the provider through this module-level replacement.
    original_parse_args = parse_args
    parse_args = lambda: original_parse_args(add_custom_arguments=add_d3_args)
    main()
