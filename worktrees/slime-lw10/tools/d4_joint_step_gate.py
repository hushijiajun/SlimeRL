#!/usr/bin/env python3
"""D4 real-actor joint optimizer gate on fixed Train-A trajectories."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import mpu
from transformers import AutoTokenizer

from slime.backends.megatron_utils.data import DataIterator
from slime.backends.megatron_utils.initialize import init as initialize_megatron
from slime.backends.megatron_utils.model import initialize_model_and_optimizer, train_one_step
from slime.backends.megatron_utils.online_dflash_joint.runtime import _root_with_dflash
from slime.utils import accelerator
from slime.utils.arguments import parse_args
from slime.utils.types import RolloutBatch


def _load_samples(raw_dir: Path, count: int, max_response_tokens: int, tokenizer) -> list[dict]:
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
            response_ids = output_ids[:max_response_tokens]
            candidates.append((
                len(prompt_ids) + len(response_ids),
                str(path),
                [int(v) for v in prompt_ids],
                [int(v) for v in response_ids],
            ))
    if len(candidates) < count:
        raise RuntimeError(f"only {len(candidates)} usable responses")
    # Prefer long-enough real responses so the 512-anchor cap is exercised.
    candidates.sort(key=lambda row: (-len(row[3]), row[0], row[1]))
    selected = candidates[:count]
    return [
        {
            "sample_id": Path(path).stem,
            "tokens": prompt + response,
            "response_length": len(response),
            "advantage": 1.0 if index % 2 == 0 else -1.0,
        }
        for index, (_total, path, prompt, response) in enumerate(selected)
    ]


def _partition(samples: list[dict]) -> list[dict]:
    rank = mpu.get_data_parallel_rank(with_context_parallel=False)
    size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    if len(samples) % size:
        raise RuntimeError(f"global budget {len(samples)} is not divisible by DP={size}")
    per_rank = len(samples) // size
    return samples[rank * per_rank : (rank + 1) * per_rank]


def _rollout_batch(samples: list[dict]) -> RolloutBatch:
    device = accelerator.current_device()
    data = {
        "tokens": [],
        "loss_masks": [],
        "advantages": [],
        "total_lengths": [],
        "response_lengths": [],
        "rollout_mask_sums": [],
        "multimodal_train_inputs": None,
    }
    for sample in samples:
        response_length = sample["response_length"]
        data["tokens"].append(torch.tensor(sample["tokens"], dtype=torch.long, device=device))
        data["loss_masks"].append(torch.ones(response_length, dtype=torch.float32, device=device))
        data["advantages"].append(
            torch.full((response_length,), sample["advantage"], dtype=torch.float32, device=device)
        )
        data["total_lengths"].append(len(sample["tokens"]))
        data["response_lengths"].append(response_length)
        data["rollout_mask_sums"].append(
            torch.tensor(float(response_length), dtype=torch.float32, device=device)
        )
    data["micro_batch_indices"] = [[i] for i in range(len(samples))]
    return RolloutBatch(data)


def _probe_checksum(value: torch.Tensor) -> str:
    flat = value.detach().reshape(-1)
    count = min(8192, flat.numel())
    indices = (
        torch.arange(count, device=flat.device, dtype=torch.long)
        * (flat.numel() - 1)
        // max(count - 1, 1)
    )
    probe = flat[indices].float().cpu().contiguous().numpy()
    return hashlib.sha256(probe.tobytes()).hexdigest()


def _live_checksums(model) -> dict:
    root = _root_with_dflash(model[0])
    return {
        "embedding_probe_sha256": _probe_checksum(root.embedding.word_embeddings.weight),
        "head_probe_sha256": _probe_checksum(root.output_layer.weight),
        "embedding_data_ptr": int(root.embedding.word_embeddings.weight.data_ptr()),
        "head_data_ptr": int(root.output_layer.weight.data_ptr()),
    }


def _gather(value):
    result = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(result, value)
    return result


def main() -> None:
    args = parse_args()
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
    model, optimizer, scheduler, _ = initialize_model_and_optimizer(args)
    if optimizer is None or scheduler is None:
        raise RuntimeError("D4 requires the production Megatron optimizer and scheduler")
    summary = getattr(optimizer, "_slime_joint_parameter_summary", None)
    if not summary:
        raise RuntimeError("joint optimizer coverage summary is absent")

    tokenizer = AutoTokenizer.from_pretrained(
        args.hf_checkpoint, trust_remote_code=True, local_files_only=True
    )
    samples = _load_samples(
        Path(args.d4_raw_response_dir),
        args.d4_budget,
        args.d4_max_response_tokens,
        tokenizer,
    )
    local_samples = _partition(samples)
    before_live = _live_checksums(model)
    rows = []
    for step_id in range(args.d4_steps):
        rollout = _rollout_batch(local_samples)
        iterator = DataIterator(rollout, rollout["micro_batch_indices"])
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        started = time.monotonic()
        losses, total_grad_norm = train_one_step(
            args,
            rollout_id=0,
            step_id=step_id,
            data_iterator=[iterator],
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=scheduler,
            num_microbatches=len(local_samples),
            step_global_batch_size=args.d4_budget,
        )
        dist.barrier()
        elapsed = time.monotonic() - started
        telemetry = optimizer._slime_last_joint_step_telemetry
        rows.append({
            "rank": dist.get_rank(),
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "dp_rank": mpu.get_data_parallel_rank(with_context_parallel=False),
            "step": step_id + 1,
            "sample_ids": [s["sample_id"] for s in local_samples],
            "response_lengths": [s["response_length"] for s in local_samples],
            "losses": {key: float(value) for key, value in losses.items()},
            "total_grad_norm": float(total_grad_norm),
            "telemetry": telemetry,
            "step_wall_s": elapsed,
            "peak_hbm_mib": torch.cuda.max_memory_allocated() / 2**20,
        })
        del rollout, iterator
        gc.collect()
    after_live = _live_checksums(model)
    gathered = _gather({
        "rows": rows,
        "before_live": before_live,
        "after_live": after_live,
        "parameter_summary": summary,
    })
    if dist.get_rank() == 0:
        errors = []
        flat = [row for rank_data in gathered for row in rank_data["rows"]]
        for row in flat:
            telemetry = row["telemetry"]
            if telemetry["amp_overflow"] or not telemetry["update_successful"]:
                errors.append(f"rank {row['rank']} step {row['step']}: optimizer overflow/failure")
            for role in ("policy", "dflash"):
                if not torch.isfinite(torch.tensor(telemetry["gradient_norms"][role])):
                    errors.append(f"rank {row['rank']} step {row['step']}: nonfinite {role} grad")
                update = telemetry["updates"][role]
                if not (update["update_norm"] > 0 and update["update_to_weight_norm"] > 0):
                    errors.append(f"rank {row['rank']} step {row['step']}: zero {role} update")
            for key, value in row["losses"].items():
                if not torch.isfinite(torch.tensor(value)):
                    errors.append(f"rank {row['rank']} step {row['step']}: nonfinite {key}")
        payload = {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
            "objective": args.online_dflash_objective,
            "loss_weight": args.online_dflash_loss_weight,
            "draft_max_lr": args.online_dflash_max_lr,
            "draft_min_lr": args.online_dflash_min_lr,
            "policy_max_lr": args.lr,
            "policy_min_lr": args.min_lr,
            "warmup_iters": args.lr_warmup_iters,
            "decay_iters": args.lr_decay_iters,
            "budget": args.d4_budget,
            "steps": args.d4_steps,
            "num_anchors": args.online_dflash_num_anchors,
            "seed": args.seed,
            "world_size": dist.get_world_size(),
            "tensor_parallel_size": mpu.get_tensor_model_parallel_world_size(),
            "data_parallel_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
            "rows": flat,
            "rank_metadata": gathered,
        }
        output = Path(args.d4_output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({"d4_gate": payload["status"], "errors": errors}, indent=2))
    dist.barrier()
    dist.destroy_process_group()


def add_d4_args(parser):
    parser.add_argument("--d4-raw-response-dir", required=True)
    parser.add_argument("--d4-budget", type=int, required=True)
    parser.add_argument("--d4-steps", type=int, default=1)
    parser.add_argument("--d4-max-response-tokens", type=int, default=512)
    parser.add_argument("--d4-output-json", required=True)
    return parser


if __name__ == "__main__":
    original_parse_args = parse_args
    parse_args = lambda: original_parse_args(add_custom_arguments=add_d4_args)
    main()
