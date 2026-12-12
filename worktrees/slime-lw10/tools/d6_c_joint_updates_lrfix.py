#!/usr/bin/env python3
"""Run the D6-C branch as two restart-separated, two-update stages."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import ray
import requests

from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import (
    PairTransaction,
    acknowledgements_ok,
    atomic_write_json,
    load_active_committed_pair,
)
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args

sys.path.insert(0, str(__import__("slimerl_paths").root_path("scripts")))
from d6_c_contract_lrfix import pair_names, pair_update, stage_rollout_ids


ROOT = __import__("slimerl_paths").root_path('')
D5_OUTPUT = ROOT / "outputs/experiments/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
D5_REPORT = ROOT / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
OUTPUT_ROOT = ROOT / "outputs/experiments/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d6/c_lrfix_20261002"
REPORT_ROOT = ROOT / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d6/c_lrfix_20261002"
STATE_ROOT = REPORT_ROOT / "joint_state"
D5_D1 = D5_OUTPUT / "pairs/D1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: str | Path) -> str:
    root = Path(path)
    digest = hashlib.sha256()
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise RuntimeError(f"checkpoint tree is empty: {root}")
    for item in files:
        digest.update(str(item.relative_to(root)).encode())
        digest.update(str(item.stat().st_size).encode())
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def canary(engine_urls: list[str], label: str) -> list[dict[str, Any]]:
    if len(engine_urls) != 4 or any(not value for value in engine_urls):
        raise RuntimeError(f"D6-C requires four active rollout engines, got {engine_urls}")
    payload = {
        "text": "D6-C atomic actor and DFlash pair canary: compute 19 + 23.",
        "sampling_params": {"max_new_tokens": 24, "temperature": 0.0, "skip_special_tokens": False},
    }
    rows = []
    for url in engine_urls:
        response = requests.post(url.rstrip("/") + "/generate", json=payload, timeout=240)
        response.raise_for_status()
        body = response.json()
        row = {
            "success": True,
            "label": label,
            "url": url,
            "text": body.get("text", ""),
            "output_ids": body.get("meta_info", {}).get("output_ids", []),
            "spec_verify_ct": body.get("meta_info", {}).get("spec_verify_ct"),
            "spec_accepted_length": body.get("meta_info", {}).get("spec_accepted_length"),
        }
        if not (row["text"] or row["output_ids"]):
            raise RuntimeError(f"empty {label} canary from {url}")
        rows.append(row)
    return rows


def frozen_contract() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "branch": "C",
        "start_pair": {"actor": "A1", "draft": "D1"},
        "updates": 4,
        "rollout": {"gpus": 4, "prompts_per_gpu": 64, "prompts": 256, "responses_per_prompt": 8},
        "objective": {"name": "soft", "lambda": 0.1, "num_anchors": 64, "gamma": 7},
        "chunks": {"forward": 32, "objective": 4, "forward_activation_checkpoint": True},
        "scheduler": {
            "style": "constant",
            "warmup_updates": 0,
            "policy": {"initial_lr": 1e-6, "max_lr": 1e-6, "min_lr": 1e-6},
            "dflash": {"initial_lr": 1.5e-4, "max_lr": 1.5e-4, "min_lr": 1.5e-4},
        },
    }


def _runtime_by_rank(rows: list[dict]) -> dict[int, dict]:
    if len(rows) != 4:
        raise RuntimeError(f"expected four actor runtime rows, got {len(rows)}")
    result = {int(row["rank"]): row for row in rows}
    if len(result) != 4:
        raise RuntimeError("actor runtime ranks are incomplete")
    return result


def validate_runtime_transition(before: list[dict], after: list[dict], expected_increment: int = 2048) -> dict:
    before_by_rank = _runtime_by_rank(before)
    after_by_rank = _runtime_by_rank(after)
    before_steps = {int(row["scheduler_num_steps"]) for row in before}
    after_steps = {int(row["scheduler_num_steps"]) for row in after}
    if len(before_steps) != 1 or len(after_steps) != 1:
        raise RuntimeError(f"scheduler steps diverged: {before_steps} -> {after_steps}")
    old_step, new_step = next(iter(before_steps)), next(iter(after_steps))
    if new_step - old_step != expected_increment:
        raise RuntimeError(f"scheduler increment mismatch: {old_step} -> {new_step}")
    for row in after:
        if set(row["lrs"]["policy"]) != {1e-6} or set(row["lrs"]["dflash"]) != {1.5e-4}:
            raise RuntimeError(f"unexpected LR on rank {row['rank']}: {row['lrs']}")
        telemetry = row.get("last_joint_step_telemetry")
        metrics = row.get("last_train_step_metrics")
        if not telemetry or telemetry.get("amp_overflow") or not telemetry.get("update_successful"):
            raise RuntimeError(f"invalid optimizer telemetry on rank {row['rank']}: {telemetry}")
        for role in ("policy", "dflash"):
            grad = float(telemetry["gradient_norms"][role])
            update = telemetry["updates"][role]
            if not math.isfinite(grad) or grad <= 0:
                raise RuntimeError(f"invalid {role} grad on rank {row['rank']}: {grad}")
            if not (float(update["update_norm"]) > 0 and float(update["update_to_weight_norm"]) > 0):
                raise RuntimeError(f"zero {role} update on rank {row['rank']}: {update}")
        if not metrics or int(metrics["global_batch_size"]) != 2048 or int(metrics["num_microbatches"]) <= 0:
            raise RuntimeError(f"invalid train metrics on rank {row['rank']}: {metrics}")
        if not all(math.isfinite(float(value)) for value in metrics["losses"].values()):
            raise RuntimeError(f"non-finite loss on rank {row['rank']}: {metrics['losses']}")
    return {
        "before_num_steps": old_step,
        "after_num_steps": new_step,
        "policy_lr": 1e-6,
        "dflash_lr": 1.5e-4,
        "rng_state_sha256_by_rank": {
            str(rank): after_by_rank[rank]["rng_state_sha256"] for rank in sorted(after_by_rank)
        },
        "scheduler_state": after_by_rank[0]["scheduler_state"],
        "rank_rows": after,
    }


class UpdateHooks:
    def __init__(self, actor, manager, engine_urls, rollout_id, runtime, source_pair, next_pair):
        self.actor = actor
        self.manager = manager
        self.engine_urls = engine_urls
        self.rollout_id = rollout_id
        self.runtime = runtime
        self.source_pair = source_pair
        self.next_pair = next_pair

    def stage_joint_checkpoint(self):
        update = pair_update(self.rollout_id)
        actor_hf = OUTPUT_ROOT / f"pairs/actor_iter_{self.rollout_id}"
        draft = OUTPUT_ROOT / f"pairs/D{update}"
        self.actor.save_model(self.rollout_id, force_sync=True)
        ray.get(self.manager.save.remote(self.rollout_id))
        export = self.actor.export_dflash_bundle(str(D5_D1), str(draft))
        cursor = OUTPUT_ROOT / f"rollout/global_dataset_state_dict_{self.rollout_id}.pt"
        megatron = OUTPUT_ROOT / f"iter_{self.rollout_id:07d}"
        return {
            "update_successful": True,
            "amp_overflow": False,
            "rollout_id": self.rollout_id,
            "actor_path": str(actor_hf),
            "actor_sha256": tree_sha256(actor_hf),
            "megatron_path": str(megatron),
            "megatron_sha256": tree_sha256(megatron),
            "draft_path": str(draft),
            "draft_sha256": export["manifest"]["model_sha256"],
            "draft_state_sha256": export["state_sha256"],
            "draft_rank_count": export["rank_count"],
            "optimizer_step": update,
            "scheduler_state": self.runtime["scheduler_state"],
            "scheduler_num_steps": self.runtime["after_num_steps"],
            "policy_lr": self.runtime["policy_lr"],
            "dflash_lr": self.runtime["dflash_lr"],
            "rng_state_sha256": self.runtime["rng_state_sha256_by_rank"],
            "runtime_rows": self.runtime["rank_rows"],
            "cursor_path": str(cursor),
            "cursor_sha256": file_sha256(cursor),
        }

    def publish_draft(self, path):
        return ray.get(self.manager.update_draft_weights_from_disk.remote(
            model_path=path, load_format="auto", recapture_cuda_graph=True, flush_cache=True
        ))

    def draft_canary(self):
        return canary(self.engine_urls, f"draft-{self.next_pair['draft']}-target-{self.source_pair['actor']}")

    def publish_target(self):
        return [{"success": True, "rank_result": value} for value in self.actor.update_weights()]

    def pair_canary(self):
        return canary(self.engine_urls, f"pair-{self.next_pair['actor']}-{self.next_pair['draft']}")

    def _publish_target_from_disk(self, model_path: str):
        engines, *_ = ray.get(self.manager.get_updatable_engines_and_lock.remote())
        return ray.get([
            engine.update_weights_from_disk.remote(
                model_path=model_path, load_format="auto", weight_version=f"rollback-{self.source_pair['actor']}"
            )
            for engine in engines
        ])

    def rollback_pair(self, source_pair):
        result = {
            "actor": self._publish_target_from_disk(source_pair["actor_path"]),
            "draft": ray.get(self.manager.update_draft_weights_from_disk.remote(
                model_path=source_pair["draft_path"], load_format="auto", recapture_cuda_graph=True, flush_cache=True
            )),
        }
        if not acknowledgements_ok(result):
            raise RuntimeError(f"D6-C rollback was not acknowledged: {result}")
        return result

    def rollback_canary(self):
        return canary(self.engine_urls, f"rollback-{self.source_pair['actor']}-{self.source_pair['draft']}")


def _initialize_genesis(actor, manager, engine_urls, runtime_rows) -> dict:
    if STATE_ROOT.exists() or OUTPUT_ROOT.exists():
        raise RuntimeError("D6-C stage1 refuses an existing output or state directory")
    OUTPUT_ROOT.mkdir(parents=True)
    (OUTPUT_ROOT / "pairs").mkdir()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    ray.get(manager.load.remote(0))
    actor.save_model(0, force_sync=True)
    ray.get(manager.save.remote(0))
    draft_export = actor.export_dflash_bundle(str(D5_D1), str(OUTPUT_ROOT / "pairs/D1"))
    actor_hf = OUTPUT_ROOT / "pairs/actor_iter_0"
    cursor = OUTPUT_ROOT / "rollout/global_dataset_state_dict_0.pt"
    steps = {int(row["scheduler_num_steps"]) for row in runtime_rows}
    if steps != {2048}:
        raise RuntimeError(f"D6-C genesis expected scheduler step 2048, got {steps}")
    source_d5 = load_active_committed_pair(D5_REPORT / "joint_state")
    if source_d5["pair"] != {"actor": "A1", "draft": "D1"}:
        raise RuntimeError(f"unexpected D5 source pair: {source_d5['pair']}")
    checkpoint = {
        "update_successful": True,
        "amp_overflow": False,
        "rollout_id": 0,
        "actor_path": str(actor_hf),
        "actor_sha256": tree_sha256(actor_hf),
        "megatron_path": str(OUTPUT_ROOT / "iter_0000000"),
        "megatron_sha256": tree_sha256(OUTPUT_ROOT / "iter_0000000"),
        "draft_path": str(OUTPUT_ROOT / "pairs/D1"),
        "draft_sha256": draft_export["manifest"]["model_sha256"],
        "draft_state_sha256": draft_export["state_sha256"],
        "optimizer_step": 1,
        "scheduler_num_steps": 2048,
        "scheduler_state": runtime_rows[0]["scheduler_state"],
        "rng_state_sha256": {str(row["rank"]): row["rng_state_sha256"] for row in runtime_rows},
        "cursor_path": str(cursor),
        "cursor_sha256": file_sha256(cursor),
    }
    manifest_path = STATE_ROOT / "updates/u000001/pair_manifest.json"
    manifest = {
        "schema_version": 1,
        "status": "committed",
        "update": 1,
        "source": str(D5_REPORT / "joint_state/updates/u000001/pair_manifest.json"),
        "pair": {"actor": "A1", "draft": "D1"},
        "checkpoint": checkpoint,
        "training_contract": frozen_contract(),
        "events": [{"event": "genesis_canary", "result": canary(engine_urls, "genesis-A1-D1")}],
    }
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(STATE_ROOT / "active_pair.json", {
        "schema_version": 1, "status": "committed", "update": 1, "manifest": str(manifest_path)
    })
    return manifest


def _verify_resume(stage: str, actor, manager, engine_urls, runtime_rows) -> dict:
    manifest = load_active_committed_pair(STATE_ROOT)
    expected_update = 3 if stage == "stage2" else 1
    if int(manifest["update"]) != expected_update:
        raise RuntimeError(f"{stage} expected committed update {expected_update}, got {manifest['update']}")
    checkpoint = manifest["checkpoint"]
    expected_rollout = 2 if stage == "stage2" else 0
    if int(checkpoint["rollout_id"]) != expected_rollout:
        raise RuntimeError(f"resume rollout mismatch: {checkpoint['rollout_id']}")
    ray.get(manager.load.remote(expected_rollout))
    steps = {int(row["scheduler_num_steps"]) for row in runtime_rows}
    if steps != {int(checkpoint["scheduler_num_steps"])}:
        raise RuntimeError(f"scheduler resume mismatch: {steps}")
    observed_rng = {str(row["rank"]): row["rng_state_sha256"] for row in runtime_rows}
    if observed_rng != checkpoint["rng_state_sha256"]:
        raise RuntimeError("RNG resume mismatch")
    if file_sha256(checkpoint["cursor_path"]) != checkpoint["cursor_sha256"]:
        raise RuntimeError("dataset cursor checksum mismatch")
    resume_gate = {
        "status": "PASS",
        "stage": stage,
        "loaded_pair": manifest["pair"],
        "scheduler_num_steps": next(iter(steps)),
        "optimizer_scheduler_rng_restored": True,
        "dataset_cursor_restored": True,
        "canary": canary(engine_urls, f"recovered-{manifest['pair']['actor']}-{manifest['pair']['draft']}"),
    }
    atomic_write_json(REPORT_ROOT / f"{stage.upper()}_RECOVERY_GATE.json", resume_gate)
    return manifest


def run_stage(args, stage: str) -> None:
    configure_logger()
    placement_groups = create_placement_groups(args)
    init_tracking(args)
    manager = None
    try:
        manager, _ = create_rollout_manager(args, placement_groups["rollout"])
        actor, critic = create_training_models(args, placement_groups, manager)
        if critic is not None:
            raise RuntimeError("D6-C does not use a critic")
        expected_start = 1 if stage == "stage1" else 3
        if args.start_rollout_id != expected_start:
            raise RuntimeError(f"{stage} expected start rollout {expected_start}, got {args.start_rollout_id}")
        actor.update_weights()
        engine_urls = ray.get(manager.get_updatable_engine_urls.remote())
        runtime_rows = actor.get_joint_runtime_state()
        if stage == "stage1":
            source_manifest = _initialize_genesis(actor, manager, engine_urls, runtime_rows)
        else:
            source_manifest = _verify_resume(stage, actor, manager, engine_urls, runtime_rows)

        stage_rows = []
        for rollout_id in stage_rollout_ids(stage):
            source_pair, next_pair = pair_names(rollout_id)
            if source_manifest["pair"] != source_pair:
                raise RuntimeError(f"source pair mismatch: {source_manifest['pair']} != {source_pair}")
            source_canary = canary(engine_urls, f"source-{source_pair['actor']}-{source_pair['draft']}")
            before = actor.get_joint_runtime_state()
            rollout_started = time.perf_counter()
            rollout_data = ray.get(manager.generate.remote(rollout_id))
            rollout_s = time.perf_counter() - rollout_started
            train_started = time.perf_counter()
            ray.get(actor.async_train(rollout_id, rollout_data))
            train_s = time.perf_counter() - train_started
            after = actor.get_joint_runtime_state()
            runtime = validate_runtime_transition(before, after)
            hooks = UpdateHooks(actor, manager, engine_urls, rollout_id, runtime, source_pair, next_pair)
            transaction = PairTransaction(
                state_root=STATE_ROOT,
                update=pair_update(rollout_id),
                source_pair={**source_pair, **{
                    "actor_path": source_manifest["checkpoint"]["actor_path"],
                    "draft_path": source_manifest["checkpoint"]["draft_path"],
                }},
                next_pair=next_pair,
                frozen_contract=frozen_contract(),
                hooks=hooks,
            )
            publish_started = time.perf_counter()
            manifest = transaction.execute()
            publish_s = time.perf_counter() - publish_started
            row = {
                "status": "PASS",
                "stage": stage,
                "rollout_id": rollout_id,
                "pair_update": pair_update(rollout_id),
                "source_pair": source_pair,
                "pair": manifest["pair"],
                "source_canary": source_canary,
                "rollout_s": rollout_s,
                "joint_train_s": train_s,
                "checkpoint_export_publish_s": publish_s,
                "end_to_end_s": rollout_s + train_s + publish_s,
                "runtime": runtime,
                "manifest": str(transaction.manifest_path),
            }
            atomic_write_json(REPORT_ROOT / f"UPDATE_{pair_update(rollout_id):03d}.json", row)
            stage_rows.append(row)
            source_manifest = manifest
        atomic_write_json(REPORT_ROOT / f"{stage.upper()}_GATE.json", {
            "status": "PASS", "stage": stage, "updates": stage_rows, "final_pair": source_manifest["pair"]
        })
    finally:
        if manager is not None:
            ray.get(manager.dispose.remote())
        finish_tracking(args)


if __name__ == "__main__":
    parsed = parse_args()
    selected_stage = os.environ.get("D6_C_STAGE")
    if selected_stage not in ("stage1", "stage2"):
        raise RuntimeError(f"D6_C_STAGE must be stage1 or stage2, got {selected_stage!r}")
    run_stage(parsed, selected_stage)
