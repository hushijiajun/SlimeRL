#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import os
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


ROOT = __import__("slimerl_paths").root_path('')
CONFIG_PATH = ROOT / "configs/experiments/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930.json"
REPORT_ROOT = ROOT / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
STATE_ROOT = REPORT_ROOT / "joint_state"
OUTPUT_ROOT = ROOT / "outputs/experiments/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
D0 = ROOT / "checkpoints/draft/Qwen3-8B-DFlash-lrx"
A0 = ROOT / "checkpoints/hf/Qwen3-8B"
D1 = OUTPUT_ROOT / "pairs/D1"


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
        digest.update(str(item.relative_to(root)).encode("utf-8"))
        digest.update(str(item.stat().st_size).encode("ascii"))
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def canary(engine_urls: list[str], label: str) -> list[dict[str, Any]]:
    if len(engine_urls) != 4 or any(not url for url in engine_urls):
        raise RuntimeError(f"D5 requires four active rollout engines, got {engine_urls}")
    payload = {
        "text": "D5 atomic actor and DFlash pair canary: compute 17 + 25.",
        "sampling_params": {
            "max_new_tokens": 24,
            "temperature": 0.0,
            "skip_special_tokens": False,
        },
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
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "config_path": str(CONFIG_PATH),
        "config_sha256": file_sha256(CONFIG_PATH),
        "loss_weight_lambda": config["draft"]["loss_weight_lambda"],
        "scheduler": {
            "schema_version": 1,
            "style": "constant",
            "warmup_updates": 0,
            "horizon_updates": 512,
            "policy": {"initial_lr": 1e-6, "max_lr": 1e-6, "min_lr": 1e-6},
            "dflash": {"initial_lr": 1.5e-4, "max_lr": 1.5e-4, "min_lr": 1.5e-4},
        },
    }


def validate_runtime_rows(before: list[dict], after: list[dict]) -> dict[str, Any]:
    if len(before) != 4 or len(after) != 4:
        raise RuntimeError("D5 requires four actor rank runtime rows")
    before_by_rank = {row["rank"]: row for row in before}
    after_by_rank = {row["rank"]: row for row in after}
    if set(before_by_rank) != set(after_by_rank) or len(after_by_rank) != 4:
        raise RuntimeError("actor rank runtime rows are incomplete")
    before_steps = {row["scheduler_num_steps"] for row in before}
    after_steps = {row["scheduler_num_steps"] for row in after}
    if len(before_steps) != 1 or len(after_steps) != 1 or min(after_steps) <= max(before_steps):
        raise RuntimeError(f"joint scheduler did not advance: {before_steps} -> {after_steps}")
    policy_lrs = {
        value for row in after for value in row["lrs"]["policy"]
    }
    dflash_lrs = {
        value for row in after for value in row["lrs"]["dflash"]
    }
    if policy_lrs != {1e-6} or dflash_lrs != {1.5e-4}:
        raise RuntimeError(f"unexpected constant LRs: policy={policy_lrs}, dflash={dflash_lrs}")
    if not all(math.isfinite(value) for value in policy_lrs | dflash_lrs):
        raise RuntimeError("non-finite LR observed")
    return {
        "before_num_steps": before_steps.pop(),
        "after_num_steps": after_steps.pop(),
        "policy_lr": 1e-6,
        "dflash_lr": 1.5e-4,
        "rng_state_sha256_by_rank": {
            str(rank): after_by_rank[rank]["rng_state_sha256"] for rank in sorted(after_by_rank)
        },
        "scheduler_state": after_by_rank[0]["scheduler_state"],
    }


class RealHooks:
    def __init__(self, actor, manager, engine_urls, before_state, after_state):
        self.actor = actor
        self.manager = manager
        self.engine_urls = engine_urls
        self.before_state = before_state
        self.after_state = after_state
        self.runtime = validate_runtime_rows(before_state, after_state)

    def stage_joint_checkpoint(self):
        self.actor.save_model(0, force_sync=True)
        ray.get(self.manager.save.remote(0))
        export = self.actor.export_dflash_bundle(str(D0), str(D1))
        cursor = OUTPUT_ROOT / "rollout/global_dataset_state_dict_0.pt"
        if not cursor.is_file():
            raise RuntimeError(f"dataset cursor was not saved: {cursor}")
        return {
            "update_successful": True,
            "amp_overflow": False,
            "actor_path": str(OUTPUT_ROOT),
            "actor_sha256": tree_sha256(OUTPUT_ROOT / "iter_0000000"),
            "draft_path": str(D1),
            "draft_sha256": export["manifest"]["model_sha256"],
            "draft_state_sha256": export["state_sha256"],
            "draft_rank_count": export["rank_count"],
            "optimizer_step": 1,
            "scheduler_state": self.runtime["scheduler_state"],
            "scheduler_num_steps": self.runtime["after_num_steps"],
            "policy_lr": self.runtime["policy_lr"],
            "dflash_lr": self.runtime["dflash_lr"],
            "rng_state_sha256": self.runtime["rng_state_sha256_by_rank"],
            "cursor_path": str(cursor),
            "cursor_sha256": file_sha256(cursor),
        }

    def publish_draft(self, path):
        return ray.get(
            self.manager.update_draft_weights_from_disk.remote(
                model_path=path,
                load_format="auto",
                recapture_cuda_graph=True,
                flush_cache=True,
            )
        )

    def draft_canary(self):
        return canary(self.engine_urls, "draft-D1-target-A0")

    def publish_target(self):
        result = self.actor.update_weights()
        return [{"success": True, "rank_result": value} for value in result]

    def pair_canary(self):
        return canary(self.engine_urls, "pair-A1-D1")

    def _publish_target_from_disk(self, model_path: str):
        engines, *_ = ray.get(self.manager.get_updatable_engines_and_lock.remote())
        result = ray.get(
            [
                engine.update_weights_from_disk.remote(
                    model_path=model_path,
                    load_format="auto",
                    weight_version="rollback-A0",
                )
                for engine in engines
            ]
        )
        return result

    def rollback_pair(self, source_pair):
        target = self._publish_target_from_disk(source_pair["actor_path"])
        draft = ray.get(
            self.manager.update_draft_weights_from_disk.remote(
                model_path=source_pair["draft_path"],
                load_format="auto",
                recapture_cuda_graph=True,
                flush_cache=True,
            )
        )
        result = {"actor": target, "draft": draft}
        if not acknowledgements_ok(result):
            raise RuntimeError(f"symmetric rollback was not acknowledged: {result}")
        return result

    def rollback_canary(self):
        return canary(self.engine_urls, "rollback-A0-D0")



class ResumePublishHooks(RealHooks):
    """Resume only the atomic publication after a staged optimizer checkpoint."""

    def __init__(self, actor, manager, engine_urls, checkpoint):
        self.actor = actor
        self.manager = manager
        self.engine_urls = engine_urls
        self.checkpoint = dict(checkpoint)

    def stage_joint_checkpoint(self):
        checkpoint = self.checkpoint
        if tree_sha256(OUTPUT_ROOT / "iter_0000000") != checkpoint["actor_sha256"]:
            raise RuntimeError("staged actor checkpoint checksum mismatch")
        draft_manifest = json.loads((D1 / "manifest.json").read_text(encoding="utf-8"))
        if draft_manifest["model_sha256"] != checkpoint["draft_sha256"]:
            raise RuntimeError("staged DFlash bundle checksum mismatch")
        cursor = Path(checkpoint["cursor_path"])
        if file_sha256(cursor) != checkpoint["cursor_sha256"]:
            raise RuntimeError("staged dataset cursor checksum mismatch")
        return checkpoint


def _staged_checkpoint_for_resume() -> dict[str, Any]:
    state_path = STATE_ROOT / "updates/u000001/publish_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    rows = [event["result"] for event in state.get("events", []) if event.get("event") == "joint_checkpoint"]
    if len(rows) != 1 or not rows[0].get("update_successful"):
        raise RuntimeError("resume_publish requires one successful staged joint checkpoint")
    return dict(rows[0])


def run_resume_publish(args) -> None:
    if (STATE_ROOT / "active_pair.json").exists():
        raise RuntimeError("resume_publish refuses an already committed pair")
    if not D1.is_dir():
        raise RuntimeError("resume_publish requires the immutable D1 bundle")
    checkpoint = _staged_checkpoint_for_resume()
    configure_logger()
    placement_groups = create_placement_groups(args)
    init_tracking(args)
    manager = None
    try:
        manager, _ = create_rollout_manager(args, placement_groups["rollout"])
        actor, critic = create_training_models(args, placement_groups, manager)
        if critic is not None or args.start_rollout_id != 1:
            raise RuntimeError(f"D5 resume_publish expected rollout 1, got {args.start_rollout_id}")
        runtime_rows = actor.get_joint_runtime_state()
        scheduler_steps = {row["scheduler_num_steps"] for row in runtime_rows}
        if scheduler_steps != {int(checkpoint["scheduler_num_steps"])}:
            raise RuntimeError(f"staged scheduler mismatch: {scheduler_steps}")
        engine_urls = ray.get(manager.get_updatable_engine_urls.remote())
        source_canary = canary(engine_urls, "resume-source-A0-D0")
        hooks = ResumePublishHooks(actor, manager, engine_urls, checkpoint)
        transaction = PairTransaction(
            state_root=STATE_ROOT,
            update=1,
            source_pair={
                "actor": "A0",
                "draft": "D0",
                "actor_path": str(A0),
                "draft_path": str(D0),
            },
            next_pair={"actor": "A1", "draft": "D1"},
            frozen_contract=frozen_contract(),
            hooks=hooks,
        )
        publish_started = time.perf_counter()
        manifest = transaction.execute()
        atomic_write_json(
            REPORT_ROOT / "D5_REAL_UPDATE.json",
            {
                "status": "PASS",
                "resumed_from_staged_checkpoint": True,
                "source_canary": source_canary,
                "checkpoint_export_publish_s": time.perf_counter() - publish_started,
                "manifest": str(transaction.manifest_path),
                "pair": manifest["pair"],
            },
        )
    finally:
        if manager is not None:
            ray.get(manager.dispose.remote())
        finish_tracking(args)

def run_update(args) -> None:
    if (STATE_ROOT / "active_pair.json").exists() or D1.exists():
        raise RuntimeError("D5 fresh run refuses existing committed pair or D1 bundle")
    configure_logger()
    placement_groups = create_placement_groups(args)
    init_tracking(args)
    manager = None
    try:
        manager, _ = create_rollout_manager(args, placement_groups["rollout"])
        actor, critic = create_training_models(args, placement_groups, manager)
        if critic is not None:
            raise RuntimeError("D5 does not use a critic model")
        if args.start_rollout_id != 0:
            raise RuntimeError(f"D5 fresh run expected rollout 0, got {args.start_rollout_id}")

        actor.update_weights()
        engine_urls = ray.get(manager.get_updatable_engine_urls.remote())
        source_canary = canary(engine_urls, "source-A0-D0")
        before_state = actor.get_joint_runtime_state()

        rollout_started = time.perf_counter()
        rollout_data = ray.get(manager.generate.remote(0))
        rollout_s = time.perf_counter() - rollout_started
        train_started = time.perf_counter()
        ray.get(actor.async_train(0, rollout_data))
        train_s = time.perf_counter() - train_started
        after_state = actor.get_joint_runtime_state()

        hooks = RealHooks(actor, manager, engine_urls, before_state, after_state)
        transaction = PairTransaction(
            state_root=STATE_ROOT,
            update=1,
            source_pair={
                "actor": "A0",
                "draft": "D0",
                "actor_path": str(A0),
                "draft_path": str(D0),
            },
            next_pair={"actor": "A1", "draft": "D1"},
            frozen_contract=frozen_contract(),
            hooks=hooks,
        )
        publish_started = time.perf_counter()
        manifest = transaction.execute()
        publish_s = time.perf_counter() - publish_started
        atomic_write_json(
            REPORT_ROOT / "D5_REAL_UPDATE.json",
            {
                "status": "PASS",
                "source_canary": source_canary,
                "rollout_s": rollout_s,
                "joint_train_s": train_s,
                "checkpoint_export_publish_s": publish_s,
                "manifest": str(transaction.manifest_path),
                "pair": manifest["pair"],
            },
        )
    finally:
        if manager is not None:
            ray.get(manager.dispose.remote())
        finish_tracking(args)


def run_recovery(args) -> None:
    manifest = load_active_committed_pair(STATE_ROOT)
    configure_logger()
    placement_groups = create_placement_groups(args)
    init_tracking(args)
    manager = None
    try:
        manager, _ = create_rollout_manager(args, placement_groups["rollout"])
        actor, critic = create_training_models(args, placement_groups, manager)
        if critic is not None or args.start_rollout_id != 1:
            raise RuntimeError(f"D5 recovery expected committed rollout 1, got {args.start_rollout_id}")
        ray.get(manager.load.remote(0))
        actor.update_weights()
        urls = ray.get(manager.get_updatable_engine_urls.remote())
        rows = actor.get_joint_runtime_state()
        scheduler_steps = {row["scheduler_num_steps"] for row in rows}
        expected_steps = int(manifest["checkpoint"]["scheduler_num_steps"])
        if scheduler_steps != {expected_steps}:
            raise RuntimeError(f"scheduler resume mismatch: {scheduler_steps} != {expected_steps}")
        expected_rng = manifest["checkpoint"]["rng_state_sha256"]
        observed_rng = {str(row["rank"]): row["rng_state_sha256"] for row in rows}
        if observed_rng != expected_rng:
            raise RuntimeError("RNG resume mismatch")
        cursor = Path(manifest["checkpoint"]["cursor_path"])
        if file_sha256(cursor) != manifest["checkpoint"]["cursor_sha256"]:
            raise RuntimeError("dataset cursor checksum mismatch")
        atomic_write_json(
            REPORT_ROOT / "D5_RECOVERY_GATE.json",
            {
                "status": "PASS",
                "loaded_pair": manifest["pair"],
                "start_rollout_id": args.start_rollout_id,
                "scheduler_num_steps": expected_steps,
                "optimizer_scheduler_rng_restored": True,
                "dataset_cursor_restored": True,
                "canary": canary(urls, "recovered-A1-D1"),
            },
        )
    finally:
        if manager is not None:
            ray.get(manager.dispose.remote())
        finish_tracking(args)


if __name__ == "__main__":
    parsed = parse_args()
    mode = os.environ.get("D5_MODE", "run")
    if mode == "recovery":
        run_recovery(parsed)
    elif mode == "resume_publish":
        run_resume_publish(parsed)
    else:
        run_update(parsed)
