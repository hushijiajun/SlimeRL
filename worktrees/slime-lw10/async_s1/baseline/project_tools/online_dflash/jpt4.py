from __future__ import annotations

from typing import Any, Iterable


class JPT4ConfigError(ValueError):
    pass


PUBLISH_ORDER = ("draft", "draft_canary", "target", "pair_canary", "pair_commit")


def build_schedule(*, actor_updates: int, draft_update_interval: int) -> list[dict[str, Any]]:
    if actor_updates <= 0 or draft_update_interval <= 0:
        raise JPT4ConfigError("update counts and interval must be positive")
    schedule = []
    active_draft = 0
    for update in range(actor_updates):
        train_draft = update % draft_update_interval == 0
        publish_draft = (update + 1) % draft_update_interval == 0
        draft_source_update = update if train_draft else None
        draft_publish_source_update = update - draft_update_interval + 1 if publish_draft else None
        source_draft = active_draft
        if publish_draft:
            active_draft += 1
        schedule.append({
            "update": update,
            "source_pair": {"actor": f"A{update}", "draft": f"D{source_draft}"},
            "teacher_version": f"A{update}",
            "train_draft": train_draft,
            "consume_rollout_for_draft": train_draft,
            "draft_source_update": draft_source_update,
            "publish_draft": publish_draft,
            "draft_publish_source_update": draft_publish_source_update,
            "next_pair": {"actor": f"A{update + 1}", "draft": f"D{active_draft}"},
        })
    return schedule


def validate_jpt4_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1 or config.get("phase") != "JPT-4":
        raise JPT4ConfigError("JPT-4 schema and phase are required")
    expected_resources = {"actor_gpus": [0, 1, 2, 3], "rollout_gpus": [4, 5, 6], "shadow_gpu": 7}
    if config.get("resources") != expected_resources:
        raise JPT4ConfigError("JPT-4 requires the 4+3+1 GPU layout")
    run, rollout, shadow = config.get("run", {}), config.get("rollout", {}), config.get("shadow", {})
    updates, interval = int(run.get("actor_updates", 0)), int(run.get("draft_update_interval", 0))
    profile = run.get("profile", "gate6")
    expected_updates = {"gate6": 6, "long512": 512}
    if profile not in expected_updates:
        raise JPT4ConfigError(f"unsupported JPT-4 run profile: {profile}")
    if updates != expected_updates[profile] or interval != 2:
        raise JPT4ConfigError(
            f"JPT-4 {profile} requires {expected_updates[profile]} actor updates and draft interval 2"
        )
    expected = int(rollout.get("prompt_groups", 0)) * int(rollout.get("responses_per_prompt", 0))
    if expected != 1152 or int(rollout.get("expected_responses", -1)) != expected:
        raise JPT4ConfigError("JPT-4 requires exactly 144x8=1152 responses")
    if rollout.get("dynamic_sampling") is not False or int(rollout.get("max_response_length", 0)) != 8192:
        raise JPT4ConfigError("dynamic sampling must be off and max response length must be 8192")
    required = (
        shadow.get("length_policy") == "full_response_dynamic",
        int(shadow.get("num_anchors", 0)) == 128,
        int(shadow.get("batch_size", 0)) == 1,
        int(shadow.get("max_steps_per_window", 0)) == 1024,
        int(shadow.get("train_prompt_groups", 0)) == 128,
        int(shadow.get("valid_prompt_groups", 0)) == 16,
    )
    if not all(required):
        raise JPT4ConfigError("JPT-4 shadow scale or full-response policy mismatch")
    if shadow.get("loss_type") != "dflash":
        raise JPT4ConfigError("JPT-4 requires loss_type=dflash")
    if float(shadow.get("loss_decay_gamma", -1)) != 7.0:
        raise JPT4ConfigError("JPT-4 requires loss_decay_gamma=7")
    distribution_loss = shadow.get("distribution_loss", "none")
    distribution_weight = float(shadow.get("distribution_weight", 0.0))
    distribution_temperature = float(shadow.get("distribution_temperature", 1.0))
    if distribution_loss not in {"none", "tv"}:
        raise JPT4ConfigError("unsupported shadow distribution_loss")
    if distribution_loss == "none" and distribution_weight != 0.0:
        raise JPT4ConfigError("distribution_weight must be 0 without TV")
    if distribution_loss == "tv" and not 0.0 < distribution_weight <= 1.0:
        raise JPT4ConfigError("TV distribution_weight must be in (0, 1]")
    if distribution_temperature <= 0.0:
        raise JPT4ConfigError("distribution_temperature must be positive")
    if distribution_loss == "tv" and int(shadow.get("objective_chunk_blocks", 0)) <= 0:
        raise JPT4ConfigError("TV requires positive objective_chunk_blocks")
    if tuple(config.get("publish", {}).get("order", ())) != PUBLISH_ORDER:
        raise JPT4ConfigError("JPT-4 requires draft-first publish order")
    if config.get("publish", {}).get("require_all_engine_acks") is not True:
        raise JPT4ConfigError("all engines must acknowledge publication")
    if profile == "long512":
        probe = config.get("cheap_drift_probe", {})
        paths = config.get("paths", {})
        if probe.get("enabled") is not True or not 1 <= int(probe.get("workers", 0)) <= 32:
            raise JPT4ConfigError("long512 requires the per-update cheap drift probe")
        if probe.get("config_path") != paths.get("cheap_probe_config"):
            raise JPT4ConfigError("cheap drift probe config path mismatch")
        retention = config.get("checkpoint_retention", {})
        if retention != {
            "pinned_logical_updates": [0, 1, 3, 16],
            "interval_updates": 32,
            "terminal_update": 512,
            "keep_latest_count": 2,
        }:
            raise JPT4ConfigError("long512 checkpoint retention policy mismatch")
    draft_retention = config.get("draft_retention")
    if draft_retention is not None:
        expected_draft_retention = {
            "pinned_published_actor_updates": [2, 16],
            "interval_actor_updates": 32,
            "terminal_actor_update": 512,
            "keep_latest_bundles": 2,
            "delete_train_after_commit": True,
            "delete_teacher_after_commit": True,
        }
        if draft_retention != expected_draft_retention:
            raise JPT4ConfigError("JPT-4 drafter retention policy mismatch")
    sources = [row["update"] for row in build_schedule(actor_updates=updates, draft_update_interval=interval) if row["train_draft"]]
    return {
        "status": "PASS", "actor_updates": updates, "draft_source_updates": sources,
        "draft_optimizer_steps": len(sources) * int(shadow["max_steps_per_window"]),
    }


def next_recovery_update(states: Iterable[dict[str, Any]], *, actor_updates: int) -> int:
    committed = sorted(int(row["update"]) for row in states if row.get("status") == "committed")
    if committed != list(range(len(committed))):
        raise JPT4ConfigError("committed updates are non-contiguous")
    if len(committed) > actor_updates:
        raise JPT4ConfigError("committed update exceeds run length")
    return len(committed)
