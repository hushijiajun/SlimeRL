from __future__ import annotations

from typing import Any


class JointBarrierError(ValueError):
    pass


_PUBLISH_ORDER = (
    "draft",
    "draft_canary",
    "target",
    "pair_canary",
    "pair_commit",
)


def validate_jpt1_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1 or config.get("phase") != "JPT-1":
        raise JointBarrierError("JPT-1 schema and phase are required")
    if config.get("resources") != {
        "actor_gpus": [0, 1, 2, 3],
        "rollout_gpus": [4, 5, 6],
        "shadow_gpu": 7,
    }:
        raise JointBarrierError("JPT-1 requires the 4+3+1 GPU layout")
    rollout = config["rollout"]
    expected = int(rollout["prompt_groups"]) * int(rollout["responses_per_prompt"])
    if expected != int(rollout["expected_responses"]):
        raise JointBarrierError("expected response count does not match prompt groups")
    if rollout.get("dynamic_sampling") is not False:
        raise JointBarrierError("dynamic sampling must be disabled for JPT-1")
    versions = config["versions"]
    if versions["teacher"] != versions["actor_source"]:
        raise JointBarrierError("teacher must match rollout actor")
    if tuple(config["publish"]["order"]) != _PUBLISH_ORDER:
        raise JointBarrierError("JPT-1 publish order must be draft-first")
    if config["publish"].get("require_all_engine_acks") is not True:
        raise JointBarrierError("all rollout engines must acknowledge publication")
    return {
        "status": "PASS",
        "expected_responses": expected,
        "actor_source": versions["actor_source"],
        "draft_source": versions["draft_source"],
    }


def build_joint_barrier(
    *,
    rollout: dict[str, Any],
    actor: dict[str, Any],
    draft: dict[str, Any],
    expected_responses: int,
) -> dict[str, Any]:
    if rollout.get("status") != "complete":
        raise JointBarrierError("rollout is not complete")
    if int(rollout.get("record_count", -1)) != expected_responses:
        raise JointBarrierError("rollout record count mismatch")
    if not rollout.get("manifest_sha256"):
        raise JointBarrierError("rollout manifest hash is required")
    if actor.get("status") != "ready" or not actor.get("checkpoint"):
        raise JointBarrierError("actor branch is not ready")
    if draft.get("status") != "validated" or not draft.get("bundle"):
        raise JointBarrierError("draft branch is not validated")
    if actor.get("source_version") != rollout.get("actor_version"):
        raise JointBarrierError("actor source does not match rollout actor")
    if draft.get("teacher_version") != rollout.get("actor_version"):
        raise JointBarrierError("draft teacher version does not match rollout actor")
    if draft.get("source_version") != rollout.get("draft_version"):
        raise JointBarrierError("draft source does not match rollout draft")
    return {
        "schema_version": 1,
        "status": "ready_to_publish",
        "version": 0,
        "events": [],
        "rollout_manifest_sha256": rollout["manifest_sha256"],
        "source": {
            "actor": rollout["actor_version"],
            "draft": rollout["draft_version"],
        },
        "pair": {
            "actor": actor["candidate_version"],
            "draft": draft["candidate_version"],
        },
        "artifacts": {
            "actor_checkpoint": actor["checkpoint"],
            "draft_bundle": draft["bundle"],
        },
    }


def record_publish_transition(
    state: dict[str, Any],
    event: str,
    *,
    expected_version: int,
) -> dict[str, Any]:
    version = int(state["version"])
    if version != expected_version:
        raise JointBarrierError(
            f"stale publish version: expected={expected_version} actual={version}"
        )
    events = list(state.get("events", []))
    if len(events) >= len(_PUBLISH_ORDER):
        raise JointBarrierError("publish state is already committed")
    expected_event = _PUBLISH_ORDER[len(events)]
    if event != expected_event:
        raise JointBarrierError(f"expected {expected_event}, got {event}")
    updated = dict(state)
    updated["events"] = events + [event]
    updated["version"] = version + 1
    updated["status"] = "committed" if event == "pair_commit" else "publishing"
    return updated
