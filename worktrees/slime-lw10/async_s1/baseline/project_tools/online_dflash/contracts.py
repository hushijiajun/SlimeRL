from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


class CandidateStateError(ValueError):
    pass


class TokenIdentityError(ValueError):
    pass


_CANDIDATE_TRANSITIONS = {
    "prepared": {"training", "rejected"},
    "training": {"trained", "rejected"},
    "trained": {"validated", "rejected"},
    "validated": {"active", "rejected"},
    "active": {"superseded"},
    "rejected": set(),
    "superseded": set(),
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def manifest_sha256(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(manifest)).hexdigest()


def build_rollout_manifest(
    *,
    update: int,
    actor_version: str,
    draft_version: str,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    if update < 0:
        raise ValueError("rollout update must be non-negative")
    if not actor_version or not draft_version:
        raise ValueError("actor and draft versions are required")
    if not samples:
        raise ValueError("rollout samples must not be empty")
    sample_ids = [str(row["sample_id"]) for row in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("rollout sample IDs must be unique")
    return {
        "schema_version": 1,
        "rollout_update": update,
        "actor_version": actor_version,
        "draft_version": draft_version,
        "record_count": len(samples),
        "response_token_count": sum(len(row["response_tokens"]) for row in samples),
        "samples_sha256": hashlib.sha256(_canonical_json(samples)).hexdigest(),
        "complete": True,
    }


def deterministic_group_split(
    rows: Iterable[dict[str, Any]],
    *,
    valid_groups: int,
    seed: int,
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for row in rows:
        prompt_id = str(row["prompt_id"])
        groups.setdefault(prompt_id, []).append(str(row["sample_id"]))
    if valid_groups <= 0 or valid_groups >= len(groups):
        raise ValueError("valid_groups must leave at least one train group")

    ranked = sorted(
        groups,
        key=lambda prompt_id: (
            hashlib.sha256(f"{seed}:{prompt_id}".encode()).hexdigest(),
            prompt_id,
        ),
    )
    valid = set(ranked[:valid_groups])
    train_prompt_ids = sorted(set(groups) - valid)
    valid_prompt_ids = sorted(valid)
    return {
        "train_prompt_ids": train_prompt_ids,
        "valid_prompt_ids": valid_prompt_ids,
        "train_sample_ids": sorted(
            sample_id
            for prompt_id in train_prompt_ids
            for sample_id in groups[prompt_id]
        ),
        "valid_sample_ids": sorted(
            sample_id
            for prompt_id in valid_prompt_ids
            for sample_id in groups[prompt_id]
        ),
    }


def choose_segment_window(
    *,
    total_tokens: int,
    max_length: int,
    sample_id: str,
    update: int,
    force_cycle: bool = False,
) -> dict[str, int | str]:
    if total_tokens < 0 or max_length <= 0:
        raise ValueError("token lengths must be non-negative and max_length positive")
    if total_tokens <= max_length:
        return {"start": 0, "end": total_tokens, "window_type": "full"}
    if force_cycle:
        choice = update % 3
    else:
        digest = hashlib.sha256(f"{sample_id}:{update}".encode()).digest()
        choice = digest[0] % 3
    if choice == 0:
        start, window_type = 0, "prefix"
    elif choice == 1:
        start, window_type = (total_tokens - max_length) // 2, "middle"
    else:
        start, window_type = total_tokens - max_length, "suffix"
    return {"start": start, "end": start + max_length, "window_type": window_type}


def validate_token_identity(original: Iterable[int], reconstructed: Iterable[int]) -> bool:
    expected = [int(token) for token in original]
    actual = [int(token) for token in reconstructed]
    if len(expected) != len(actual):
        raise TokenIdentityError(
            f"token length mismatch: original={len(expected)} reconstructed={len(actual)}"
        )
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        if left != right:
            raise TokenIdentityError(
                f"token mismatch at index {index}: original={left} reconstructed={right}"
            )
    return True


def transition_candidate(
    state: dict[str, Any],
    new_status: str,
    *,
    expected_version: int,
) -> dict[str, Any]:
    version = int(state["version"])
    if version != expected_version:
        raise CandidateStateError(
            f"stale candidate version: expected={expected_version} actual={version}"
        )
    current = str(state["status"])
    if new_status not in _CANDIDATE_TRANSITIONS.get(current, set()):
        raise CandidateStateError(f"invalid candidate transition: {current}->{new_status}")
    updated = dict(state)
    updated["status"] = new_status
    updated["version"] = version + 1
    return updated


def recovery_action(state: dict[str, Any]) -> str:
    if state.get("pair") == "committed":
        return "start_next_update"
    if state.get("draft_switched") and not state.get("target_switched"):
        return "rollback_draft_then_publish"
    if state.get("actor") == "ready" and state.get("draft") == "ready":
        return "rerun_gate_and_publish"
    if state.get("rollout") == "complete" and state.get("actor") == "ready":
        return "resume_draft_only"
    if state.get("rollout") == "complete":
        return "resume_branches"
    return "redo_rollout"


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)

