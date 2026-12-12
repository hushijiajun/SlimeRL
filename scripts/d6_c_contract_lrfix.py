"""Frozen rollout/update numbering for the D6-C two-stage run."""

from __future__ import annotations


def stage_rollout_ids(stage: str) -> tuple[int, int]:
    if stage == "stage1":
        return (1, 2)
    if stage == "stage2":
        return (3, 4)
    raise ValueError(f"unknown D6-C stage: {stage}")


def pair_update(rollout_id: int) -> int:
    if rollout_id not in (1, 2, 3, 4):
        raise ValueError(f"D6-C rollout id must be 1..4, got {rollout_id}")
    return rollout_id + 1


def pair_names(rollout_id: int) -> tuple[dict[str, str], dict[str, str]]:
    update = pair_update(rollout_id)
    return (
        {"actor": f"A{update - 1}", "draft": f"D{update - 1}"},
        {"actor": f"A{update}", "draft": f"D{update}"},
    )

