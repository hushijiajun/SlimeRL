from __future__ import annotations

from copy import deepcopy
from typing import Any


class PersistentWorkerError(ValueError):
    pass


def _require_identity(state: dict[str, Any], *, pid: int, boot_id: str) -> None:
    if int(state["pid"]) != int(pid) or state["boot_id"] != boot_id:
        raise PersistentWorkerError("persistent worker identity changed")


def validate_jpt2_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != 1 or config.get("phase") != "JPT-2":
        raise PersistentWorkerError("JPT-2 schema and phase are required")
    if config.get("resources") != {
        "actor_gpus": [0, 1, 2, 3],
        "rollout_gpus": [4, 5, 6],
        "shadow_gpu": 7,
    }:
        raise PersistentWorkerError("JPT-2 requires the 4+3+1 GPU layout")
    worker = config.get("persistent_worker", {})
    if int(worker.get("candidate_count", 0)) != 3:
        raise PersistentWorkerError("JPT-2 requires exactly three candidates")
    if worker.get("restart_between_candidates") is not False:
        raise PersistentWorkerError("SpecForge main process must not restart")
    for key in ("keep_teacher_loaded", "keep_optimizer_loaded", "keep_scheduler_loaded"):
        if worker.get(key) is not True:
            raise PersistentWorkerError(f"{key} must be true")
    return {"status": "PASS", "candidate_count": 3}


def start_worker(
    *,
    pid: int,
    boot_id: str,
    teacher_version: str,
    draft_version: str,
    optimizer_step: int,
    scheduler_step: int,
) -> dict[str, Any]:
    if optimizer_step != scheduler_step:
        raise PersistentWorkerError("optimizer and scheduler clocks differ")
    return {
        "schema_version": 1,
        "status": "idle",
        "pid": int(pid),
        "boot_id": boot_id,
        "worker_start_count": 1,
        "teacher_version": teacher_version,
        "teacher_versions": [teacher_version],
        "active_draft_version": draft_version,
        "candidate_versions": [],
        "optimizer_step": int(optimizer_step),
        "scheduler_step": int(scheduler_step),
        "active_window": None,
        "events": [],
    }


def begin_window(
    state: dict[str, Any],
    *,
    update: int,
    actor_version: str,
    draft_version: str,
    pid: int,
    boot_id: str,
) -> dict[str, Any]:
    _require_identity(state, pid=pid, boot_id=boot_id)
    if state["status"] != "idle" or state.get("active_window") is not None:
        raise PersistentWorkerError("worker is not idle")
    if state["teacher_version"] != actor_version:
        raise PersistentWorkerError("teacher version does not match rollout actor")
    if state["active_draft_version"] != draft_version:
        raise PersistentWorkerError("draft source breaks committed version chain")
    updated = deepcopy(state)
    updated["status"] = "training"
    updated["active_window"] = {
        "update": int(update),
        "actor_version": actor_version,
        "draft_version": draft_version,
        "optimizer_step_before": int(state["optimizer_step"]),
        "scheduler_step_before": int(state["scheduler_step"]),
    }
    updated["events"].append({"event": "window_begin", **updated["active_window"]})
    return updated


def complete_candidate(
    state: dict[str, Any],
    *,
    update: int,
    candidate_version: str,
    optimizer_step: int,
    scheduler_step: int,
    pid: int,
    boot_id: str,
) -> dict[str, Any]:
    _require_identity(state, pid=pid, boot_id=boot_id)
    window = state.get("active_window")
    if state["status"] != "training" or not window or int(window["update"]) != int(update):
        raise PersistentWorkerError("candidate does not match active window")
    before = int(window["optimizer_step_before"])
    if int(optimizer_step) <= before:
        raise PersistentWorkerError("optimizer clock reset or did not advance")
    if int(scheduler_step) != int(optimizer_step):
        raise PersistentWorkerError("scheduler clock does not match optimizer clock")
    expected = f"D{len(state['candidate_versions']) + 1}"
    if candidate_version != expected:
        raise PersistentWorkerError("candidate version breaks monotonic draft chain")
    updated = deepcopy(state)
    updated["status"] = "idle"
    updated["active_window"] = None
    updated["active_draft_version"] = candidate_version
    updated["candidate_versions"].append(candidate_version)
    updated["optimizer_step"] = int(optimizer_step)
    updated["scheduler_step"] = int(scheduler_step)
    updated["events"].append(
        {
            "event": "candidate_complete",
            "update": int(update),
            "candidate_version": candidate_version,
            "optimizer_step": int(optimizer_step),
            "scheduler_step": int(scheduler_step),
        }
    )
    return updated


def sync_teacher(
    state: dict[str, Any],
    *,
    from_version: str,
    to_version: str,
    checksum: str,
    pid: int,
    boot_id: str,
) -> dict[str, Any]:
    _require_identity(state, pid=pid, boot_id=boot_id)
    if state["status"] != "idle":
        raise PersistentWorkerError("teacher sync requires an idle worker")
    if state["teacher_version"] != from_version:
        raise PersistentWorkerError("teacher sync source is stale")
    if not checksum:
        raise PersistentWorkerError("teacher checksum is required")
    updated = deepcopy(state)
    updated["teacher_version"] = to_version
    updated["teacher_versions"].append(to_version)
    updated["events"].append(
        {
            "event": "teacher_sync",
            "from_version": from_version,
            "to_version": to_version,
            "checksum": checksum,
        }
    )
    return updated
