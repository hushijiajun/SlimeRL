from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import ray
import requests

from .contracts import atomic_write_json
from .jpt4 import build_schedule, validate_jpt4_config


class JPT4Coordinator:
    def __init__(self, config_path: str):
        self.config = json.loads(Path(config_path).read_text())
        validate_jpt4_config(self.config)
        self.schedule = build_schedule(
            actor_updates=self.config["run"]["actor_updates"],
            draft_update_interval=self.config["run"]["draft_update_interval"],
        )
        self.root = Path(self.config["paths"]["report_root"]) / "joint_state"
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.root / "schedule.json", {"status": "PASS", "updates": self.schedule})
        active = self.root / "active_pair.json"
        if active.is_file():
            payload = json.loads(active.read_text())
            self.active_draft_path = Path(payload["draft_bundle"])
        else:
            self.active_draft_path = Path(self.config["paths"]["official_draft"])
        probe = self.config.get("cheap_drift_probe", {})
        self.cheap_probe_config = None
        if probe.get("enabled"):
            config_path = Path(probe["config_path"])
            self.cheap_probe_config = json.loads(config_path.read_text())

    def prepare_initial_pair(self, rollout_manager: Any) -> None:
        active = self.root / "active_pair.json"
        logical_update = 0
        if not active.is_file():
            logical_update = 0
        else:
            payload = json.loads(active.read_text())
            logical_update = int(payload["update"])
            result = ray.get(rollout_manager.update_draft_weights_from_disk.remote(
                model_path=str(self.active_draft_path), load_format="auto",
                recapture_cuda_graph=True, flush_cache=True,
            ))
            if not self._ack_ok(result):
                raise RuntimeError(f"resume draft restore was not acknowledged: {result}")
        if self.cheap_probe_config is not None:
            urls = ray.get(rollout_manager.get_updatable_engine_urls.remote())
            self._run_cheap_probe(urls, logical_update)

    def _state_path(self, update: int) -> Path:
        return self.root / "updates" / f"u{update:06d}" / "publish_state.json"

    @staticmethod
    def _ack_ok(value: Any) -> bool:
        if isinstance(value, dict):
            return value.get("success") is not False and all(JPT4Coordinator._ack_ok(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return bool(value) and all(JPT4Coordinator._ack_ok(v) for v in value)
        return True

    @staticmethod
    def _canary(urls: list[str], label: str) -> list[dict[str, Any]]:
        payload = {
            "text": "JPT-4 version-aligned pair canary: compute 17 + 25.",
            "sampling_params": {"max_new_tokens": 24, "temperature": 0.0, "skip_special_tokens": False},
        }
        rows = []
        for url in urls:
            response = requests.post(url.rstrip("/") + "/generate", json=payload, timeout=240)
            response.raise_for_status()
            body = response.json()
            row = {"url": url, "text": body.get("text", ""), "output_ids": body.get("meta_info", {}).get("output_ids", [])}
            if not (row["text"] or row["output_ids"]):
                raise RuntimeError(f"empty {label} canary from {url}")
            rows.append(row)
        return rows

    @staticmethod
    def _bundle_hash(path: Path) -> str:
        digest = hashlib.sha256()
        for item in sorted(path.glob("*")):
            if item.is_file():
                digest.update(item.name.encode())
                digest.update(str(item.stat().st_size).encode())
        return digest.hexdigest()

    def _wait_draft(self, update: int, timeout_s: int = 10800) -> dict[str, Any]:
        marker = self.root / "updates" / f"u{update:06d}" / "draft_branch.json"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if marker.is_file():
                payload = json.loads(marker.read_text())
                if payload.get("status") == "validated":
                    return payload
                if payload.get("status") == "failed":
                    raise RuntimeError(f"draft branch failed: {payload}")
            time.sleep(10)
        raise TimeoutError(f"timeout waiting for {marker}")

    def _run_cheap_probe(self, urls: list[str], logical_update: int) -> dict[str, Any]:
        if self.cheap_probe_config is None:
            raise RuntimeError("cheap drift probe is not configured")
        if len(urls) != 3:
            raise RuntimeError(f"cheap drift probe expected three rollout engines, got {urls}")
        from formal_fixed_probe_cli import aggregate, score_update

        workers = int(self.config["cheap_drift_probe"]["workers"])
        result = score_update(
            self.cheap_probe_config,
            urls[0],
            logical_update,
            f"u{logical_update:06d}",
            workers,
        )
        aggregate(self.cheap_probe_config)
        return result

    def _prune_actor_checkpoints(self, current_logical_update: int) -> dict[str, Any]:
        policy = self.config.get("checkpoint_retention")
        if not policy:
            return {"status": "disabled", "deleted": [], "failed": [], "retained_logical_updates": []}
        actor_root = Path(self.config["paths"]["actor_output"])
        checkpoints: dict[int, Path] = {}
        for path in actor_root.glob("iter_*"):
            match = re.fullmatch(r"iter_(\d+)", path.name)
            if path.is_dir() and match:
                checkpoints[int(match.group(1)) + 1] = path
        pinned = {int(value) for value in policy["pinned_logical_updates"]}
        interval = int(policy["interval_updates"])
        terminal = int(policy["terminal_update"])
        pinned.update(range(interval, terminal + 1, interval))
        keep_latest = int(policy["keep_latest_count"])
        latest = set(sorted(checkpoints)[-keep_latest:]) if keep_latest else set()
        retained = (set(checkpoints) & pinned) | latest
        deleted: list[int] = []
        failed: list[dict[str, Any]] = []
        for logical_update, path in sorted(checkpoints.items()):
            if logical_update in retained:
                continue
            try:
                shutil.rmtree(path)
                deleted.append(logical_update)
            except Exception as error:
                failed.append({"logical_update": logical_update, "path": str(path), "error": repr(error)})
        return {
            "status": "PASS" if not failed else "WARN",
            "current_logical_update": int(current_logical_update),
            "deleted": deleted,
            "failed": failed,
            "retained_logical_updates": sorted(retained),
        }

    def _prune_draft_artifacts(self, current_logical_update: int) -> dict[str, Any]:
        policy = self.config.get("draft_retention")
        if not policy:
            return {
                "status": "disabled", "deleted": [], "failed": [],
                "retained_source_updates": [], "skipped_uncommitted_source_updates": [],
            }
        draft_root = Path(self.config["paths"]["draft_output"])
        interval = int(self.config["run"]["draft_update_interval"])
        terminal = int(policy["terminal_actor_update"])
        pinned_actor_updates = {int(value) for value in policy["pinned_published_actor_updates"]}
        pinned_actor_updates.update(range(int(policy["interval_actor_updates"]), terminal + 1,
                                          int(policy["interval_actor_updates"])))
        pinned_sources = {actor_update - interval for actor_update in pinned_actor_updates
                          if actor_update >= interval}
        committed: dict[int, Path] = {}
        skipped: list[int] = []
        for work in sorted(draft_root.glob("u[0-9][0-9][0-9][0-9][0-9][0-9]")):
            if not work.is_dir():
                continue
            source_update = int(work.name[1:])
            publish_rollout = source_update + interval - 1
            marker = self.root / "updates" / f"u{publish_rollout:06d}" / "publish_state.json"
            try:
                marker_payload = json.loads(marker.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                marker_payload = {}
            if marker_payload.get("status") == "committed":
                committed[source_update] = work
            else:
                skipped.append(source_update)
        keep_latest = int(policy["keep_latest_bundles"])
        latest_sources = set(sorted(committed)[-keep_latest:]) if keep_latest else set()
        retained = (set(committed) & pinned_sources) | latest_sources
        active = self.active_draft_path.resolve(strict=False)
        for source_update, work in committed.items():
            if (work / "exported_dflash").resolve(strict=False) == active:
                retained.add(source_update)
        deleted: list[str] = []
        failed: list[dict[str, str]] = []

        def remove(path: Path) -> None:
            if not path.exists() and not path.is_symlink():
                return
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                else:
                    shutil.rmtree(path)
                deleted.append(str(path))
            except Exception as error:
                failed.append({"path": str(path), "error": repr(error)})

        for source_update, work in sorted(committed.items()):
            if policy["delete_train_after_commit"]:
                for name in ("train", "cache", "hidden_train", "hidden_valid"):
                    remove(work / name)
            if policy["delete_teacher_after_commit"]:
                remove(draft_root / "teachers" / f"A{source_update}")
            if source_update not in retained:
                remove(work / "exported_dflash")
        return {
            "status": "PASS" if not failed else "WARN",
            "current_logical_update": int(current_logical_update),
            "deleted": deleted,
            "failed": failed,
            "retained_source_updates": sorted(retained),
            "skipped_uncommitted_source_updates": skipped,
        }

    def _export_future_teacher(self, logical_update: int, actor_model: Any) -> None:
        interval = int(self.config["run"]["draft_update_interval"])
        terminal = int(self.config["run"]["actor_updates"])
        if logical_update <= 0 or logical_update % interval or logical_update >= terminal:
            return
        destination = Path(self.config["paths"]["draft_output"]) / "teachers" / f"A{logical_update}"
        actor_model.save_hf_probe_snapshot(str(destination), logical_update)

    def publish_update(self, rollout_id: int, actor_model: Any, rollout_manager: Any) -> dict[str, Any]:
        row = self.schedule[rollout_id]
        logical_update = rollout_id + 1
        self._export_future_teacher(logical_update, actor_model)
        path = self._state_path(rollout_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": 1, "update": rollout_id, "status": "publishing",
            "source_pair": row["source_pair"], "next_pair": row["next_pair"],
            "train_draft": row["train_draft"], "publish_draft": row["publish_draft"],
            "draft_publish_source_update": row["draft_publish_source_update"], "events": [],
        }
        urls = ray.get(rollout_manager.get_updatable_engine_urls.remote())
        if len(urls) != 3:
            raise RuntimeError(f"JPT-4 expected three rollout engines, got {urls}")
        previous_draft = self.active_draft_path
        draft_switched = False
        try:
            if row["publish_draft"]:
                source_update = row["draft_publish_source_update"]
                source_row = self.schedule[source_update]
                draft = self._wait_draft(source_update)
                if draft["teacher_version"] != source_row["teacher_version"] or draft["source_version"] != source_row["source_pair"]["draft"]:
                    raise RuntimeError(f"version-misaligned draft branch: {draft}")
                candidate = Path(draft["bundle"])
                started = time.perf_counter()
                result = ray.get(rollout_manager.update_draft_weights_from_disk.remote(
                    model_path=str(candidate), load_format="auto", recapture_cuda_graph=True, flush_cache=True
                ))
                if not self._ack_ok(result):
                    raise RuntimeError(f"draft switch was not acknowledged: {result}")
                state["events"].append({"event": "draft", "elapsed_s": time.perf_counter() - started,
                                        "bundle": str(candidate), "bundle_hash": self._bundle_hash(candidate)})
                draft_switched = True
                state["events"].append({"event": "draft_canary", "rows": self._canary(urls, "draft")})
                self.active_draft_path = candidate
            elif row["train_draft"]:
                state["events"].append({
                    "event": "draft_deferred",
                    "source_update": row["draft_source_update"],
                    "publish_after_update": rollout_id + self.config["run"]["draft_update_interval"] - 1,
                    "active_bundle": str(self.active_draft_path),
                })
            else:
                state["events"].append({"event": "draft_unchanged", "active_bundle": str(self.active_draft_path)})
            started = time.perf_counter()
            actor_model.update_weights()
            state["events"].append({"event": "target", "elapsed_s": time.perf_counter() - started})
            state["events"].append({"event": "pair_canary", "rows": self._canary(urls, "pair")})
            if self.cheap_probe_config is not None:
                state["events"].append({
                    "event": "cheap_drift_probe",
                    "result": self._run_cheap_probe(urls, logical_update),
                })
            state["events"].append({"event": "pair_commit"})
            state["status"] = "committed"
            atomic_write_json(path, state)
            atomic_write_json(self.root / "active_pair.json", {
                "status": "active", "update": logical_update,
                "actor": row["next_pair"]["actor"], "draft": row["next_pair"]["draft"],
                "draft_bundle": str(self.active_draft_path),
            })
            state["events"].append({
                "event": "checkpoint_retention",
                "result": self._prune_actor_checkpoints(logical_update),
            })
            if self.config.get("draft_retention"):
                state["events"].append({
                    "event": "draft_artifact_retention",
                    "result": self._prune_draft_artifacts(logical_update),
                })
            atomic_write_json(path, state)
            return state
        except Exception as error:
            state["status"] = "failed"
            state["error"] = repr(error)
            if draft_switched:
                rollback = ray.get(rollout_manager.update_draft_weights_from_disk.remote(
                    model_path=str(previous_draft), load_format="auto", recapture_cuda_graph=True, flush_cache=True
                ))
                state["rollback"] = {"bundle": str(previous_draft), "ack": rollback}
                self.active_draft_path = previous_draft
            atomic_write_json(path, state)
            raise
