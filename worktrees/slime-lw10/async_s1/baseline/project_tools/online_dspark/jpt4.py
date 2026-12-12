"""Fail-closed runtime helpers for the online DSpark JPT4 case.

The module is intentionally stdlib-only so launch-time validation does not depend
on the training environment.  It never kills an unknown port owner.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence


CASE_NAME = "qwen3_8b_dapo_online_dspark_jpt4_interval2_lr1p5e4_e4_capture3_fresh512_20260926"


class PortRetryExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class AttemptResult:
    port: int
    attempt: int
    returncode: int
    pgid: int
    directory: Path


def checkpoint_steps(total_steps: int, save_every: int) -> list[int]:
    if total_steps <= 0 or save_every <= 0:
        raise ValueError("step counts must be positive")
    return [step for step in range(save_every, total_steps + 1, save_every)] + (
        [] if total_steps % save_every == 0 else [total_steps]
    )


def _all_ports(cfg: dict) -> list[int]:
    ports = cfg["ports"]
    return [ports["router"], ports["prometheus"], ports.get("mooncake_master", 24082), ports.get("mooncake_metadata", 24083), ports.get("mooncake_metrics", 24084), *ports["train"], *ports["engines"], ports["ray_gcs"], *ports["ray_aux"], *ports["ray_workers"]]


def validate_config(cfg: dict) -> None:
    required = {
        "case_name": CASE_NAME,
        "strategy": "dspark",
        "learning_rate": 1.5e-4,
        "lr_scheduler": "cosine",
        "warmup_steps": 163,
        "epochs": 4,
        "samples": 1024,
        "total_steps": 4096,
        "save_steps": [4096],
        "anchors": 512,
        "gamma": 4,
        "ce_weight": 0.1,
        "l1_weight": 0.9,
        "confidence_weight": 1.0,
        "objective_chunks": 4,
        "seed": 1234,
        "actor_gpus": [0, 1, 2, 3],
        "rollout_gpus": [4, 5, 6],
        "drafter_gpus": [7],
    }
    for key, expected in required.items():
        if cfg.get(key) != expected:
            raise ValueError(f"invalid {key}: expected {expected!r}, got {cfg.get(key)!r}")
    if CASE_NAME not in str(cfg.get("output_dir", "")):
        raise ValueError("output namespace does not belong to this case")
    ports = _all_ports(cfg)
    if len(ports) != len(set(ports)):
        raise ValueError("ports must be unique")
    if any(not isinstance(port, int) or not 1024 <= port < 32768 for port in ports):
        raise ValueError("ports must be fixed below the system ephemeral range")
    if cfg["ports"]["engines"] != [24100, 24102, 24104]:
        raise ValueError("three rollout engine ports are required")
    if checkpoint_steps(cfg["total_steps"], 4096) != cfg["save_steps"]:
        raise ValueError("only the final DSpark checkpoint may be saved")


def _is_eaddrinuse(text: str) -> bool:
    lowered = text.lower()
    return "eaddrinuse" in lowered or "errno 98" in lowered or "address already in use" in lowered


def run_with_eaddrinuse_retry(command: Sequence[str], ports: Iterable[int], root: Path | str) -> AttemptResult:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    attempted = 0
    for attempted, port in enumerate(ports, start=1):
        attempt_dir = root / f"attempt_{attempted:02d}"
        attempt_dir.mkdir(exist_ok=False)
        stdout_path, stderr_path = attempt_dir / "stdout.log", attempt_dir / "stderr.log"
        argv = [part.format(port=port) for part in command]
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            proc = subprocess.Popen(argv, cwd=attempt_dir, stdout=stdout, stderr=stderr, start_new_session=True)
            pgid = os.getpgid(proc.pid)
            returncode = proc.wait()
        if returncode == 0:
            return AttemptResult(port, attempted, returncode, pgid, attempt_dir)
        diagnostic = stdout_path.read_text(errors="replace") + "\n" + stderr_path.read_text(errors="replace")
        if not _is_eaddrinuse(diagnostic):
            raise RuntimeError(f"command failed without retry: exit={returncode}; attempt={attempted}; log={stderr_path}")
    raise PortRetryExhausted(f"all {attempted} candidate ports failed with EADDRINUSE")


def atomic_write_failed_marker(path: Path | str, **details: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"status": "failed", "timestamp_utc": datetime.now(timezone.utc).isoformat(), **details}
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_resume_state(state: dict, expected_bundle_hash: str) -> None:
    if state.get("actor_update") != 2 * state.get("active_pair", -1):
        raise ValueError("actor update and active pair are inconsistent")
    if state.get("last_committed_pair") != state.get("active_pair") - 1:
        raise ValueError("last published pair is not contiguous")
    if state.get("bundle_hash") != expected_bundle_hash:
        raise ValueError("bundle hash mismatch")
    for name in ("candidate_state", "hidden_state"):
        if state.get(name) != "ready":
            raise ValueError(f"{name} is not ready")


def build_ray_argv(gcs: int, node_manager: int, object_manager: int, dashboard: int, client: int, worker_min: int, worker_max: int) -> list[str]:
    return [
        "ray", "start", "--head", f"--port={gcs}",
        f"--node-manager-port={node_manager}", f"--object-manager-port={object_manager}",
        f"--dashboard-port={dashboard}", f"--ray-client-server-port={client}",
        f"--min-worker-port={worker_min}", f"--max-worker-port={worker_max}",
    ]


def terminate_process_group(pgid: int, timeout_s: float = 15.0) -> None:
    """INT, bounded wait, KILL, bounded reap; caller must have recorded the PGID."""
    try:
        os.killpg(pgid, signal.SIGINT)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.killpg(pgid, signal.SIGKILL)


def shadow_is_live(pid: int, heartbeat: Path | str, max_age_s: float, now: float | None = None) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:
        modified = Path(heartbeat).stat().st_mtime
    except FileNotFoundError:
        return False
    return (time.time() if now is None else now) - modified <= max_age_s


def validate_hidden_manifest(manifest: dict) -> None:
    if manifest.get("producer_gpu") not in (4, 5, 6):
        raise ValueError("hidden state must be produced on rollout GPU 4/5/6")
    if not str(manifest.get("request_id", "")).startswith("run:"):
        raise ValueError("invalid request identity")
    expected = ["input_ids", "loss_mask", "hidden_states", "target_last_hidden_states"]
    if manifest.get("features") != expected:
        raise ValueError("DSpark feature schema mismatch")
    if manifest.get("aux_layer_ids") != [1, 9, 17, 25, 33]:
        raise ValueError("DSpark aux layer ids mismatch")
    length = manifest.get("sequence_length")
    if length is None or any(value != length for value in manifest.get("tensor_sequence_lengths", {}).values()):
        raise ValueError("token/mask/hidden sequence lengths mismatch")
    if manifest.get("token_hash") != manifest.get("expected_token_hash"):
        raise ValueError("token hash mismatch")
