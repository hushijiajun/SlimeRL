from __future__ import annotations

import fcntl
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence


ROLLOUT_GPUS = (4, 5, 6, 7)
ACTOR_GPUS = (0, 1, 2, 3)


class PortRetryExhausted(RuntimeError):
    pass


class GpuReservationError(RuntimeError):
    pass


@dataclass(frozen=True)
class RetryResult:
    port: int
    attempt: int
    returncode: int
    pgid: int
    stdout_path: Path
    stderr_path: Path


@dataclass
class GpuReservation:
    gpus: tuple[int, ...]
    handles: list[Any]


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_failed_marker(
    path: str | Path, *, stage: str, reason: str, update: int | None = None
) -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "failed",
        "stage": stage,
        "reason": reason,
        "timestamp_unix": time.time(),
    }
    if update is not None:
        payload["update"] = int(update)
    atomic_write_json(path, payload)


def build_prompt_shards(
    *, total_prompts: int, gpus: Sequence[int], prompts_per_gpu: int
) -> list[dict[str, int]]:
    normalized = tuple(int(gpu) for gpu in gpus)
    if normalized != ROLLOUT_GPUS:
        raise ValueError("rollout requires exactly GPU4/5/6/7")
    if prompts_per_gpu != 64 or total_prompts != 256:
        raise ValueError("rollout requires exactly 64 prompts per GPU and 256 total")
    shards = []
    for offset, gpu in enumerate(normalized):
        start = offset * prompts_per_gpu
        shards.append(
            {"gpu": gpu, "start": start, "end": start + prompts_per_gpu, "count": prompts_per_gpu}
        )
    return shards


def _all_config_ports(ports: dict[str, Any]) -> list[int]:
    values: list[int] = []
    for key, value in ports.items():
        if key == "ray_worker_range":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError("ray_worker_range must be [min, max]")
            first, last = map(int, value)
            if first > last:
                raise ValueError("ray_worker_range min must not exceed max")
            values.extend(range(first, last + 1))
        elif isinstance(value, list):
            values.extend(map(int, value))
        else:
            values.append(int(value))
    return values


def configured_ports(config: dict[str, Any]) -> tuple[int, ...]:
    """Return every explicitly reserved port, expanding the Ray worker range."""
    return tuple(_all_config_ports(config["ports"]))


@contextmanager
def probe_tcp_ports(
    ports: Sequence[int], *, host: str = "127.0.0.1"
) -> Iterator[tuple[int, ...]]:
    normalized = tuple(int(port) for port in ports)
    if len(normalized) != len(set(normalized)):
        raise ValueError("ports must be unique")
    sockets: list[socket.socket] = []
    try:
        for port in normalized:
            handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            handle.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
            try:
                handle.bind((host, port))
                handle.listen(1)
            except Exception:
                handle.close()
                raise
            sockets.append(handle)
        yield normalized
    finally:
        for handle in reversed(sockets):
            handle.close()


def validate_case_config(config: dict[str, Any]) -> None:
    resources = config["resources"]
    if tuple(resources["actor_gpus"]) != ACTOR_GPUS:
        raise ValueError("actor GPUs must be exactly GPU0/1/2/3")
    build_prompt_shards(
        total_prompts=int(resources["total_prompts_per_rollout"]),
        gpus=resources["rollout_gpus"],
        prompts_per_gpu=int(resources["prompts_per_rollout_gpu"]),
    )
    draft = config["draft"]
    if int(draft["num_anchors_per_response"]) != 512:
        raise ValueError("DFlash requires exactly 512 anchors per response")
    if draft["sampling"] != "random_without_replacement":
        raise ValueError("DFlash anchors must use random sampling without replacement")
    if int(draft["objective_chunk_blocks"]) <= 0:
        raise ValueError("DFlash objective must use a positive block chunk size")
    if draft["materialize_full_vocab_logits"] is not False:
        raise ValueError("DFlash must not materialize full-vocabulary logits for all anchors")
    if int(config["optimizer"]["count"]) != 1:
        raise ValueError("joint training requires one optimizer")
    publish = config["publish"]
    if int(publish["interval_updates"]) != 1:
        raise ValueError("joint actor/draft pair must publish every update")
    if publish["atomic_pair"] is not True:
        raise ValueError("actor/draft publication must be atomic")
    all_ports = _all_config_ports(config["ports"])
    if any(port < 1024 or port > 65535 for port in all_ports):
        raise ValueError("all ports must be in [1024, 65535]")
    if len(all_ports) != len(set(all_ports)):
        raise ValueError("ports must be unique, including the Ray worker range")
    ephemeral_first, ephemeral_last = map(
        int, config["port_policy"]["system_ephemeral_range"]
    )
    if ephemeral_first > ephemeral_last:
        raise ValueError("system ephemeral port range is invalid")
    overlapping_ephemeral = [
        port for port in all_ports if ephemeral_first <= port <= ephemeral_last
    ]
    if overlapping_ephemeral:
        raise ValueError(
            "reserved ports must not overlap the system ephemeral range "
            f"[{ephemeral_first}, {ephemeral_last}]: {overlapping_ephemeral[:8]}"
        )
    case_name = str(config["name"])
    for key in ("report_root", "output_root"):
        if case_name not in str(config["paths"][key]):
            raise ValueError(f"{key} must use the case namespace")
    report_root = Path(config["paths"]["report_root"])
    required_report_parent = __import__("slimerl_paths").root_path('reports/joint_loss_function')
    if report_root.parent != required_report_parent:
        raise ValueError(
            f"report_root must be directly under {required_report_parent}, got {report_root}"
        )


def validate_system_ephemeral_range(config: dict[str, Any], actual_text: str) -> tuple[int, int]:
    fields = actual_text.split()
    if len(fields) != 2:
        raise ValueError(f"invalid system ephemeral port range: {actual_text!r}")
    actual = (int(fields[0]), int(fields[1]))
    frozen = tuple(map(int, config["port_policy"]["system_ephemeral_range"]))
    if actual != frozen:
        raise ValueError(f"system ephemeral port range changed: frozen={frozen} actual={actual}")
    return actual


def run_with_eaddrinuse_retry(
    argv_template: Sequence[str],
    candidate_ports: Sequence[int],
    log_root: str | Path,
    *,
    timeout_s: float | None = None,
) -> RetryResult:
    root = Path(log_root)
    root.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt, port in enumerate(candidate_ports, start=1):
        attempt_dir = root / f"attempt_{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        stdout_path = attempt_dir / "stdout.log"
        stderr_path = attempt_dir / "stderr.log"
        argv = [str(part).replace("{port}", str(port)) for part in argv_template]
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            try:
                result = subprocess.run(
                    argv,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=timeout_s,
                    check=False,
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f"command timed out after {timeout_s}s") from error
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        if result.returncode == 0:
            return RetryResult(
                port=int(port),
                attempt=attempt,
                returncode=0,
                pgid=result.pid if hasattr(result, "pid") else os.getpid(),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        last_error = stderr_text.strip()
        is_port_collision = "EADDRINUSE" in stderr_text or "Address already in use" in stderr_text
        if not is_port_collision:
            raise RuntimeError(
                f"command failed without EADDRINUSE: exit={result.returncode} stderr={last_error[-500:]}"
            )
    raise PortRetryExhausted(
        f"EADDRINUSE exhausted {len(candidate_ports)} candidate ports: {last_error[-500:]}"
    )


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def assess_stage_liveness(
    pid: int,
    heartbeat: str | Path,
    deadline_unix: float,
    *,
    now: float | None = None,
    heartbeat_timeout_s: float,
) -> str:
    current = time.time() if now is None else float(now)
    if current > float(deadline_unix):
        return "deadline_exceeded"
    if not _pid_is_alive(pid):
        return "dead_process"
    heartbeat_path = Path(heartbeat)
    if not heartbeat_path.is_file():
        return "missing_heartbeat"
    if current - heartbeat_path.stat().st_mtime > heartbeat_timeout_s:
        return "stale_heartbeat"
    return "live"


def validate_resume_state(state: dict[str, Any]) -> None:
    if state.get("publish_state") != "committed":
        raise ValueError("resume requires the latest publish state to be committed")
    checkpoint = state["latest_checkpoint"]
    if checkpoint.get("complete") is not True:
        raise ValueError("resume requires a complete joint checkpoint")
    comparable_keys = ("update", "actor", "draft")
    expected = tuple(state["active_pair"].get(key) for key in comparable_keys)
    for label in ("latest_checkpoint", "serving_pair"):
        actual = tuple(state[label].get(key) for key in comparable_keys)
        if actual != expected:
            raise ValueError(f"pair mismatch: active={expected} {label}={actual}")


def build_symmetric_rollback_plan(
    engine_ids: Sequence[str], committed_pair: dict[str, Any]
) -> list[dict[str, Any]]:
    if tuple(engine_ids) != ("gpu4", "gpu5", "gpu6", "gpu7"):
        raise ValueError("rollback requires exactly four ordered rollout engines gpu4/5/6/7")
    if not committed_pair.get("actor") or not committed_pair.get("draft"):
        raise ValueError("committed pair requires actor and draft versions")
    return [
        {
            "engine": engine,
            "update": int(committed_pair["update"]),
            "actor": str(committed_pair["actor"]),
            "draft": str(committed_pair["draft"]),
        }
        for engine in engine_ids
    ]


def validate_gpu_snapshot(rows: Sequence[dict[str, Any]]) -> None:
    by_index = {int(row["index"]): row for row in rows}
    if set(by_index) != set(range(8)):
        raise ValueError("GPU snapshot must contain exactly GPU0 through GPU7")
    for gpu in range(8):
        row = by_index[gpu]
        used = int(row["memory_used_mib"])
        utilization = int(row["utilization_gpu"])
        processes = row.get("compute_processes", [])
        if used >= 1024 or utilization != 0 or processes:
            raise ValueError(
                f"GPU{gpu} is not idle: memory_used_mib={used} utilization={utilization} processes={processes}"
            )


@contextmanager
def acquire_gpu_reservation(
    lock_root: str | Path, gpus: Sequence[int]
) -> Iterator[GpuReservation]:
    normalized = tuple(int(gpu) for gpu in gpus)
    if normalized != ROLLOUT_GPUS:
        raise GpuReservationError("reservation requires GPU4/5/6/7 as one atomic set")
    root = Path(lock_root)
    root.mkdir(parents=True, exist_ok=True)
    handles: list[Any] = []
    try:
        for gpu in normalized:
            handle = (root / f"gpu{gpu}.lock").open("a+", encoding="utf-8")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                handle.close()
                raise GpuReservationError(f"GPU{gpu} reservation is already held") from error
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps({"pid": os.getpid(), "gpu": gpu, "acquired_unix": time.time()}))
            handle.flush()
            handles.append(handle)
        yield GpuReservation(gpus=normalized, handles=handles)
    finally:
        for handle in reversed(handles):
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
