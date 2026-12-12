"""Atomic actor/DFlash pair publication used by the D5 gate.

Training produces a candidate pair, but the active pointer is advanced only
after every engine acknowledges the draft and target updates and both canaries
pass.  Any failure after publication starts restores both sides.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Any, Mapping, Protocol


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def acknowledgements_ok(value: Any) -> bool:
    if isinstance(value, Mapping):
        if "success" in value:
            return value["success"] is True
        return all(acknowledgements_ok(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return bool(value) and all(acknowledgements_ok(item) for item in value)
    return True


class PairTransactionHooks(Protocol):
    def stage_joint_checkpoint(self) -> Mapping[str, Any]: ...
    def publish_draft(self, path: str) -> Any: ...
    def draft_canary(self) -> Any: ...
    def publish_target(self) -> Any: ...
    def pair_canary(self) -> Any: ...
    def rollback_pair(self, source_pair: Mapping[str, Any]) -> Any: ...
    def rollback_canary(self) -> Any: ...


class PairTransaction:
    """Commit one candidate pair or leave the previously committed pair active."""

    def __init__(
        self,
        *,
        state_root: str | Path,
        update: int,
        source_pair: Mapping[str, Any],
        next_pair: Mapping[str, Any],
        frozen_contract: Mapping[str, Any],
        hooks: PairTransactionHooks,
        defer_commit: bool = False,
    ) -> None:
        if update < 1:
            raise ValueError("pair update must be positive")
        self.state_root = Path(state_root)
        self.update = int(update)
        self.source_pair = dict(source_pair)
        self.next_pair = dict(next_pair)
        self.frozen_contract = dict(frozen_contract)
        self.hooks = hooks
        self.defer_commit = defer_commit
        self.update_root = self.state_root / "updates" / f"u{self.update:06d}"
        self.state_path = self.update_root / "publish_state.json"
        self.manifest_path = self.update_root / ("published_manifest.json" if defer_commit else "pair_manifest.json")

    def _write_state(self, state: Mapping[str, Any]) -> None:
        atomic_write_json(self.state_path, state)

    @staticmethod
    def _require_ack(label: str, value: Any) -> None:
        if not acknowledgements_ok(value):
            raise RuntimeError(f"{label} was not acknowledged by every engine: {value!r}")

    def execute(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "schema_version": 1,
            "update": self.update,
            "status": "staging",
            "source_pair": self.source_pair,
            "next_pair": self.next_pair,
            "events": [],
        }
        self._write_state(state)
        publication_started = False
        try:
            checkpoint = dict(self.hooks.stage_joint_checkpoint())
            state["events"].append({"event": "joint_checkpoint", "result": checkpoint})
            if not checkpoint.get("update_successful") or checkpoint.get("amp_overflow"):
                raise RuntimeError("joint optimizer step was not successful; publication is forbidden")
            for key in (
                "actor_path",
                "actor_sha256",
                "draft_path",
                "draft_sha256",
                "optimizer_step",
                "scheduler_state",
                "rng_state_sha256",
                "cursor_path",
                "cursor_sha256",
            ):
                if key == "actor_sha256" and self.defer_commit:
                    continue
                if key not in checkpoint:
                    raise RuntimeError(f"joint checkpoint is missing {key}")
            state["status"] = "publishing"
            self._write_state(state)

            publication_started = True
            draft_ack = self.hooks.publish_draft(str(checkpoint["draft_path"]))
            self._require_ack("draft update", draft_ack)
            state["events"].append({"event": "draft", "ack": draft_ack})
            draft_canary = self.hooks.draft_canary()
            self._require_ack("draft canary", draft_canary)
            state["events"].append({"event": "draft_canary", "result": draft_canary})

            target_ack = self.hooks.publish_target()
            self._require_ack("target update", target_ack)
            state["events"].append({"event": "target", "ack": target_ack})
            pair_canary = self.hooks.pair_canary()
            self._require_ack("pair canary", pair_canary)
            state["events"].append({"event": "pair_canary", "result": pair_canary})

            status = "published_pending_verification" if self.defer_commit else "committed"
            manifest = {
                "schema_version": 1,
                "status": status,
                "update": self.update,
                "source_pair": self.source_pair,
                "pair": self.next_pair,
                "checkpoint": checkpoint,
                "training_contract": self.frozen_contract,
                "events": state["events"],
            }
            atomic_write_json(self.manifest_path, manifest)
            atomic_write_json(
                self.state_root / ("published_pair.json" if self.defer_commit else "active_pair.json"),
                {
                    "schema_version": 1,
                    "status": status,
                    "update": self.update,
                    "manifest": str(self.manifest_path),
                },
            )
            state["status"] = status
            state["manifest"] = str(self.manifest_path)
            self._write_state(state)
            return manifest
        except BaseException as error:
            state["error"] = repr(error)
            if publication_started:
                rollback = self.hooks.rollback_pair(self.source_pair)
                rollback_canary = self.hooks.rollback_canary()
                rollback_ok = acknowledgements_ok(rollback) and acknowledgements_ok(rollback_canary)
                state["rollback"] = {
                    "success": rollback_ok,
                    "ack": rollback,
                    "canary": rollback_canary,
                }
                state["status"] = "rolled_back" if rollback_ok else "rollback_failed"
            else:
                state["status"] = "failed_before_publish"
            self._write_state(state)
            raise


def load_active_committed_pair(state_root: str | Path) -> dict[str, Any]:
    root = Path(state_root)
    pointer_path = root / "active_pair.json"
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        manifest_path = Path(pointer["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        raise RuntimeError("active pair pointer is missing or invalid") from error
    if pointer.get("status") != "committed" or manifest.get("status") != "committed":
        raise RuntimeError("recovery requires a committed pair manifest")
    if int(pointer.get("update", -1)) != int(manifest.get("update", -2)):
        raise RuntimeError("active pair pointer and manifest update disagree")
    return manifest


class PortReservation:
    """Reserve all requested TCP ports together and release them on context exit."""

    def __init__(self, host: str, ports: list[int]) -> None:
        if not ports:
            raise ValueError("at least one port is required")
        self.host = host
        self.requested_ports = [int(port) for port in ports]
        self.ports: list[int] = []
        self._sockets: list[socket.socket] = []

    def __enter__(self) -> "PortReservation":
        try:
            for requested_port in self.requested_ports:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
                try:
                    sock.bind((self.host, requested_port))
                    sock.listen(1)
                except OSError as error:
                    sock.close()
                    raise RuntimeError(f"TCP port {requested_port} is unavailable") from error
                self._sockets.append(sock)
                self.ports.append(int(sock.getsockname()[1]))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        while self._sockets:
            self._sockets.pop().close()


__all__ = [
    "PairTransaction",
    "PortReservation",
    "acknowledgements_ok",
    "atomic_write_json",
    "load_active_committed_pair",
]
