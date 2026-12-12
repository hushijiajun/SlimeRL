from __future__ import annotations

import json
import socket
from dataclasses import dataclass

import pytest

from slime.backends.megatron_utils.online_dflash_joint.pair_transaction import (
    PairTransaction,
    PortReservation,
    load_active_committed_pair,
)


@dataclass
class FakeHooks:
    fail_at: str | None = None

    def __post_init__(self):
        self.actor = "A0"
        self.draft = "D0"
        self.events: list[str] = []

    def stage_joint_checkpoint(self):
        self.events.append("joint_checkpoint")
        if self.fail_at == "overflow":
            return {"update_successful": False, "amp_overflow": True}
        return {
            "update_successful": True,
            "amp_overflow": False,
            "actor_path": "/checkpoints/A1",
            "actor_sha256": "a" * 64,
            "draft_path": "/checkpoints/D1",
            "draft_sha256": "d" * 64,
            "optimizer_step": 1,
            "scheduler_state": {"schema_version": 1, "num_steps": 2048},
            "rng_state_sha256": "r" * 64,
            "cursor_path": "/checkpoints/cursor_0.pt",
            "cursor_sha256": "c" * 64,
        }

    def publish_draft(self, _path):
        self.events.append("publish_draft")
        self.draft = "D1"
        if self.fail_at == "draft_ack":
            return [{"success": True}, {"success": False}]
        return [{"success": True}] * 4

    def draft_canary(self):
        self.events.append("draft_canary")
        if self.fail_at == "draft_canary":
            raise RuntimeError("draft canary failed")
        return [{"success": True}] * 4

    def publish_target(self):
        self.events.append("publish_target")
        self.actor = "A1"
        if self.fail_at == "target_ack":
            return [{"success": False}]
        return [{"success": True}] * 4

    def pair_canary(self):
        self.events.append("pair_canary")
        if self.fail_at == "pair_canary":
            raise RuntimeError("pair canary failed")
        return [{"success": True}] * 4

    def rollback_pair(self, source_pair):
        self.events.append("rollback_pair")
        self.actor = source_pair["actor"]
        self.draft = source_pair["draft"]
        return {"actor": [{"success": True}] * 4, "draft": [{"success": True}] * 4}

    def rollback_canary(self):
        self.events.append("rollback_canary")
        return [{"success": True}] * 4


def frozen_contract():
    return {
        "config_sha256": "f" * 64,
        "loss_weight_lambda": 0.1,
        "scheduler": {
            "schema_version": 1,
            "style": "constant",
            "warmup_updates": 0,
            "horizon_updates": 512,
            "policy": {"initial_lr": 1e-6, "max_lr": 1e-6, "min_lr": 1e-6},
            "dflash": {"initial_lr": 1.5e-4, "max_lr": 1.5e-4, "min_lr": 1.5e-4},
        },
    }


def execute(tmp_path, fail_at=None):
    hooks = FakeHooks(fail_at)
    transaction = PairTransaction(
        state_root=tmp_path,
        update=1,
        source_pair={"actor": "A0", "draft": "D0", "actor_path": "/checkpoints/A0", "draft_path": "/checkpoints/D0"},
        next_pair={"actor": "A1", "draft": "D1"},
        frozen_contract=frozen_contract(),
        hooks=hooks,
    )
    return hooks, transaction.execute()


def test_success_commits_pair_only_after_both_canaries(tmp_path):
    hooks, manifest = execute(tmp_path)
    assert manifest["status"] == "committed"
    assert hooks.events == [
        "joint_checkpoint",
        "publish_draft",
        "draft_canary",
        "publish_target",
        "pair_canary",
    ]
    assert hooks.actor == "A1" and hooks.draft == "D1"
    active = load_active_committed_pair(tmp_path)
    assert active["pair"] == {"actor": "A1", "draft": "D1"}
    assert active["training_contract"] == frozen_contract()
    assert active["checkpoint"]["scheduler_state"]["num_steps"] == 2048


@pytest.mark.parametrize("fail_at", ["draft_ack", "draft_canary", "target_ack", "pair_canary"])
def test_any_publish_failure_rolls_back_both_sides_and_never_commits(tmp_path, fail_at):
    hooks = FakeHooks(fail_at)
    transaction = PairTransaction(
        state_root=tmp_path,
        update=1,
        source_pair={"actor": "A0", "draft": "D0", "actor_path": "/checkpoints/A0", "draft_path": "/checkpoints/D0"},
        next_pair={"actor": "A1", "draft": "D1"},
        frozen_contract=frozen_contract(),
        hooks=hooks,
    )
    with pytest.raises(RuntimeError):
        transaction.execute()
    assert hooks.actor == "A0" and hooks.draft == "D0"
    assert hooks.events[-2:] == ["rollback_pair", "rollback_canary"]
    assert not (tmp_path / "active_pair.json").exists()
    failed = json.loads((tmp_path / "updates/u000001/publish_state.json").read_text())
    assert failed["status"] == "rolled_back"
    assert failed["rollback"]["success"] is True


def test_overflow_fails_before_any_engine_publish(tmp_path):
    hooks = FakeHooks("overflow")
    transaction = PairTransaction(
        state_root=tmp_path,
        update=1,
        source_pair={"actor": "A0", "draft": "D0", "actor_path": "/checkpoints/A0", "draft_path": "/checkpoints/D0"},
        next_pair={"actor": "A1", "draft": "D1"},
        frozen_contract=frozen_contract(),
        hooks=hooks,
    )
    with pytest.raises(RuntimeError, match="optimizer step"):
        transaction.execute()
    assert hooks.events == ["joint_checkpoint"]
    assert not (tmp_path / "active_pair.json").exists()


def test_recovery_rejects_pointer_to_uncommitted_manifest(tmp_path):
    update_dir = tmp_path / "updates/u000001"
    update_dir.mkdir(parents=True)
    manifest = update_dir / "pair_manifest.json"
    manifest.write_text(json.dumps({"status": "publishing", "pair": {"actor": "A1", "draft": "D1"}}))
    (tmp_path / "active_pair.json").write_text(json.dumps({"manifest": str(manifest)}))
    with pytest.raises(RuntimeError, match="committed"):
        load_active_committed_pair(tmp_path)


def test_port_reservation_is_atomic_and_detects_conflict():
    occupied = socket.socket()
    occupied.bind(("127.0.0.1", 0))
    port = occupied.getsockname()[1]
    try:
        with pytest.raises(RuntimeError, match=str(port)):
            with PortReservation("127.0.0.1", [port]):
                pass
    finally:
        occupied.close()


def test_port_reservation_holds_all_ports_until_context_exit():
    with PortReservation("127.0.0.1", [0, 0]) as reservation:
        ports = reservation.ports
        assert len(ports) == 2 and len(set(ports)) == 2
        probes = []
        try:
            for port in ports:
                probe = socket.socket()
                probes.append(probe)
                with pytest.raises(OSError):
                    probe.bind(("127.0.0.1", port))
        finally:
            for probe in probes:
                probe.close()
