from __future__ import annotations

from types import SimpleNamespace

import pytest

from slime.ray.actor_group import RayTrainGroup


class RemoteMethod:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def make_group(rows):
    group = object.__new__(RayTrainGroup)
    group._actor_handlers = [SimpleNamespace(export_dflash_bundle=RemoteMethod(row)) for row in rows]
    return group


def test_export_requires_identical_dflash_state_on_every_tp_dp_rank(monkeypatch):
    monkeypatch.setattr("slime.ray.actor_group.ray.get", lambda refs: refs)
    group = make_group([
        {"rank": 0, "state_sha256": "same", "manifest": {"model_sha256": "bundle"}},
        {"rank": 1, "state_sha256": "same", "manifest": None},
        {"rank": 2, "state_sha256": "same", "manifest": None},
        {"rank": 3, "state_sha256": "same", "manifest": None},
    ])
    result = group.export_dflash_bundle("/source", "/pairs/D1")
    assert result["state_sha256"] == "same"
    assert result["manifest"]["model_sha256"] == "bundle"
    assert result["rank_count"] == 4


def test_export_fails_closed_when_tp_replicas_diverge(monkeypatch):
    monkeypatch.setattr("slime.ray.actor_group.ray.get", lambda refs: refs)
    group = make_group([
        {"rank": 0, "state_sha256": "tp0", "manifest": {"model_sha256": "bundle"}},
        {"rank": 1, "state_sha256": "tp1", "manifest": None},
    ])
    with pytest.raises(RuntimeError, match="replicas diverged"):
        group.export_dflash_bundle("/source", "/pairs/D1")
