from __future__ import annotations

import json

import torch
from safetensors.torch import load_file
from torch import nn

from slime.backends.megatron_utils.online_dflash_joint import attach_dflash_module
from slime.backends.megatron_utils.online_dflash_joint.bundle import (
    dflash_state_metadata,
    export_dflash_pretrained_bundle,
)


class Wrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module


def test_export_dflash_pretrained_bundle_is_atomic_and_sglang_loadable(tmp_path):
    torch.manual_seed(7)
    policy = nn.Linear(4, 4)
    draft = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4))
    attach_dflash_module(policy, draft)
    wrapped = Wrapper(Wrapper(policy))

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "dflash"}))
    (source / "dflash.py").write_text("class DFlash: pass\n")
    (source / "ignored.bin").write_bytes(b"do not copy")

    destination = tmp_path / "D1"
    manifest = export_dflash_pretrained_bundle(wrapped, source, destination)

    assert manifest["status"] == "complete"
    assert manifest["format"] == "safetensors"
    assert manifest["state_sha256"] == dflash_state_metadata(wrapped)["sha256"]
    assert (destination / "config.json").is_file()
    assert (destination / "dflash.py").is_file()
    assert not (destination / "ignored.bin").exists()
    assert not list(tmp_path.glob(".D1.*.staging"))

    restored = load_file(destination / "model.safetensors")
    expected = draft.state_dict()
    assert set(restored) == set(expected)
    for key in restored:
        torch.testing.assert_close(restored[key], expected[key].cpu(), rtol=0, atol=0)


def test_export_refuses_to_overwrite_an_existing_pair_bundle(tmp_path):
    policy = nn.Linear(2, 2)
    attach_dflash_module(policy, nn.Linear(2, 2))
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "dflash.py").write_text("# fixture\n")
    destination = tmp_path / "D1"
    destination.mkdir()

    try:
        export_dflash_pretrained_bundle(policy, source, destination)
    except FileExistsError:
        pass
    else:
        raise AssertionError("an immutable pair bundle must not be overwritten")
