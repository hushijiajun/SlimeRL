"""Export a live registered DFlash module in the SGLang checkpoint layout."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from torch import nn

from . import DFLASH_MODULE_NAME


def find_dflash_module(model: nn.Module) -> nn.Module:
    current = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        draft = getattr(current, DFLASH_MODULE_NAME, None)
        if isinstance(draft, nn.Module):
            return draft
        wrapped = getattr(current, "module", None)
        if not isinstance(wrapped, nn.Module):
            break
        current = wrapped
    raise RuntimeError("registered online_dflash module is required")


def _tensor_sha256_update(digest, key: str, tensor: torch.Tensor) -> None:
    value = tensor.detach().cpu().contiguous()
    digest.update(key.encode("utf-8"))
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.view(torch.uint8).numpy().tobytes())


def dflash_state_metadata(model: nn.Module) -> dict:
    draft = find_dflash_module(model)
    digest = hashlib.sha256()
    tensor_count = 0
    parameter_count = 0
    for key, tensor in sorted(draft.state_dict().items()):
        _tensor_sha256_update(digest, key, tensor)
        tensor_count += 1
        parameter_count += tensor.numel()
    return {
        "sha256": digest.hexdigest(),
        "tensor_count": tensor_count,
        "parameter_count": parameter_count,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_dflash_pretrained_bundle(
    model: nn.Module,
    source_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    """Atomically export live weights without overwriting an immutable pair."""

    source = Path(source_dir)
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"immutable DFlash bundle already exists: {output}")
    for required in ("config.json", "dflash.py"):
        if not (source / required).is_file():
            raise FileNotFoundError(source / required)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".staging", dir=output.parent))
    try:
        for name in ("config.json", "dflash.py"):
            shutil.copy2(source / name, staging / name)
        state = {
            key: tensor.detach().cpu().contiguous()
            for key, tensor in find_dflash_module(model).state_dict().items()
        }
        from safetensors.torch import save_file

        model_path = staging / "model.safetensors"
        save_file(state, model_path)
        metadata = dflash_state_metadata(model)
        manifest = {
            "schema_version": 1,
            "status": "complete",
            "format": "safetensors",
            "source": str(source),
            "state_sha256": metadata["sha256"],
            "model_sha256": _file_sha256(model_path),
            "tensor_count": metadata["tensor_count"],
            "parameter_count": metadata["parameter_count"],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = ["dflash_state_metadata", "export_dflash_pretrained_bundle", "find_dflash_module"]
