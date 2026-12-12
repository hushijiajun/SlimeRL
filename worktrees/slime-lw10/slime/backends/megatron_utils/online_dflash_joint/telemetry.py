"""Per-role observability for DFlash joint optimizer gates."""

from __future__ import annotations

import math

import torch
from torch import nn

from . import DFLASH_MODULE_NAME


def _unique_named_parameters(model_chunks: list[nn.Module]):
    seen: set[int] = set()
    for chunk in model_chunks:
        for name, parameter in chunk.named_parameters():
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            role = "dflash" if DFLASH_MODULE_NAME in name else "policy"
            yield role, id(parameter), parameter


def snapshot_joint_parameters(model_chunks: list[nn.Module]) -> dict[int, torch.Tensor]:
    """Clone trainable tensors immediately before the optimizer transaction."""

    return {
        parameter_id: parameter.detach().clone()
        for _role, parameter_id, parameter in _unique_named_parameters(model_chunks)
    }


def joint_role_grad_norms(model_chunks: list[nn.Module]) -> dict[str, float]:
    """Compute local L2 gradient norms for the two logical parameter groups."""

    squared = {"policy": 0.0, "dflash": 0.0}
    for role, _parameter_id, parameter in _unique_named_parameters(model_chunks):
        gradient = getattr(parameter, "main_grad", None)
        if gradient is None:
            gradient = parameter.grad
        if gradient is not None:
            squared[role] += float(torch.sum(gradient.detach().float().square()).item())
    return {role: math.sqrt(value) for role, value in squared.items()}


def joint_role_update_stats(
    model_chunks: list[nn.Module],
    before: dict[int, torch.Tensor],
) -> dict[str, dict[str, float]]:
    """Compute exact local update and post-step weight norms by logical role."""

    update_squared = {"policy": 0.0, "dflash": 0.0}
    weight_squared = {"policy": 0.0, "dflash": 0.0}
    for role, parameter_id, parameter in _unique_named_parameters(model_chunks):
        if parameter_id not in before:
            raise RuntimeError("pre-step snapshot does not cover every trainable parameter")
        current = parameter.detach().float()
        previous = before[parameter_id].float()
        update_squared[role] += float(torch.sum((current - previous).square()).item())
        weight_squared[role] += float(torch.sum(current.square()).item())
    result = {}
    for role in ("policy", "dflash"):
        update_norm = math.sqrt(update_squared[role])
        weight_norm = math.sqrt(weight_squared[role])
        result[role] = {
            "update_norm": update_norm,
            "weight_norm": weight_norm,
            "update_to_weight_norm": update_norm / weight_norm if weight_norm else float("nan"),
        }
    return result



def optimizer_runtime_telemetry(optimizer) -> dict[str, object | None]:
    """Expose the latest joint-step snapshots without retaining autograd tensors."""
    return {
        "last_joint_step_telemetry": getattr(optimizer, "_slime_last_joint_step_telemetry", None),
        "last_train_step_metrics": getattr(optimizer, "_slime_last_train_step_metrics", None),
    }
