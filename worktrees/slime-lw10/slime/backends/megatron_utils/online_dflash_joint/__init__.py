"""Core contracts for synchronous policy/DFlash training.

This module deliberately contains no trainer loop.  The caller owns one forward,
one backward, and one optimizer transaction; these helpers make the ownership
and stop-gradient boundaries explicit and testable.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn


DFLASH_MODULE_NAME = "online_dflash"


@dataclass(frozen=True)
class ParameterPartition:
    policy_ids: frozenset[int]
    draft_ids: frozenset[int]


def attach_dflash_module(policy: nn.Module, draft: nn.Module) -> nn.Module:
    """Register *draft* below *policy* before DDP/optimizer construction."""

    if DFLASH_MODULE_NAME in policy._modules:
        raise RuntimeError("DFlash module is already attached")
    if any(id(param) in {id(p) for p in policy.parameters()} for param in draft.parameters()):
        raise RuntimeError("DFlash parameters already belong to the policy module")
    policy.add_module(DFLASH_MODULE_NAME, draft)
    return draft


def classify_trainable_parameters(model: nn.Module) -> ParameterPartition:
    draft = getattr(model, DFLASH_MODULE_NAME, None)
    if not isinstance(draft, nn.Module):
        raise RuntimeError("registered online_dflash module is required")
    draft_ids = frozenset(id(param) for param in draft.parameters() if param.requires_grad)
    policy_ids = frozenset(
        id(param)
        for name, param in model.named_parameters()
        if param.requires_grad and not name.startswith(f"{DFLASH_MODULE_NAME}.")
    )
    if not policy_ids or not draft_ids:
        raise RuntimeError("both policy and DFlash require trainable parameters")
    if policy_ids & draft_ids:
        raise RuntimeError("policy and DFlash parameter sets overlap")
    return ParameterPartition(policy_ids=policy_ids, draft_ids=draft_ids)


def build_detached_draft_loss(
    *,
    draft: nn.Module,
    hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...],
    token_ids: torch.Tensor,
    labels: torch.Tensor,
    embedding_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Small dense objective used by D1 to prove all policy inputs are detached.

    D2 replaces the dense same-position layout with the exact SpecForge
    anchor/block builder.  The gradient boundary here is the production
    boundary: hidden states, embedding weight, head weight, and teacher
    probabilities are all detached before the DFlash branch.
    """

    if not hidden_states:
        raise ValueError("at least one target hidden state is required")
    detached_hidden = torch.cat([hidden.detach() for hidden in hidden_states], dim=-1)
    noise_embedding = F.embedding(token_ids, embedding_weight.detach())
    draft_hidden = draft(detached_hidden, noise_embedding)
    draft_logits = F.linear(draft_hidden, lm_head_weight.detach())

    # Teacher probabilities are intentionally built from a detached policy
    # representation.  The hard labels keep this D1 gate independent of the
    # production vocab-parallel soft-CE implementation scheduled for D2.
    with torch.no_grad():
        teacher_logits = F.linear(hidden_states[-1].detach(), lm_head_weight.detach())
        teacher_probs = F.softmax(teacher_logits.float(), dim=-1)

    log_probs = F.log_softmax(draft_logits.float(), dim=-1)
    soft_ce = -(teacher_probs * log_probs).sum(dim=-1).mean()
    hard_ce = F.cross_entropy(
        draft_logits.reshape(-1, draft_logits.shape[-1]).float(),
        labels.reshape(-1),
    )
    return 0.5 * (soft_ce + hard_ce)


def _validate_lr_triplet(name: str, values: Mapping[str, float]) -> dict[str, float]:
    required = {"init", "max", "min"}
    if set(values) != required:
        raise ValueError(f"{name} LR must contain exactly {sorted(required)}")
    result = {key: float(value) for key, value in values.items()}
    if result["min"] < 0 or result["max"] < result["min"]:
        raise ValueError(f"invalid {name} LR range")
    if result["init"] < 0 or result["init"] > result["max"]:
        raise ValueError(f"invalid {name} initial LR")
    return result


def build_joint_param_groups(
    model: nn.Module,
    *,
    policy_lr: Mapping[str, float],
    draft_lr: Mapping[str, float],
    weight_decay: float = 0.0,
) -> list[dict]:
    """Return two logical groups for one optimizer object."""

    partition = classify_trainable_parameters(model)
    policy_values = _validate_lr_triplet("policy", policy_lr)
    draft_values = _validate_lr_triplet("dflash", draft_lr)
    policy_params = [
        param for param in model.parameters() if param.requires_grad and id(param) in partition.policy_ids
    ]
    draft_params = [
        param for param in model.parameters() if param.requires_grad and id(param) in partition.draft_ids
    ]

    def group(params: list[nn.Parameter], role: str, values: dict[str, float]) -> dict:
        return {
            "params": params,
            "joint_role": role,
            "init_lr": values["init"],
            "max_lr": values["max"],
            "min_lr": values["min"],
            "lr": values["init"],
            "weight_decay": float(weight_decay),
        }

    return [
        group(policy_params, "policy", policy_values),
        group(draft_params, "dflash", draft_values),
    ]


class JointLRScheduler:
    """One clock and one normalized shape for policy and DFlash groups."""

    _VALID_STYLES = frozenset({"constant", "linear", "cosine"})

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int,
        total_steps: int,
        decay_style: str,
    ) -> None:
        if warmup_steps < 0 or total_steps <= warmup_steps:
            raise ValueError("require 0 <= warmup_steps < total_steps")
        if decay_style not in self._VALID_STYLES:
            raise ValueError(f"unsupported decay style: {decay_style}")
        roles = {group.get("joint_role") for group in optimizer.param_groups}
        if roles != {"policy", "dflash"}:
            raise ValueError("optimizer must contain policy and dflash logical groups")
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.decay_style = decay_style
        self.step_id = 0
        self._apply()

    def _lr(self, group: dict) -> float:
        init_lr = float(group["init_lr"])
        max_lr = float(group["max_lr"])
        min_lr = float(group["min_lr"])
        if self.warmup_steps and self.step_id <= self.warmup_steps:
            progress = self.step_id / self.warmup_steps
            return init_lr + progress * (max_lr - init_lr)
        if self.decay_style == "constant":
            return max_lr
        progress = min(
            1.0,
            max(0.0, (self.step_id - self.warmup_steps) / (self.total_steps - self.warmup_steps)),
        )
        if self.decay_style == "linear":
            coefficient = 1.0 - progress
        else:
            coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coefficient * (max_lr - min_lr)

    def _apply(self) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = self._lr(group)

    def step(self) -> None:
        self.step_id += 1
        self._apply()

    def state_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "decay_style": self.decay_style,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        for key in ("warmup_steps", "total_steps", "decay_style"):
            if state[key] != getattr(self, key):
                raise ValueError(f"scheduler resume mismatch for {key}")
        self.step_id = int(state["step_id"])
        self._apply()


def optimizer_step_if_finite(
    optimizer: torch.optim.Optimizer,
    scheduler: JointLRScheduler,
    *,
    found_inf: bool,
) -> bool:
    """Advance the sole optimizer and scheduler atomically on success only."""

    if found_inf:
        return False
    optimizer.step()
    scheduler.step()
    return True


def _draft_module(model: nn.Module) -> nn.Module:
    draft = getattr(model, DFLASH_MODULE_NAME, None)
    if not isinstance(draft, nn.Module):
        raise RuntimeError("registered online_dflash module is required")
    return draft


def _state_checksum(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def export_dflash_state(model: nn.Module, output_dir: str | Path) -> dict:
    """Export only DFlash tensors plus an integrity manifest."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in _draft_module(model).state_dict().items()}
    torch.save(state, output / "dflash_state.pt")
    manifest = {
        "format": "slime-online-dflash-joint-v1",
        "parameter_count": sum(tensor.numel() for tensor in state.values()),
        "tensor_count": len(state),
        "sha256": _state_checksum(state),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_dflash_state(model: nn.Module, input_dir: str | Path) -> dict:
    """Strictly restore an exported DFlash state."""

    source = Path(input_dir)
    state = torch.load(source / "dflash_state.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    checksum = _state_checksum(state)
    if checksum != manifest["sha256"]:
        raise RuntimeError("DFlash export checksum mismatch")
    _draft_module(model).load_state_dict(state, strict=True)
    return manifest


__all__ = [
    "JointLRScheduler",
    "ParameterPartition",
    "attach_dflash_module",
    "build_detached_draft_loss",
    "build_joint_param_groups",
    "classify_trainable_parameters",
    "export_dflash_state",
    "load_dflash_state",
    "optimizer_step_if_finite",
]
