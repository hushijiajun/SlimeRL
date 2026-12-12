"""Megatron construction adapters for the synchronous DFlash branch."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable

import torch
from megatron.core.optimizer import ParamKey, get_standard_config_overrides
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from torch import nn

from . import DFLASH_MODULE_NAME, attach_dflash_module


def load_pretrained_dflash(path: str) -> nn.Module:
    """Load the exact HF/SGLang DFlash module from a local checkpoint."""

    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        torch_dtype="auto",
    )
    if not isinstance(model, nn.Module):
        raise TypeError("DFlash checkpoint did not produce a torch module")
    return model


def mark_dflash_tp_replicated_parameters(
    draft: nn.Module,
    *,
    sequence_parallel: bool,
) -> int:
    """Make Megatron sum gradients for DFlash parameters replicated over TP."""

    if not sequence_parallel:
        return 0
    count = 0
    for parameter in draft.parameters():
        parameter.sequence_parallel = True
        parameter.average_gradients_across_tp_domain = False
        count += 1
    return count


def attach_pretrained_dflash(
    policy: nn.Module,
    args: Namespace,
    *,
    loader: Callable[[str], nn.Module] = load_pretrained_dflash,
) -> nn.Module:
    path = getattr(args, "online_dflash_model_path", None)
    if not path:
        raise ValueError("--online-dflash-model-path is required")
    draft = loader(path)
    attach_dflash_module(policy, draft)
    marked = mark_dflash_tp_replicated_parameters(
        draft,
        sequence_parallel=bool(getattr(args, "sequence_parallel", False)),
    )
    setattr(policy, "_slime_online_dflash_tp_replicated_parameters", marked)
    setattr(policy, "_slime_online_dflash_source", path)
    from .runtime import install_dflash_capture

    install_dflash_capture(policy)
    return draft


def build_megatron_joint_overrides(
    config: OptimizerConfig,
    args: Namespace,
) -> dict:
    """Extend Megatron's standard grouping with one DFlash LR specification."""

    overrides = get_standard_config_overrides(config)
    draft_max_lr = float(args.online_dflash_max_lr)
    draft_min_lr = float(args.online_dflash_min_lr)
    draft_init_lr = float(args.online_dflash_warmup_init)
    if draft_min_lr < 0 or draft_max_lr < draft_min_lr:
        raise ValueError("invalid DFlash min/max LR")
    if draft_init_lr < 0 or draft_init_lr > draft_max_lr:
        raise ValueError("invalid DFlash warmup initial LR")
    key = ParamKey(name=f"*{DFLASH_MODULE_NAME}*")
    overrides[key] = {
        "joint_role": "dflash",
        "init_lr": draft_init_lr,
        "max_lr": draft_max_lr,
        "min_lr": draft_min_lr,
    }
    return overrides


class JointMegatronParamScheduler(OptimizerParamScheduler):
    """Megatron scheduler with per-group LR amplitudes and one shared clock."""

    def get_lr(self, param_group: dict) -> float:
        init_lr = float(param_group.get("init_lr", self.init_lr))
        max_lr = float(param_group.get("max_lr", self.max_lr))
        min_lr = float(param_group.get("min_lr", self.min_lr))

        if self.lr_warmup_steps > 0 and self.num_steps <= self.lr_warmup_steps:
            return init_lr + (
                (max_lr - init_lr)
                * float(self.num_steps)
                / float(self.lr_warmup_steps)
            )
        if self.lr_decay_style == "constant":
            return max_lr
        if self.num_steps > self.lr_decay_steps:
            return min_lr

        num_steps = self.num_steps - self.lr_warmup_steps
        decay_steps = self.lr_decay_steps - self.lr_warmup_steps
        progress = float(num_steps) / float(decay_steps)
        if not 0.0 <= progress <= 1.0:
            raise RuntimeError(f"invalid shared LR progress {progress}")
        if self.lr_decay_style == "linear":
            coefficient = 1.0 - progress
        elif self.lr_decay_style == "cosine":
            import math

            coefficient = 0.5 * (math.cos(math.pi * progress) + 1.0)
        else:
            # Preserve every Megatron-native schedule not specialized here.
            return super().get_lr(param_group)
        return min_lr + coefficient * (max_lr - min_lr)


def tag_policy_groups(optimizer) -> None:
    """Mark every non-DFlash Megatron group as the policy logical group."""

    for group in optimizer.param_groups:
        group.setdefault("joint_role", "policy")


def validate_joint_optimizer_coverage(model_chunks: list[nn.Module], optimizer) -> dict:
    """Validate the policy/DFlash partition for standard or sharded optimizers."""

    draft_ids: set[int] = set()
    policy_ids: set[int] = set()
    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if not param.requires_grad:
                continue
            if DFLASH_MODULE_NAME in name:
                draft_ids.add(id(param))
            else:
                policy_ids.add(id(param))
    if policy_ids & draft_ids or not policy_ids or not draft_ids:
        raise RuntimeError("policy/DFlash parameter partition is invalid")
    role_by_model_id = {
        **{parameter_id: "policy" for parameter_id in policy_ids},
        **{parameter_id: "dflash" for parameter_id in draft_ids},
    }

    components = getattr(optimizer, "chained_optimizers", [optimizer])
    distributed_components = [
        component for component in components if hasattr(component, "opt_group_ranges")
    ]
    if distributed_components:
        local_model_ids: list[int] = []
        local_role_ids = {"policy": set(), "dflash": set()}
        for component in distributed_components:
            for group_range in component.opt_group_ranges:
                role = group_range["orig_group"].get("joint_role", "policy")
                if role not in local_role_ids:
                    raise RuntimeError(f"unknown joint optimizer role {role}")
                for parameter in group_range["params"]:
                    parameter_id = id(parameter)
                    local_model_ids.append(parameter_id)
                    expected_role = role_by_model_id.get(parameter_id)
                    if expected_role is None:
                        raise RuntimeError("distributed optimizer contains a non-model parameter")
                    if expected_role != role:
                        raise RuntimeError(
                            f"distributed optimizer role mismatch: expected={expected_role} got={role}"
                        )
                    local_role_ids[role].add(parameter_id)
        if len(local_model_ids) != len(set(local_model_ids)):
            raise RuntimeError("a model parameter occurs in multiple local optimizer shards")
        global_role_counts = {
            role: len(parameter_ids) for role, parameter_ids in local_role_ids.items()
        }
        if torch.distributed.is_initialized():
            counts = torch.tensor(
                [global_role_counts["policy"], global_role_counts["dflash"]],
                dtype=torch.long,
                device=torch.cuda.current_device(),
            )
            torch.distributed.all_reduce(counts)
            global_role_counts = {
                "policy": int(counts[0].item()),
                "dflash": int(counts[1].item()),
            }
        if not global_role_counts["policy"] or not global_role_counts["dflash"]:
            raise RuntimeError("distributed optimizer must globally cover both logical roles")
        return {
            "policy_parameter_tensors": len(policy_ids),
            "dflash_parameter_tensors": len(draft_ids),
            "optimizer_local_model_parameter_tensors": len(local_model_ids),
            "optimizer_local_policy_parameter_tensors": len(local_role_ids["policy"]),
            "optimizer_local_dflash_parameter_tensors": len(local_role_ids["dflash"]),
            "optimizer_global_role_tensor_occurrences": global_role_counts,
            "distributed_optimizer": True,
        }

    optimizer_ids = [
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    ]
    if len(optimizer_ids) != len(set(optimizer_ids)):
        raise RuntimeError("a trainable parameter occurs in multiple optimizer groups")
    if set(optimizer_ids) != policy_ids | draft_ids:
        missing = (policy_ids | draft_ids) - set(optimizer_ids)
        extra = set(optimizer_ids) - (policy_ids | draft_ids)
        raise RuntimeError(f"optimizer coverage mismatch: missing={len(missing)} extra={len(extra)}")

    role_ids = {
        role: {
            id(param)
            for group in optimizer.param_groups
            if group.get("joint_role", "policy") == role
            for param in group["params"]
        }
        for role in ("policy", "dflash")
    }
    if role_ids["policy"] != policy_ids or role_ids["dflash"] != draft_ids:
        raise RuntimeError("optimizer logical role assignment is incorrect")
    return {
        "policy_parameter_tensors": len(policy_ids),
        "dflash_parameter_tensors": len(draft_ids),
        "optimizer_parameter_tensors": len(optimizer_ids),
        "distributed_optimizer": False,
    }


__all__ = [
    "JointMegatronParamScheduler",
    "attach_pretrained_dflash",
    "build_megatron_joint_overrides",
    "load_pretrained_dflash",
    "mark_dflash_tp_replicated_parameters",
    "tag_policy_groups",
    "validate_joint_optimizer_coverage",
]
