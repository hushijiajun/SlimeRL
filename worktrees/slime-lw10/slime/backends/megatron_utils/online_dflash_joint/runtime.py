"""Actor-local capture and D1 DFlash objective.

The implementation is intentionally TP=1/CP=1 for D1.  D3 owns the
sequence/tensor-parallel gather contract and removes that guard only after its
distributed parity gate passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import DFLASH_MODULE_NAME


class _AllReduceSumForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, group):
        ctx.group = group
        output = value.clone()
        torch.distributed.all_reduce(output, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def _tp_group_and_size(tp_group=None):
    if not torch.distributed.is_initialized():
        return None, 1
    if tp_group is None:
        from megatron.core import mpu
        tp_group = mpu.get_tensor_model_parallel_group()
    return tp_group, torch.distributed.get_world_size(tp_group)


class _AllReduceSumForwardBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, group):
        ctx.group = group
        output = value.clone()
        torch.distributed.all_reduce(output, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = grad_output.clone()
        torch.distributed.all_reduce(grad_input, group=ctx.group)
        return grad_input, None


def _tp_sum_forward(value: torch.Tensor, group):
    return _AllReduceSumForward.apply(value, group)


def _tp_sum_forward_backward(value: torch.Tensor, group):
    return _AllReduceSumForwardBackward.apply(value, group)


def gather_sequence_parallel_hidden(
    value: torch.Tensor,
    *,
    sequence_parallel: bool,
    tp_group=None,
) -> torch.Tensor:
    """Gather detached [S/TP,B,H] captures into rank-ordered [S,B,H]."""

    if not sequence_parallel:
        return value
    group, world_size = _tp_group_and_size(tp_group)
    if world_size == 1:
        return value
    outputs = [torch.empty_like(value) for _ in range(world_size)]
    torch.distributed.all_gather(outputs, value.contiguous(), group=group)
    return torch.cat(outputs, dim=0)


@dataclass
class PackedResponseAnchors:
    """Per-response SpecForge anchors mapped into one packed actor row."""

    def __init__(
        self,
        global_positions: torch.Tensor,
        local_positions: torch.Tensor,
        keep_mask: torch.Tensor,
        sequence_starts: list[int],
    ) -> None:
        self.global_positions = global_positions
        self.local_positions = local_positions
        self.keep_mask = keep_mask
        self.sequence_starts = sequence_starts


@dataclass
class DFlashCapture:
    target_layer_ids: tuple[int, ...]
    sequence_parallel: bool = False
    sequence_gather: Callable[[torch.Tensor], torch.Tensor] | None = None
    active: bool = False
    forward_id: int = 0
    values: dict[int, torch.Tensor] = field(default_factory=dict)
    hook_handles: list[Any] = field(default_factory=list)
    duplicate_records: int = 0

    def begin(self) -> int:
        self.forward_id += 1
        self.values.clear()
        self.active = True
        return self.forward_id

    def record(self, layer_id: int, output: Any) -> None:
        if not self.active:
            return
        if layer_id in self.values:
            self.duplicate_records += 1
            return
        value = output[0] if isinstance(output, tuple) else output
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"capture layer {layer_id} did not return a tensor")
        self.values[layer_id] = value

    def consume(self) -> list[torch.Tensor]:
        self.active = False
        missing = [layer for layer in self.target_layer_ids if layer not in self.values]
        if missing:
            raise RuntimeError(f"missing DFlash capture layers: {missing}")
        result = []
        for layer in self.target_layer_ids:
            value = self.values[layer].detach()
            if self.sequence_gather is not None:
                value = self.sequence_gather(value)
            else:
                value = gather_sequence_parallel_hidden(
                    value, sequence_parallel=self.sequence_parallel
                )
            # Megatron transformer layers use [sequence, batch, hidden].
            if value.ndim != 3:
                raise RuntimeError(f"capture layer {layer} has shape {tuple(value.shape)}")
            result.append(value.transpose(0, 1).contiguous())
        self.values.clear()
        return result


def _root_with_dflash(model: nn.Module) -> nn.Module:
    current = model
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        if isinstance(getattr(current, DFLASH_MODULE_NAME, None), nn.Module):
            return current
        child = getattr(current, "module", None)
        if not isinstance(child, nn.Module):
            break
        current = child
    raise RuntimeError("could not find registered online_dflash module")


def install_dflash_capture(model: nn.Module) -> DFlashCapture:
    root = _root_with_dflash(model)
    existing = getattr(root, "_slime_dflash_capture", None)
    if isinstance(existing, DFlashCapture):
        return existing

    draft = getattr(root, DFLASH_MODULE_NAME)
    layer_ids = tuple(int(layer) for layer in draft.target_layer_ids)
    layers = root.decoder.layers
    if not layer_ids or max(layer_ids) >= len(layers):
        raise RuntimeError(
            f"DFlash target layers {layer_ids} do not fit actor with {len(layers)} layers"
        )
    capture = DFlashCapture(
        target_layer_ids=layer_ids,
        sequence_parallel=bool(getattr(getattr(root, "config", None), "sequence_parallel", False)),
    )
    for layer_id in layer_ids:
        handle = layers[layer_id].register_forward_hook(
            lambda _module, _inputs, output, layer_id=layer_id: capture.record(layer_id, output)
        )
        capture.hook_handles.append(handle)
    # A plain dataclass is deliberately not a registered nn.Module.
    object.__setattr__(root, "_slime_dflash_capture", capture)
    return capture


def begin_dflash_capture(model: nn.Module) -> int:
    root = _root_with_dflash(model)
    capture = getattr(root, "_slime_dflash_capture", None)
    if not isinstance(capture, DFlashCapture):
        capture = install_dflash_capture(root)
    return capture.begin()


def consume_dflash_capture(model: nn.Module) -> list[torch.Tensor]:
    root = _root_with_dflash(model)
    capture = getattr(root, "_slime_dflash_capture", None)
    if not isinstance(capture, DFlashCapture):
        raise RuntimeError("DFlash capture was not installed")
    return capture.consume()


def create_dflash_sdpa_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    sequence_length: int,
    block_size: int,
    device: torch.device,
    sliding_window: int | None = None,
    anchor_sequence_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """SpecForge-compatible dense boolean DFlash attention mask."""

    batch_size, num_blocks = anchor_positions.shape
    query_length = num_blocks * block_size
    kv_length = sequence_length + query_length
    q_indices = torch.arange(query_length, device=device).view(1, 1, -1, 1)
    kv_indices = torch.arange(kv_length, device=device).view(1, 1, 1, -1)
    q_block_ids = q_indices // block_size
    q_block_offsets = q_indices % block_size
    anchor_expanded = anchor_positions.view(batch_size, 1, num_blocks, 1).repeat_interleave(
        block_size, dim=2
    )
    context = (kv_indices < sequence_length) & (kv_indices < anchor_expanded)
    if anchor_sequence_starts is not None:
        if anchor_sequence_starts.shape != anchor_positions.shape:
            raise ValueError("anchor sequence starts must match anchor positions")
        starts_expanded = anchor_sequence_starts.view(
            batch_size, 1, num_blocks, 1
        ).repeat_interleave(block_size, dim=2)
        context &= kv_indices >= starts_expanded
    if sliding_window is not None:
        lower_bound = anchor_expanded + q_block_offsets - (sliding_window - 1)
        context &= kv_indices >= lower_bound
    is_draft = kv_indices >= sequence_length
    kv_block_ids = (kv_indices - sequence_length) // block_size
    draft = is_draft & (q_block_ids == kv_block_ids)
    if sliding_window is not None:
        kv_offsets = (kv_indices - sequence_length) % block_size
        draft &= kv_offsets <= q_block_offsets
    valid = block_keep_mask.view(batch_size, 1, num_blocks, 1).repeat_interleave(
        block_size, dim=2
    )
    return (context | draft) & valid


def _sample_anchors(
    loss_mask: torch.Tensor,
    num_anchors: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, sequence_length = loss_mask.shape
    candidates = max(sequence_length - 1, 0)
    valid = (loss_mask[:, :candidates] > 0.5) & (
        loss_mask[:, 1 : candidates + 1] > 0.5
    )
    counts = valid.sum(dim=1)
    width = min(int(num_anchors), int(counts.max().item()))
    if width <= 0:
        raise RuntimeError("DFlash objective requires two consecutive response tokens")
    random_values = torch.rand(valid.shape, device=valid.device)
    random_values.masked_fill_(~valid, 2.0)
    selected = random_values.argsort(dim=1)[:, :width]
    keep = torch.arange(width, device=valid.device).unsqueeze(0) < counts.clamp(max=width).unsqueeze(1)
    sentinel = candidates
    selected = torch.where(keep, selected, torch.full_like(selected, sentinel))
    selected = selected.sort(dim=1).values
    keep = selected < sentinel
    return torch.where(keep, selected, 0), keep


def sample_packed_response_anchors(
    loss_mask: torch.Tensor,
    total_lengths: list[int],
    response_lengths: list[int],
    num_anchors: int,
) -> PackedResponseAnchors:
    """Run the SpecForge sampler per response, then map anchors to packed offsets."""

    if loss_mask.ndim != 2 or loss_mask.shape[0] != 1:
        raise ValueError("packed DFlash loss mask must have shape [1, sequence]")
    if len(total_lengths) != len(response_lengths) or not total_lengths:
        raise ValueError("total_lengths and response_lengths must be non-empty and aligned")
    if any(total <= 0 or response < 0 or response > total for total, response in zip(
        total_lengths, response_lengths, strict=True
    )):
        raise ValueError("invalid packed response lengths")
    packed_length = sum(total_lengths)
    if packed_length > loss_mask.shape[1]:
        raise ValueError("packed sequence lengths exceed the loss mask")

    max_length = max(total_lengths)
    padded = loss_mask.new_zeros((len(total_lengths), max_length))
    starts: list[int] = []
    offset = 0
    for row, total in enumerate(total_lengths):
        starts.append(offset)
        padded[row, :total] = loss_mask[0, offset : offset + total]
        offset += total

    local_positions, keep_mask = _sample_anchors(padded, num_anchors)
    start_tensor = torch.tensor(starts, device=loss_mask.device, dtype=local_positions.dtype)
    global_rows = local_positions + start_tensor.unsqueeze(1)
    global_rows = torch.where(keep_mask, global_rows, torch.zeros_like(global_rows))
    return PackedResponseAnchors(
        global_positions=global_rows.reshape(1, -1),
        local_positions=local_positions,
        keep_mask=keep_mask,
        sequence_starts=starts,
    )


def synchronize_packed_response_anchors(
    sampled: PackedResponseAnchors,
    *,
    tp_group=None,
) -> PackedResponseAnchors:
    """Broadcast TP-rank0 anchors so replicated DFlash inputs are identical."""

    group, world_size = _tp_group_and_size(tp_group)
    if world_size == 1:
        return sampled
    source = torch.distributed.get_global_rank(group, 0)
    for tensor in (
        sampled.global_positions,
        sampled.local_positions,
        sampled.keep_mask,
    ):
        torch.distributed.broadcast(tensor, src=source, group=group)
    return sampled


def packed_context_position_ids(
    total_lengths: list[int],
    padded_sequence_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Reset rotary positions at every packed-sequence boundary."""

    positions = [torch.arange(total, device=device) for total in total_lengths]
    used = sum(total_lengths)
    if used > padded_sequence_length:
        raise ValueError("packed lengths exceed padded sequence length")
    if used < padded_sequence_length:
        positions.append(torch.zeros(padded_sequence_length - used, device=device, dtype=torch.long))
    return torch.cat(positions).to(dtype=torch.long).unsqueeze(0)


def iter_dflash_block_chunks(num_blocks: int, chunk_blocks: int):
    """Yield bounded [start,end) block ranges for memory-safe DFlash forwards."""

    if num_blocks < 0 or chunk_blocks <= 0:
        raise ValueError("invalid DFlash block chunking")
    for start in range(0, num_blocks, chunk_blocks):
        yield start, min(start + chunk_blocks, num_blocks)


def detached_vocab_parallel_embedding(
    token_ids: torch.Tensor,
    embedding,
    *,
    tp_group=None,
) -> torch.Tensor:
    """Use live detached embedding weights without gathering the vocab table."""

    weight = embedding.weight.detach()
    start = getattr(embedding, "vocab_start_index", None)
    end = getattr(embedding, "vocab_end_index", None)
    if start is None or end is None:
        return F.embedding(token_ids, weight)
    outside = (token_ids < int(start)) | (token_ids >= int(end))
    local_ids = (token_ids - int(start)).masked_fill(outside, 0)
    output = F.embedding(local_ids, weight).masked_fill(outside.unsqueeze(-1), 0)
    group, world_size = _tp_group_and_size(tp_group)
    if world_size > 1:
        torch.distributed.all_reduce(output, group=group)
    return output


def build_dflash_targets(
    tokens: torch.Tensor,
    loss_mask: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    block_size: int,
    gamma: float,
    anchor_sequence_ends: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build SpecForge same-position targets without crossing packed sequences."""

    batch_size, sequence_length = tokens.shape
    offsets = torch.arange(block_size, device=tokens.device).view(1, 1, -1)
    raw_indices = anchor_positions.unsqueeze(-1) + offsets
    if anchor_sequence_ends is None:
        ends = torch.full_like(anchor_positions, sequence_length)
    else:
        if anchor_sequence_ends.shape != anchor_positions.shape:
            raise ValueError("anchor sequence ends must match anchor positions")
        ends = anchor_sequence_ends
    in_bounds = raw_indices < ends.unsqueeze(-1)
    safe_indices = torch.minimum(
        raw_indices,
        (ends.unsqueeze(-1) - 1).clamp_min(0),
    ).clamp(min=0, max=sequence_length - 1)
    target_ids = torch.gather(
        tokens.unsqueeze(1).expand(batch_size, anchor_positions.shape[1], -1),
        2,
        safe_indices,
    )
    response_weights = torch.gather(
        loss_mask.unsqueeze(1).expand(batch_size, anchor_positions.shape[1], -1),
        2,
        safe_indices,
    ).float()
    positions = torch.arange(block_size, device=tokens.device).view(1, 1, -1)
    decay = torch.exp(-((positions - 1).clamp_min(0).float()) / gamma)
    weights = (
        block_keep_mask.unsqueeze(-1).float()
        * in_bounds.float()
        * (positions > 0).float()
        * response_weights
        * decay
    )
    return target_ids, (safe_indices - 1).clamp_min(0), weights


def _detached_output_head(root: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    # Project directly with this TP rank's frozen vocabulary shard. Calling
    # ColumnParallelLinear here can honor the actor's configured gather_output
    # and materialize the full vocabulary during training, which both breaks
    # shard parity with policy logits and wastes HBM.
    weight = root.output_layer.weight.detach()
    return F.linear(hidden, weight)


def _assert_d3_parallel_contract(root: nn.Module) -> None:
    if not torch.distributed.is_initialized():
        return
    from megatron.core import mpu

    tp_size = mpu.get_tensor_model_parallel_world_size()
    if tp_size not in (1, 2):
        raise RuntimeError("D3 online DFlash objective supports TP=1 or TP=2")
    if tp_size > 1 and not bool(getattr(root.config, "sequence_parallel", False)):
        raise RuntimeError("D3 TP=2 requires sequence parallel")
    if mpu.get_context_parallel_world_size() != 1:
        raise RuntimeError("D3 online DFlash objective remains CP=1 only")


def dflash_hard_ce_terms(
    draft_logits: torch.Tensor,
    target_ids: torch.Tensor,
    weight_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weighted hard-label CE numerator and denominator."""

    if draft_logits.shape[:-1] != target_ids.shape:
        raise ValueError("target ids must match logits without vocab dimension")
    if target_ids.shape != weight_mask.shape:
        raise ValueError("weight mask must match target ids")
    token_ce = F.cross_entropy(
        draft_logits.float().reshape(-1, draft_logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape_as(weight_mask)
    return (token_ce * weight_mask).sum(), weight_mask.sum()


def dflash_vocab_parallel_hard_ce_terms(
    draft_logits: torch.Tensor,
    target_ids: torch.Tensor,
    weight_mask: torch.Tensor,
    *,
    tp_group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard-label CE over vocab shards without gathering vocabulary logits."""

    if draft_logits.shape[:-1] != target_ids.shape:
        raise ValueError("target ids must match logits without vocab dimension")
    if target_ids.shape != weight_mask.shape:
        raise ValueError("weight mask must match target ids")
    group, world_size = _tp_group_and_size(tp_group)
    if world_size == 1:
        return dflash_hard_ce_terms(draft_logits, target_ids, weight_mask)

    draft = draft_logits.float()
    draft_max = draft.detach().amax(dim=-1, keepdim=True)
    torch.distributed.all_reduce(
        draft_max, op=torch.distributed.ReduceOp.MAX, group=group
    )
    draft_exp_sum = _tp_sum_forward_backward(
        torch.exp(draft - draft_max).sum(dim=-1, keepdim=True), group
    )
    log_normalizer = draft_max.squeeze(-1) + torch.log(draft_exp_sum.squeeze(-1))

    tp_rank = torch.distributed.get_rank(group)
    local_vocab = draft.shape[-1]
    vocab_start = tp_rank * local_vocab
    vocab_end = vocab_start + local_vocab
    owns_target = (target_ids >= vocab_start) & (target_ids < vocab_end)
    local_target = (target_ids - vocab_start).clamp(0, local_vocab - 1)
    local_target_logit = torch.gather(
        draft, -1, local_target.unsqueeze(-1)
    ).squeeze(-1)
    # Only the shard owning the hard target contributes this token's CE.
    # The forward-only SUM reconstructs the scalar globally; during backward,
    # the log-normalizer collective receives one upstream contribution total,
    # not one duplicated contribution per TP rank.
    local_ce = (log_normalizer - local_target_logit) * owns_target
    token_ce = _tp_sum_forward(local_ce, group)
    return (token_ce * weight_mask).sum(), weight_mask.sum()


def dflash_vocab_parallel_soft_ce_terms(
    draft_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    weight_mask: torch.Tensor,
    *,
    tp_group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detached soft CE over vocab shards without gathering the vocabulary."""

    if draft_logits.shape != teacher_logits.shape:
        raise ValueError(
            "draft and teacher vocab shards must have identical shape: "
            f"draft={tuple(draft_logits.shape)} teacher={tuple(teacher_logits.shape)}"
        )
    if draft_logits.shape[:-1] != weight_mask.shape:
        raise ValueError("weight mask must match logits without vocab dimension")
    group, world_size = _tp_group_and_size(tp_group)
    if world_size == 1:
        return dflash_soft_ce_terms(draft_logits, teacher_logits, weight_mask)

    teacher = teacher_logits.detach().float()
    teacher_max = teacher.amax(dim=-1, keepdim=True)
    torch.distributed.all_reduce(
        teacher_max, op=torch.distributed.ReduceOp.MAX, group=group
    )
    teacher_exp = torch.exp(teacher - teacher_max)
    teacher_sum = teacher_exp.sum(dim=-1, keepdim=True)
    torch.distributed.all_reduce(teacher_sum, group=group)
    teacher_probs = teacher_exp / teacher_sum

    draft = draft_logits.float()
    draft_max = draft.detach().amax(dim=-1, keepdim=True)
    torch.distributed.all_reduce(
        draft_max, op=torch.distributed.ReduceOp.MAX, group=group
    )
    draft_exp_sum = _tp_sum_forward_backward(
        torch.exp(draft - draft_max).sum(dim=-1, keepdim=True), group
    )
    local_log_probs = draft - draft_max - torch.log(draft_exp_sum)
    local_ce = -(teacher_probs * local_log_probs).sum(dim=-1)
    global_ce = _tp_sum_forward(local_ce, group)
    return (global_ce * weight_mask).sum(), weight_mask.sum()


def dflash_soft_ce_terms(
    draft_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    weight_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weighted detached-teacher soft-CE numerator and denominator."""

    teacher_probs = F.softmax(teacher_logits.detach().float(), dim=-1)
    token_ce = -(
        teacher_probs * F.log_softmax(draft_logits.float(), dim=-1)
    ).sum(dim=-1)
    return (token_ce * weight_mask).sum(), weight_mask.sum()


def compute_dflash_joint_loss(
    args,
    batch: dict,
    policy_logits: torch.Tensor,
    model: nn.Module,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute chunked detached self-logit CE on the actor device."""

    root = _root_with_dflash(model)
    _assert_d3_parallel_contract(root)
    draft = getattr(root, DFLASH_MODULE_NAME)
    captured = consume_dflash_capture(root)
    target_hidden = torch.cat(captured, dim=-1)
    tokens = batch["tokens"]
    loss_mask = batch["full_loss_masks"]
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise RuntimeError("D1 gate requires one packed token row per microbatch")
    if policy_logits.shape[:2] != tokens.shape:
        raise RuntimeError(
            f"policy logits/token shape mismatch: {tuple(policy_logits.shape)} vs {tuple(tokens.shape)}"
        )
    if target_hidden.shape[:2] != tokens.shape:
        raise RuntimeError(
            f"captured hidden/token shape mismatch: {tuple(target_hidden.shape)} vs {tuple(tokens.shape)}"
        )

    num_anchors = int(getattr(args, "online_dflash_num_anchors", 512))
    gamma = float(getattr(args, "online_dflash_loss_decay_gamma", 7.0))
    chunk_blocks = int(getattr(args, "online_dflash_objective_chunk_blocks", 4))
    if gamma <= 0 or chunk_blocks <= 0:
        raise ValueError("DFlash gamma and objective chunk size must be positive")

    batch_size, sequence_length = tokens.shape
    total_lengths = [int(value) for value in batch.get("total_lengths", [sequence_length])]
    response_lengths = [
        int(value)
        for value in batch.get(
            "response_lengths",
            [int((loss_mask > 0.5).sum().item())],
        )
    ]
    sampled = synchronize_packed_response_anchors(
        sample_packed_response_anchors(
            loss_mask, total_lengths, response_lengths, num_anchors
        )
    )
    anchors = sampled.global_positions
    block_keep = sampled.keep_mask.reshape(1, -1)
    local_anchors = sampled.local_positions.reshape(1, -1)
    anchor_starts = torch.tensor(
        sampled.sequence_starts, device=tokens.device, dtype=anchors.dtype
    ).unsqueeze(1).expand_as(sampled.local_positions).reshape(1, -1)
    block_size = int(draft.block_size)
    num_blocks = anchors.shape[1]
    device = tokens.device

    forward_chunk_blocks = int(
        getattr(args, "online_dflash_forward_chunk_blocks", 64)
    )
    if forward_chunk_blocks <= 0:
        raise ValueError("DFlash forward chunk size must be positive")

    embedding = root.embedding.word_embeddings
    context_positions = packed_context_position_ids(
        total_lengths, sequence_length, device
    )
    offsets = torch.arange(block_size, device=device).view(1, 1, -1)
    sequence_ends = [
        start + total
        for start, total in zip(sampled.sequence_starts, total_lengths, strict=True)
    ]
    anchor_ends = torch.tensor(
        sequence_ends, device=device, dtype=anchors.dtype
    ).unsqueeze(1).expand_as(sampled.local_positions).reshape(1, -1)
    _target_ids, teacher_indices, weight_mask = build_dflash_targets(
        tokens,
        loss_mask,
        anchors,
        block_keep,
        block_size,
        gamma,
        anchor_sequence_ends=anchor_ends,
    )
    detached_policy_logits = policy_logits.detach()
    numerator = target_hidden.new_zeros((), dtype=torch.float32)
    denominator = weight_mask.sum().clamp_min(1.0)

    for forward_start, forward_end in iter_dflash_block_chunks(
        num_blocks, forward_chunk_blocks
    ):
        chunk_anchors = anchors[:, forward_start:forward_end]
        chunk_local_anchors = local_anchors[:, forward_start:forward_end]
        chunk_keep = block_keep[:, forward_start:forward_end]
        chunk_anchor_starts = anchor_starts[:, forward_start:forward_end]
        forward_blocks = forward_end - forward_start

        noise_ids = torch.full(
            (batch_size, forward_blocks * block_size),
            int(draft.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        noise_starts = torch.arange(forward_blocks, device=device) * block_size
        anchor_tokens = torch.gather(
            tokens, 1, chunk_anchors.clamp(0, sequence_length - 1)
        )
        noise_ids[
            torch.arange(batch_size, device=device).unsqueeze(1),
            noise_starts.unsqueeze(0).expand(batch_size, -1),
        ] = anchor_tokens.masked_fill(~chunk_keep, int(draft.mask_token_id))
        noise_embedding = detached_vocab_parallel_embedding(noise_ids, embedding)

        draft_positions = chunk_local_anchors.unsqueeze(-1) + offsets
        position_ids = torch.cat(
            [context_positions, draft_positions.reshape(batch_size, -1)],
            dim=1,
        )
        attention_mask = create_dflash_sdpa_mask(
            chunk_anchors,
            chunk_keep,
            sequence_length,
            block_size,
            device,
            sliding_window=getattr(draft, "sliding_window", None),
            anchor_sequence_starts=chunk_anchor_starts,
        )
        detached_target_hidden = target_hidden.detach()

        def _draft_forward(
            checkpoint_noise_embedding,
            checkpoint_target_hidden,
            checkpoint_position_ids,
            checkpoint_attention_mask,
        ):
            return draft(
                position_ids=checkpoint_position_ids,
                noise_embedding=checkpoint_noise_embedding,
                target_hidden=checkpoint_target_hidden,
                attention_mask=checkpoint_attention_mask,
            )

        if getattr(args, "online_dflash_forward_checkpoint", False):
            draft_output = checkpoint(
                _draft_forward,
                noise_embedding,
                detached_target_hidden,
                position_ids,
                attention_mask,
                use_reentrant=False,
            )
        else:
            draft_output = _draft_forward(
                noise_embedding,
                detached_target_hidden,
                position_ids,
                attention_mask,
            )
        draft_hidden = draft_output.reshape(batch_size, forward_blocks, block_size, -1)

        for objective_start, objective_end in iter_dflash_block_chunks(
            forward_blocks, chunk_blocks
        ):
            global_start = forward_start + objective_start
            global_end = forward_start + objective_end
            draft_logits = _detached_output_head(
                root,
                draft_hidden[:, objective_start:objective_end].reshape(
                    batch_size, -1, draft_hidden.shape[-1]
                ),
            ).reshape(
                batch_size,
                objective_end - objective_start,
                block_size,
                -1,
            )
            chunk_teacher_indices = teacher_indices[:, global_start:global_end]
            teacher_logits = torch.gather(
                detached_policy_logits.unsqueeze(1).expand(
                    -1, objective_end - objective_start, -1, -1
                ),
                2,
                chunk_teacher_indices.unsqueeze(-1).expand(
                    -1, -1, -1, detached_policy_logits.shape[-1]
                ),
            )
            objective = getattr(args, "online_dflash_objective", "soft")
            chunk_weights = weight_mask[:, global_start:global_end]
            if objective == "hard":
                chunk_numerator, _chunk_denominator = (
                    dflash_vocab_parallel_hard_ce_terms(
                        draft_logits,
                        _target_ids[:, global_start:global_end],
                        chunk_weights,
                    )
                )
            elif objective == "soft":
                chunk_numerator, _chunk_denominator = (
                    dflash_vocab_parallel_soft_ce_terms(
                        draft_logits,
                        teacher_logits,
                        chunk_weights,
                    )
                )
            else:
                raise ValueError(f"unknown online DFlash objective: {objective}")
            numerator = numerator + chunk_numerator
        del attention_mask, draft_hidden, noise_embedding, noise_ids

    loss = numerator / denominator
    metrics = {
        "dflash_loss": loss.detach(),
        "dflash_anchor_count": block_keep.sum().detach().float(),
        "dflash_response_count": loss.new_tensor(len(total_lengths)).detach(),
        "dflash_short_anchor_response_count": (
            sampled.keep_mask.sum(dim=1) < num_anchors
        ).sum().detach().float(),
        "dflash_weighted_slot_count": denominator.detach(),
    }
    return loss, metrics


__all__ = [
    "DFlashCapture",
    "begin_dflash_capture",
    "compute_dflash_joint_loss",
    "consume_dflash_capture",
    "create_dflash_sdpa_mask",
    "install_dflash_capture",
]
