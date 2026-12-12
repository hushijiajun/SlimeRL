import json, os
from pathlib import Path

import torch
import torch.distributed as dist

from slime.backends.megatron_utils.online_dflash_joint.runtime import (
    dflash_vocab_parallel_hard_ce_terms,
    dflash_vocab_parallel_soft_ce_terms,
    gather_sequence_parallel_hidden,
    detached_vocab_parallel_embedding,
    PackedResponseAnchors,
    synchronize_packed_response_anchors,
)


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    torch.manual_seed(73)
    full_draft = torch.randn(2, 3, 8, device=device)
    full_teacher = torch.randn(2, 3, 8, device=device)
    weights = torch.rand(2, 3, device=device)
    local_draft = full_draft.chunk(2, dim=-1)[rank].detach().clone().requires_grad_(True)
    local_teacher = full_teacher.chunk(2, dim=-1)[rank].detach().clone().requires_grad_(True)
    numerator, denominator = dflash_vocab_parallel_soft_ce_terms(
        local_draft, local_teacher, weights, tp_group=dist.group.WORLD
    )
    loss = numerator / denominator
    ref_draft = full_draft.detach().clone().requires_grad_(True)
    ref = -(
        full_teacher.detach().softmax(-1) * ref_draft.log_softmax(-1)
    ).sum(-1)
    ref_loss = (ref * weights).sum() / weights.sum()
    loss.backward()
    ref_loss.backward()
    expected_grad = ref_draft.grad.chunk(2, dim=-1)[rank]
    assert torch.allclose(loss, ref_loss, atol=1e-6, rtol=1e-6)
    assert torch.allclose(local_draft.grad, expected_grad, atol=2e-6, rtol=2e-6)
    assert local_teacher.grad is None

    hard_targets = torch.tensor([[0, 4, 7], [6, 2, 5]], device=device)
    hard_weights = torch.rand(2, 3, device=device)
    hard_local = full_draft.chunk(2, dim=-1)[rank].detach().clone().requires_grad_(True)
    hard_numerator, hard_denominator = dflash_vocab_parallel_hard_ce_terms(
        hard_local, hard_targets, hard_weights, tp_group=dist.group.WORLD
    )
    hard_loss = hard_numerator / hard_denominator
    hard_ref_draft = full_draft.detach().clone().requires_grad_(True)
    hard_ref = torch.nn.functional.cross_entropy(
        hard_ref_draft.reshape(-1, 8), hard_targets.reshape(-1), reduction="none"
    ).reshape_as(hard_weights)
    hard_ref_loss = (hard_ref * hard_weights).sum() / hard_weights.sum()
    hard_loss.backward()
    hard_ref_loss.backward()
    assert torch.allclose(hard_loss, hard_ref_loss, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        hard_local.grad,
        hard_ref_draft.grad.chunk(2, dim=-1)[rank],
        atol=2e-6,
        rtol=2e-6,
    )

    full_embedding = torch.arange(24, device=device, dtype=torch.float32).reshape(8, 3)
    local_weight = full_embedding.chunk(2, dim=0)[rank].detach().clone().requires_grad_(True)

    class ShardedEmbedding:
        weight = local_weight
        vocab_start_index = rank * 4
        vocab_end_index = (rank + 1) * 4

    token_ids = torch.tensor([[0, 3, 4, 7]], device=device)
    embedded = detached_vocab_parallel_embedding(
        token_ids, ShardedEmbedding(), tp_group=dist.group.WORLD
    )
    assert torch.equal(embedded, torch.nn.functional.embedding(token_ids, full_embedding))
    assert not embedded.requires_grad

    sampled = PackedResponseAnchors(
        global_positions=torch.full((1, 3), rank + 1, device=device, dtype=torch.long),
        local_positions=torch.full((1, 3), rank + 4, device=device, dtype=torch.long),
        keep_mask=torch.full((1, 3), rank == 0, device=device, dtype=torch.bool),
        sequence_starts=[0],
    )
    sampled = synchronize_packed_response_anchors(
        sampled, tp_group=dist.group.WORLD
    )
    assert sampled.global_positions.unique().item() == 1
    assert sampled.local_positions.unique().item() == 4
    assert bool(sampled.keep_mask.all())

    local_hidden = (
        torch.arange(12, device=device, dtype=torch.float32).reshape(3, 1, 4)
        + rank * 100
    )
    gathered = gather_sequence_parallel_hidden(
        local_hidden, sequence_parallel=True, tp_group=dist.group.WORLD
    )
    expected = torch.cat([local_hidden - rank * 100, local_hidden - rank * 100 + 100], dim=0)
    assert torch.equal(gathered, expected)

    peak = torch.cuda.max_memory_allocated(device) / 1024**2
    payload = {"rank": rank, "loss": loss.item(), "peak_hbm_mib": peak}
    out = Path(os.environ["D3_WORKER_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{rank}.json").write_text(json.dumps(payload, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
