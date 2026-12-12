import torch
from torch import nn

from slime.backends.megatron_utils.online_dflash_joint.runtime import DFlashCapture
from slime.backends.megatron_utils.online_dflash_joint.integration import (
    mark_dflash_tp_replicated_parameters,
)


def test_d3_capture_ignores_recompute_duplicates_and_gathers_sp_in_sequence_order():
    gathered = []

    def fake_gather(value):
        gathered.append(value.clone())
        return torch.cat([value, value + 100], dim=0)

    capture = DFlashCapture(
        target_layer_ids=(1, 3),
        sequence_parallel=True,
        sequence_gather=fake_gather,
    )
    capture.begin()
    first1 = torch.arange(12.0).reshape(3, 1, 4)
    first3 = torch.arange(12.0, 24.0).reshape(3, 1, 4)
    capture.record(1, first1)
    capture.record(3, first3)
    capture.record(1, first1 + 999)
    capture.record(3, first3 + 999)
    values = capture.consume()
    assert capture.duplicate_records == 2
    assert len(gathered) == 2
    assert values[0].shape == (1, 6, 4)
    assert torch.equal(values[0][0, :3], first1[:, 0])
    assert torch.equal(values[0][0, 3:], first1[:, 0] + 100)


def test_d3_dflash_parameters_are_marked_for_tp_sum_not_average():
    module = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    count = mark_dflash_tp_replicated_parameters(module, sequence_parallel=True)
    assert count == len(list(module.parameters()))
    for parameter in module.parameters():
        assert parameter.sequence_parallel is True
        assert not getattr(parameter, "average_gradients_across_tp_domain", False)


def test_d3_forward_chunks_cap_dense_attention_blocks():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        iter_dflash_block_chunks,
    )

    chunks = list(iter_dflash_block_chunks(4100, 64))
    assert chunks[0] == (0, 64)
    assert chunks[-1] == (4096, 4100)
    assert len(chunks) == 65
    assert max(end - start for start, end in chunks) == 64


def test_d4_hard_ce_matches_dense_cross_entropy_and_preserves_draft_gradient():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        dflash_hard_ce_terms,
    )

    logits = torch.tensor(
        [[[[2.0, -1.0, 0.5], [0.1, 0.7, -0.2]]]], requires_grad=True
    )
    targets = torch.tensor([[[0, 2]]])
    weights = torch.tensor([[[1.0, 0.25]]])
    numerator, denominator = dflash_hard_ce_terms(logits, targets, weights)
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), targets.reshape(-1), reduction="none"
    ).reshape_as(weights)
    assert torch.allclose(numerator, torch.sum(expected * weights))
    assert torch.allclose(denominator, weights.sum())
    (numerator / denominator).backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad)


def test_d4_joint_role_telemetry_separates_gradient_and_update_norms():
    from slime.backends.megatron_utils.online_dflash_joint.telemetry import (
        joint_role_grad_norms,
        joint_role_update_stats,
        snapshot_joint_parameters,
    )

    model = nn.Module()
    model.policy = nn.Linear(3, 2, bias=False)
    model.online_dflash = nn.Linear(3, 2, bias=False)
    optimizer = torch.optim.SGD(
        [
            {"params": model.policy.parameters(), "lr": 0.1, "joint_role": "policy"},
            {"params": model.online_dflash.parameters(), "lr": 0.2, "joint_role": "dflash"},
        ]
    )
    before = snapshot_joint_parameters([model])
    value = model.policy(torch.ones(1, 3)).sum() + model.online_dflash(torch.ones(1, 3)).sum()
    value.backward()
    gradients = joint_role_grad_norms([model])
    assert gradients["policy"] > 0
    assert gradients["dflash"] > 0
    optimizer.step()
    updates = joint_role_update_stats([model], before)
    assert updates["policy"]["update_norm"] > 0
    assert updates["dflash"]["update_norm"] > 0
    assert updates["policy"]["update_to_weight_norm"] > 0
    assert updates["dflash"]["update_to_weight_norm"] > 0
