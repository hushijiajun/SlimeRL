from argparse import Namespace
import math
import pytest

import torch
import torch.nn.functional as F
from torch import nn

from slime.backends.megatron_utils.online_dflash_joint import attach_dflash_module
from slime.backends.megatron_utils.online_dflash_joint import runtime as runtime_module
from slime.backends.megatron_utils.online_dflash_joint.runtime import (
    begin_dflash_capture,
    compute_dflash_joint_loss,
    consume_dflash_capture,
    install_dflash_capture,
)


class TinyOutputHead(nn.Linear):
    def forward(self, input_, weight=None, runtime_gather_output=None):
        return F.linear(input_, self.weight if weight is None else weight), None


class TinyDraft(nn.Module):
    target_layer_ids = [0, 1, 2, 3, 4]
    block_size = 4
    mask_token_id = 12
    sliding_window = None

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(20, 4, bias=False)
        self.out = nn.Linear(4, 4, bias=False)

    def forward(self, *, position_ids, noise_embedding, target_hidden, attention_mask):
        context = self.fc(target_hidden).mean(dim=1, keepdim=True)
        return self.out(noise_embedding + context)


class TinyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Module()
        self.embedding.word_embeddings = nn.Embedding(13, 4)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])
        self.output_layer = TinyOutputHead(4, 13, bias=False)
        attach_dflash_module(self, TinyDraft())

    def forward(self, input_ids):
        hidden = self.embedding.word_embeddings(input_ids).transpose(0, 1)
        for layer in self.decoder.layers:
            hidden = torch.tanh(layer(hidden))
        logits, _ = self.output_layer(hidden)
        return logits.transpose(0, 1)


def test_capture_collects_exact_layers_once_and_detaches_on_consume():
    model = TinyActor()
    install_dflash_capture(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    begin_dflash_capture(model)
    logits = model(tokens)
    hidden = consume_dflash_capture(model)
    assert logits.shape == (1, 6, 13)
    assert len(hidden) == 5
    assert all(value.shape == (1, 6, 4) for value in hidden)
    assert all(not value.requires_grad for value in hidden)


def test_actor_local_objective_detaches_all_policy_signals():
    torch.manual_seed(17)
    model = TinyActor()
    install_dflash_capture(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    begin_dflash_capture(model)
    logits = model(tokens)
    logits.retain_grad()
    batch = {
        "tokens": tokens,
        "full_loss_masks": torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0]], dtype=torch.float32),
    }
    args = Namespace(
        online_dflash_num_anchors=2,
        online_dflash_loss_decay_gamma=7.0,
        online_dflash_objective_chunk_blocks=1,
    )
    loss, metrics = compute_dflash_joint_loss(args, batch, logits, model)
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["dflash_loss"].item() == loss.detach().item()
    assert metrics["dflash_anchor_count"].item() == 2
    assert logits.grad is None
    assert model.embedding.word_embeddings.weight.grad is None
    assert model.output_layer.weight.grad is None
    assert all(layer.weight.grad is None for layer in model.decoder.layers)
    assert all(param.grad is not None for param in model.online_dflash.parameters())


def test_dflash_forward_checkpoint_is_used_and_preserves_draft_gradients(monkeypatch):
    torch.manual_seed(17)
    model = TinyActor()
    install_dflash_capture(model)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    begin_dflash_capture(model)
    logits = model(tokens)
    batch = {
        "tokens": tokens,
        "full_loss_masks": torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1, 0]], dtype=torch.float32
        ),
    }
    calls = []

    def fake_checkpoint(function, *inputs, **kwargs):
        calls.append(kwargs)
        return function(*inputs)

    monkeypatch.setattr(runtime_module, "checkpoint", fake_checkpoint, raising=False)
    args = Namespace(
        online_dflash_num_anchors=2,
        online_dflash_loss_decay_gamma=7.0,
        online_dflash_objective_chunk_blocks=1,
        online_dflash_forward_chunk_blocks=16,
        online_dflash_forward_checkpoint=True,
    )
    loss, _metrics = compute_dflash_joint_loss(args, batch, logits, model)
    loss.backward()

    assert calls == [{"use_reentrant": False}]
    assert all(
        param.grad is not None and torch.isfinite(param.grad).all()
        for param in model.online_dflash.parameters()
    )


def test_dflash_forward_checkpoint_matches_eager_loss_and_gradients():
    def run(model, enabled):
        install_dflash_capture(model)
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        begin_dflash_capture(model)
        logits = model(tokens)
        batch = {
            "tokens": tokens,
            "full_loss_masks": torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0]], dtype=torch.float32),
        }
        torch.manual_seed(41)
        args = Namespace(
            online_dflash_num_anchors=2,
            online_dflash_loss_decay_gamma=7.0,
            online_dflash_objective_chunk_blocks=1,
            online_dflash_forward_chunk_blocks=1,
            online_dflash_forward_checkpoint=enabled,
        )
        loss, _metrics = compute_dflash_joint_loss(args, batch, logits, model)
        loss.backward()
        grads = [
            param.grad.detach().clone()
            for param in model.online_dflash.parameters()
        ]
        return loss.detach(), grads

    torch.manual_seed(23)
    eager = TinyActor()
    torch.manual_seed(23)
    checkpointed = TinyActor()

    eager_loss, eager_grads = run(eager, False)
    checkpointed_loss, checkpointed_grads = run(checkpointed, True)

    torch.testing.assert_close(checkpointed_loss, eager_loss)
    assert len(checkpointed_grads) == len(eager_grads)
    for checkpointed_grad, eager_grad in zip(checkpointed_grads, eager_grads, strict=True):
        torch.testing.assert_close(checkpointed_grad, eager_grad)


def _packed_mask(total_lengths, response_lengths):
    rows = []
    for total, response in zip(total_lengths, response_lengths, strict=True):
        prompt = total - response
        rows.append(F.pad(torch.ones(response), (prompt - 1, 1)))
    return torch.cat(rows).unsqueeze(0)


def test_d2_samples_512_anchors_independently_for_eight_packed_responses():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        sample_packed_response_anchors,
    )

    total_lengths = [530, 540, 550, 560, 570, 580, 590, 600]
    response_lengths = [529, 530, 540, 550, 560, 570, 580, 590]
    loss_mask = _packed_mask(total_lengths, response_lengths)
    torch.manual_seed(20260930)
    sampled = sample_packed_response_anchors(
        loss_mask, total_lengths, response_lengths, 512
    )
    assert sampled.global_positions.shape == (1, 8 * 512)
    assert sampled.keep_mask.sum(dim=1).tolist() == [512] * 8
    for sample_idx, (start, total) in enumerate(
        zip(sampled.sequence_starts, total_lengths, strict=True)
    ):
        row = sampled.global_positions[0, sample_idx * 512 : (sample_idx + 1) * 512]
        assert row.unique().numel() == 512
        assert bool(((row >= start) & (row < start + total - 1)).all())


def test_d2_short_response_uses_all_legal_anchors_without_replacement():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        sample_packed_response_anchors,
    )

    total_lengths = [8] * 8
    response_lengths = [7, 6, 5, 4, 3, 2, 7, 6]
    loss_mask = _packed_mask(total_lengths, response_lengths)
    sampled = sample_packed_response_anchors(
        loss_mask, total_lengths, response_lengths, 512
    )
    expected = [max(length - 1, 0) for length in response_lengths]
    assert sampled.keep_mask.sum(dim=1).tolist() == expected
    for row, keep in zip(sampled.local_positions, sampled.keep_mask, strict=True):
        kept = row[keep]
        assert kept.unique().numel() == kept.numel()


def test_d2_seed_replay_is_exact_and_step_seed_changes_anchor_set():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        sample_packed_response_anchors,
    )

    totals = [530] * 8
    responses = [529] * 8
    mask = _packed_mask(totals, responses)
    torch.manual_seed(17)
    first = sample_packed_response_anchors(mask, totals, responses, 512)
    torch.manual_seed(17)
    replay = sample_packed_response_anchors(mask, totals, responses, 512)
    torch.manual_seed(18)
    changed = sample_packed_response_anchors(mask, totals, responses, 512)
    assert torch.equal(first.global_positions, replay.global_positions)
    assert not torch.equal(first.global_positions, changed.global_positions)


def test_d2_packed_mask_matches_specforge_reference_and_blocks_cross_sample_context():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        create_dflash_sdpa_mask,
    )
    from specforge.algorithms.common.dflash_family_model import (
        create_dflash_sdpa_mask as specforge_mask,
    )

    anchors = torch.tensor([[2, 7]])
    keep = torch.tensor([[True, True]])
    starts = torch.tensor([[0, 5]])
    got = create_dflash_sdpa_mask(
        anchors, keep, sequence_length=10, block_size=4,
        device=torch.device("cpu"), anchor_sequence_starts=starts,
    )
    reference_rows = []
    for local_anchor in [2, 2]:
        reference_rows.append(
            specforge_mask(
                torch.tensor([[local_anchor]]), torch.tensor([[True]]),
                5, 4, torch.device("cpu"),
            )[:, :, :, :5]
        )
    assert torch.equal(got[0, 0, :4, :5], reference_rows[0][0, 0])
    assert torch.equal(got[0, 0, 4:8, 5:10], reference_rows[1][0, 0])
    assert not bool(got[0, 0, 4:8, :5].any())


def test_d2_context_positions_reset_at_all_eight_packed_sequence_boundaries():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        packed_context_position_ids,
    )

    totals = [3, 5, 2, 4, 6, 3, 2, 5]
    got = packed_context_position_ids(totals, sum(totals) + 4, torch.device("cpu"))
    expected = torch.tensor(
        [value for total in totals for value in range(total)] + [0, 0, 0, 0]
    ).unsqueeze(0)
    assert torch.equal(got, expected)


def test_d2_sixteen_token_shift_decay_and_sequence_end_match_reference():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        build_dflash_targets,
    )

    tokens = torch.arange(40).unsqueeze(0)
    mask = torch.ones_like(tokens, dtype=torch.float32)
    anchors = torch.tensor([[20]])
    keep = torch.tensor([[True]])
    sequence_ends = torch.tensor([[25]])
    labels, teacher_indices, weights = build_dflash_targets(
        tokens, mask, anchors, keep, block_size=16, gamma=7.0,
        anchor_sequence_ends=sequence_ends,
    )
    assert labels[0, 0].tolist() == list(range(20, 25)) + [24] * 11
    assert teacher_indices[0, 0].tolist() == list(range(19, 24)) + [23] * 11
    assert weights[0, 0, 0].item() == 0.0
    for offset in range(1, 5):
        assert weights[0, 0, offset].item() == pytest.approx(
            math.exp(-(offset - 1) / 7.0)
        )
    assert not bool(weights[0, 0, 5:].any())


def test_d2_eight_response_anchors_exactly_match_specforge_sampler():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        sample_packed_response_anchors,
    )
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel

    totals = [530, 540, 550, 560, 570, 580, 590, 600]
    responses = [529, 530, 540, 550, 560, 570, 580, 590]
    packed = _packed_mask(totals, responses)
    padded = torch.zeros((8, max(totals)))
    offset = 0
    for row, total in enumerate(totals):
        padded[row, :total] = packed[0, offset : offset + total]
        offset += total

    class Reference:
        num_anchors = 512

    torch.manual_seed(20260930)
    expected_positions, expected_keep = OnlineDFlashModel._sample_anchor_positions(
        Reference(), max(totals), padded, torch.device("cpu"),
        max_valid_anchors=int(
            ((padded[:, :-1] > 0.5) & (padded[:, 1:] > 0.5)).sum(1).max()
        ),
    )
    torch.manual_seed(20260930)
    got = sample_packed_response_anchors(packed, totals, responses, 512)
    assert torch.equal(got.local_positions, expected_positions)
    assert torch.equal(got.keep_mask, expected_keep)


def test_d2_eight_sample_actor_capture_and_teacher_logits_match_replay():
    torch.manual_seed(31)
    model = TinyActor()
    install_dflash_capture(model)
    sequences = [torch.randint(0, 13, (length,)) for length in [5, 6, 7, 8, 9, 10, 11, 12]]
    packed = torch.cat(sequences).unsqueeze(0)
    begin_dflash_capture(model)
    packed_logits = model(packed)
    packed_hidden = consume_dflash_capture(model)

    replay_logits = []
    replay_hidden = [[] for _ in range(5)]
    for sequence in sequences:
        begin_dflash_capture(model)
        replay_logits.append(model(sequence.unsqueeze(0)))
        for layer, value in enumerate(consume_dflash_capture(model)):
            replay_hidden[layer].append(value)
    assert torch.equal(packed_logits, torch.cat(replay_logits, dim=1))
    for packed_layer, replay_layer in zip(packed_hidden, replay_hidden, strict=True):
        assert torch.equal(packed_layer, torch.cat(replay_layer, dim=1))


def test_d2_eight_sample_soft_ce_loss_matches_replay_reference_and_detaches_teacher():
    from slime.backends.megatron_utils.online_dflash_joint.runtime import (
        dflash_soft_ce_terms,
    )

    torch.manual_seed(41)
    draft = torch.randn(8, 3, 16, 13, requires_grad=True)
    teacher = torch.randn(8, 3, 16, 13, requires_grad=True)
    weights = torch.rand(8, 3, 16)
    weights[:, :, 0] = 0
    numerator, denominator = dflash_soft_ce_terms(draft, teacher, weights)
    reference_ce = -(
        teacher.detach().float().softmax(-1) * draft.float().log_softmax(-1)
    ).sum(-1)
    reference = (reference_ce * weights).sum() / weights.sum()
    got = numerator / denominator
    assert got.item() == pytest.approx(reference.item(), abs=1e-7)
    got.backward()
    assert teacher.grad is None
    assert draft.grad is not None and torch.isfinite(draft.grad).all()
