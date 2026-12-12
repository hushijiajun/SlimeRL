import copy
import math

import pytest
import torch
from torch import nn

from slime.backends.megatron_utils.online_dflash_joint import (
    JointLRScheduler,
    attach_dflash_module,
    build_detached_draft_loss,
    build_joint_param_groups,
    classify_trainable_parameters,
    export_dflash_state,
    load_dflash_state,
    optimizer_step_if_finite,
)


class TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(13, 4)
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])
        self.head = nn.Linear(4, 13, bias=False)

    def forward(self, token_ids: torch.Tensor):
        hidden = self.embedding(token_ids)
        captures = []
        for layer in self.layers:
            hidden = torch.tanh(layer(hidden))
            captures.append(hidden)
        return self.head(hidden), captures


class TinyDraft(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(5 * 4 + 4, 4)

    def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor):
        return torch.tanh(self.proj(torch.cat([target_hidden, noise_embedding], dim=-1)))


def make_joint_model(seed: int = 7) -> TinyPolicy:
    torch.manual_seed(seed)
    model = TinyPolicy()
    attach_dflash_module(model, TinyDraft())
    return model


def policy_and_draft_losses(model: TinyPolicy):
    token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    labels = torch.tensor([[2, 3, 4], [5, 6, 7]])
    logits, hidden = model(token_ids)
    policy_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 13), labels.reshape(-1))
    draft_loss = build_detached_draft_loss(
        draft=model.online_dflash,
        hidden_states=hidden,
        token_ids=token_ids,
        labels=labels,
        embedding_weight=model.embedding.weight,
        lm_head_weight=model.head.weight,
    )
    return policy_loss, draft_loss


def grad_snapshot(model: nn.Module):
    return {
        name: None if param.grad is None else param.grad.detach().clone()
        for name, param in model.named_parameters()
    }


def test_registered_module_and_disjoint_parameter_partition():
    model = make_joint_model()
    assert "online_dflash.proj.weight" in dict(model.named_parameters())
    partition = classify_trainable_parameters(model)
    assert partition.policy_ids
    assert partition.draft_ids
    assert partition.policy_ids.isdisjoint(partition.draft_ids)
    assert partition.policy_ids | partition.draft_ids == {
        id(param) for param in model.parameters() if param.requires_grad
    }


def test_draft_only_backward_is_detached_from_every_policy_signal():
    model = make_joint_model()
    _, draft_loss = policy_and_draft_losses(model)
    draft_loss.backward()
    grads = grad_snapshot(model)
    assert all(
        grad is None or torch.count_nonzero(grad) == 0
        for name, grad in grads.items()
        if not name.startswith("online_dflash.")
    )
    assert any(
        grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
        for name, grad in grads.items()
        if name.startswith("online_dflash.")
    )


def test_policy_only_backward_does_not_touch_draft():
    model = make_joint_model()
    policy_loss, _ = policy_and_draft_losses(model)
    policy_loss.backward()
    assert all(param.grad is None for param in model.online_dflash.parameters())


def test_joint_policy_gradient_matches_policy_only_baseline():
    baseline = make_joint_model()
    joint = copy.deepcopy(baseline)
    policy_loss, _ = policy_and_draft_losses(baseline)
    policy_loss.backward()
    joint_policy_loss, joint_draft_loss = policy_and_draft_losses(joint)
    (joint_policy_loss + 0.1 * joint_draft_loss).backward()
    for (name_a, param_a), (name_b, param_b) in zip(
        baseline.named_parameters(), joint.named_parameters(), strict=True
    ):
        assert name_a == name_b
        if name_a.startswith("online_dflash."):
            continue
        torch.testing.assert_close(param_a.grad, param_b.grad, rtol=0, atol=0)


def test_no_detach_negative_control_leaks_policy_gradient():
    model = make_joint_model()
    token_ids = torch.tensor([[1, 2, 3]])
    labels = torch.tensor([[2, 3, 4]])
    _, hidden = model(token_ids)
    target_hidden = torch.cat(hidden, dim=-1)
    noise = torch.nn.functional.embedding(token_ids, model.embedding.weight)
    draft_hidden = model.online_dflash(target_hidden, noise)
    logits = torch.nn.functional.linear(draft_hidden, model.head.weight)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 13), labels.reshape(-1))
    loss.backward()
    assert model.embedding.weight.grad is not None
    assert model.head.weight.grad is not None
    assert all(layer.weight.grad is not None for layer in model.layers)


def test_one_optimizer_has_logical_policy_and_dflash_groups():
    model = make_joint_model()
    groups = build_joint_param_groups(
        model,
        policy_lr={"init": 0.0, "max": 1e-3, "min": 1e-4},
        draft_lr={"init": 0.0, "max": 1.5e-2, "min": 1.5e-3},
    )
    optimizer = torch.optim.AdamW(groups)
    assert {group["joint_role"] for group in optimizer.param_groups} == {"policy", "dflash"}
    ids = [{id(param) for param in group["params"]} for group in optimizer.param_groups]
    assert ids[0].isdisjoint(ids[1])


def test_shared_scheduler_shape_overflow_and_resume_parity():
    uninterrupted_model = make_joint_model()
    resumed_model = copy.deepcopy(uninterrupted_model)
    lr_kwargs = {
        "policy_lr": {"init": 0.0, "max": 1e-3, "min": 1e-4},
        "draft_lr": {"init": 0.0, "max": 1.5e-2, "min": 1.5e-3},
    }
    optimizer_a = torch.optim.AdamW(build_joint_param_groups(uninterrupted_model, **lr_kwargs))
    scheduler_a = JointLRScheduler(optimizer_a, warmup_steps=2, total_steps=8, decay_style="cosine")
    trace_a = []
    for step in range(8):
        success = optimizer_step_if_finite(optimizer_a, scheduler_a, found_inf=(step == 3))
        trace_a.append((success, scheduler_a.step_id, tuple(group["lr"] for group in optimizer_a.param_groups)))

    optimizer_b = torch.optim.AdamW(build_joint_param_groups(resumed_model, **lr_kwargs))
    scheduler_b = JointLRScheduler(optimizer_b, warmup_steps=2, total_steps=8, decay_style="cosine")
    trace_b = []
    for step in range(4):
        success = optimizer_step_if_finite(optimizer_b, scheduler_b, found_inf=(step == 3))
        trace_b.append((success, scheduler_b.step_id, tuple(group["lr"] for group in optimizer_b.param_groups)))
    checkpoint = {"optimizer": optimizer_b.state_dict(), "scheduler": scheduler_b.state_dict()}
    optimizer_c = torch.optim.AdamW(build_joint_param_groups(resumed_model, **lr_kwargs))
    scheduler_c = JointLRScheduler(optimizer_c, warmup_steps=2, total_steps=8, decay_style="cosine")
    optimizer_c.load_state_dict(checkpoint["optimizer"])
    scheduler_c.load_state_dict(checkpoint["scheduler"])
    for _ in range(4, 8):
        success = optimizer_step_if_finite(optimizer_c, scheduler_c, found_inf=False)
        trace_b.append((success, scheduler_c.step_id, tuple(group["lr"] for group in optimizer_c.param_groups)))
    assert trace_b == trace_a

    for _, step_id, lrs in trace_a:
        policy_lr, draft_lr = lrs
        if step_id <= 2:
            expected_shape = step_id / 2
            assert policy_lr == pytest.approx(1e-3 * expected_shape)
            assert draft_lr == pytest.approx(1.5e-2 * expected_shape)
        else:
            progress = (step_id - 2) / (8 - 2)
            coeff = 0.5 * (1 + math.cos(math.pi * progress))
            assert policy_lr == pytest.approx(1e-4 + coeff * (1e-3 - 1e-4))
            assert draft_lr == pytest.approx(1.5e-3 + coeff * (1.5e-2 - 1.5e-3))


def test_checkpoint_and_dflash_export_round_trip(tmp_path):
    model = make_joint_model()
    expected = {key: value.detach().clone() for key, value in model.online_dflash.state_dict().items()}
    manifest = export_dflash_state(model, tmp_path)
    assert manifest["parameter_count"] == sum(tensor.numel() for tensor in expected.values())
    for param in model.online_dflash.parameters():
        param.data.zero_()
    load_dflash_state(model, tmp_path)
    for key, value in model.online_dflash.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_attachment_rejects_a_second_dflash_module():
    model = make_joint_model()
    with pytest.raises(RuntimeError, match="already attached"):
        attach_dflash_module(model, TinyDraft())


def test_single_rank_ddp_joint_checkpoint_restores_both_sides_and_one_clock(tmp_path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    rendezvous = tmp_path / "gloo_init"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=0,
        world_size=1,
    )
    try:
        model = make_joint_model()
        ddp = DistributedDataParallel(model)
        groups = build_joint_param_groups(
            ddp.module,
            policy_lr={"init": 0.0, "max": 1e-3, "min": 1e-4},
            draft_lr={"init": 0.0, "max": 1.5e-2, "min": 1.5e-3},
        )
        optimizer = torch.optim.AdamW(groups)
        scheduler = JointLRScheduler(
            optimizer,
            warmup_steps=1,
            total_steps=4,
            decay_style="cosine",
        )
        policy_loss, draft_loss = policy_and_draft_losses(ddp.module)
        (policy_loss + 0.1 * draft_loss).backward()
        assert optimizer_step_if_finite(optimizer, scheduler, found_inf=False)
        state = {
            "model": ddp.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": torch.get_rng_state(),
        }
        assert any(key.startswith("module.online_dflash.") for key in state["model"])

        restored = DistributedDataParallel(make_joint_model(seed=99))
        restored_optimizer = torch.optim.AdamW(
            build_joint_param_groups(
                restored.module,
                policy_lr={"init": 0.0, "max": 1e-3, "min": 1e-4},
                draft_lr={"init": 0.0, "max": 1.5e-2, "min": 1.5e-3},
            )
        )
        restored_scheduler = JointLRScheduler(
            restored_optimizer,
            warmup_steps=1,
            total_steps=4,
            decay_style="cosine",
        )
        restored.load_state_dict(state["model"])
        restored_optimizer.load_state_dict(state["optimizer"])
        restored_scheduler.load_state_dict(state["scheduler"])
        assert restored_scheduler.step_id == scheduler.step_id
        assert tuple(g["lr"] for g in restored_optimizer.param_groups) == tuple(
            g["lr"] for g in optimizer.param_groups
        )
        for key, value in ddp.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()
