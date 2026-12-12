from argparse import Namespace

import pytest
import torch
from torch import nn

from megatron.core.optimizer.optimizer_config import OptimizerConfig

from slime.backends.megatron_utils.online_dflash_joint import attach_dflash_module
from slime.backends.megatron_utils.update_weight.update_weight_from_distributed import (
    should_skip_target_publish_weight,
)
from slime.backends.megatron_utils.hf_to_megatron.common import should_skip_hf_weight
from slime.backends.megatron_utils.online_dflash_joint.integration import (
    JointMegatronParamScheduler,
    attach_pretrained_dflash,
    build_megatron_joint_overrides,
    tag_policy_groups,
    validate_joint_optimizer_coverage,
)


class Wrapper:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    @property
    def param_groups(self):
        return self.optimizer.param_groups


def test_pretrained_loader_is_attached_as_registered_child():
    policy = nn.Module()
    policy.decoder = nn.Module()
    policy.decoder.layers = nn.ModuleList([nn.Linear(3, 3) for _ in range(5)])
    draft_fixture = nn.Linear(3, 3)
    draft_fixture.target_layer_ids = [0, 1, 2, 3, 4]
    args = Namespace(online_dflash_model_path="/checkpoint")
    draft = attach_pretrained_dflash(policy, args, loader=lambda path: draft_fixture)
    assert draft is policy.online_dflash
    assert policy._slime_online_dflash_source == "/checkpoint"
    assert len(policy._slime_dflash_capture.hook_handles) == 5


def test_megatron_overrides_match_only_dflash_names():
    config = OptimizerConfig(lr=1e-6, min_lr=1e-7)
    args = Namespace(
        online_dflash_warmup_init=0.0,
        online_dflash_max_lr=1.5e-4,
        online_dflash_min_lr=1.5e-5,
    )
    overrides = build_megatron_joint_overrides(config, args)
    draft_matches = [
        override
        for key, override in overrides.items()
        if key.matches(nn.Parameter(torch.ones(1)), "module.online_dflash.fc.weight")
        and "joint_role" in override
    ]
    policy_matches = [
        override
        for key, override in overrides.items()
        if key.matches(nn.Parameter(torch.ones(1)), "module.decoder.layers.0.weight")
        and "joint_role" in override
    ]
    assert draft_matches == [{
        "joint_role": "dflash",
        "init_lr": 0.0,
        "max_lr": 1.5e-4,
        "min_lr": 1.5e-5,
    }]
    assert policy_matches == []


def test_megatron_scheduler_uses_one_clock_and_per_group_amplitudes():
    p1, p2 = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    base = torch.optim.AdamW([
        {
            "params": [p1],
            "joint_role": "policy",
            "init_lr": 0.0,
            "max_lr": 1e-6,
            "min_lr": 1e-7,
        },
        {
            "params": [p2],
            "joint_role": "dflash",
            "init_lr": 0.0,
            "max_lr": 1.5e-4,
            "min_lr": 1.5e-5,
        },
    ])
    scheduler = JointMegatronParamScheduler(
        Wrapper(base),
        init_lr=0.0,
        max_lr=1e-6,
        min_lr=1e-7,
        lr_warmup_steps=2,
        lr_decay_steps=8,
        lr_decay_style="cosine",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=8,
        wd_incr_style="constant",
    )
    scheduler.step(2)
    assert base.param_groups[0]["lr"] == pytest.approx(1e-6)
    assert base.param_groups[1]["lr"] == pytest.approx(1.5e-4)
    scheduler.step(3)
    policy_lr, draft_lr = (group["lr"] for group in base.param_groups)
    assert draft_lr / policy_lr == pytest.approx(150.0)


def test_optimizer_coverage_requires_exact_logical_partition():
    model = nn.Sequential(nn.Linear(3, 3))
    attach_dflash_module(model, nn.Linear(3, 3))
    policy = [
        param
        for name, param in model.named_parameters()
        if not name.startswith("online_dflash.")
    ]
    draft = list(model.online_dflash.parameters())
    optimizer = torch.optim.AdamW([
        {"params": policy, "joint_role": "policy"},
        {"params": draft, "joint_role": "dflash"},
    ])
    tag_policy_groups(optimizer)
    assert all(
        "init_lr" not in group
        for group in optimizer.param_groups
        if group["joint_role"] == "policy"
    )
    result = validate_joint_optimizer_coverage([model], optimizer)
    assert result["optimizer_parameter_tensors"] == len(policy) + len(draft)


def test_distributed_optimizer_coverage_uses_model_to_main_shard_mapping():
    model = nn.Sequential(nn.Linear(3, 3))
    attach_dflash_module(model, nn.Linear(3, 3))
    named = dict(model.named_parameters())
    policy_param = named["0.weight"]
    draft_param = named["online_dflash.weight"]
    main_policy = nn.Parameter(policy_param.detach().float().reshape(-1)[:3].clone())
    main_draft = nn.Parameter(draft_param.detach().float().reshape(-1)[:3].clone())
    base = torch.optim.AdamW([
        {"params": [main_policy], "joint_role": "policy"},
        {"params": [main_draft], "joint_role": "dflash"},
    ])
    wrapper = Wrapper(base)
    wrapper.opt_group_ranges = [
        {"params": [policy_param], "orig_group": base.param_groups[0]},
        {"params": [draft_param], "orig_group": base.param_groups[1]},
    ]
    result = validate_joint_optimizer_coverage([model], wrapper)
    assert result["distributed_optimizer"] is True
    assert result["optimizer_local_model_parameter_tensors"] == 2


def test_actor_hf_loader_skips_preloaded_nested_dflash_only_when_enabled():
    args = Namespace(online_dflash_joint=True)
    assert should_skip_hf_weight(args, "module.online_dflash.fc.weight")
    assert not should_skip_hf_weight(args, "module.decoder.layers.0.weight")
    assert not should_skip_hf_weight(
        Namespace(online_dflash_joint=False),
        "module.online_dflash.fc.weight",
    )


def test_target_publish_skips_nested_dflash_only_for_joint_mode():
    args = Namespace(online_dflash_joint=True)
    assert should_skip_target_publish_weight(args, "module.module.online_dflash.layers.0.self_attn.q_proj.weight")
    assert not should_skip_target_publish_weight(args, "module.module.decoder.layers.0.self_attn.q_proj.weight")
    assert not should_skip_target_publish_weight(
        Namespace(online_dflash_joint=False),
        "module.module.online_dflash.layers.0.self_attn.q_proj.weight",
    )
