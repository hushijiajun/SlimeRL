from megatron.core.optimizer.optimizer import MegatronOptimizer


def test_filter_and_reorder_param_groups_distinguishes_joint_role():
    """Policy and DFlash groups with identical generic metadata must not collide."""
    common = {
        'wd_mult': 1.0,
        'lr_mult': 1.0,
        'is_expert_parallel': False,
        'is_decoupled_lr': False,
    }
    current_groups = [
        {**common, 'joint_role': 'policy', 'params': ['runtime-policy']},
        {**common, 'joint_role': 'dflash', 'params': ['runtime-dflash']},
    ]
    state_dict_groups = [
        {**common, 'joint_role': 'policy', 'max_lr': 1e-6, 'params': ['saved-policy']},
        {**common, 'joint_role': 'dflash', 'max_lr': 1.5e-4, 'params': ['saved-dflash']},
    ]

    restored = MegatronOptimizer._filter_and_reorder_param_groups(
        current_groups, state_dict_groups
    )

    assert [(group['joint_role'], group['max_lr']) for group in restored] == [
        ('policy', 1e-6),
        ('dflash', 1.5e-4),
    ]


def test_filter_and_reorder_param_groups_keeps_legacy_checkpoint_compatible():
    """Groups without joint_role retain the historical matching behavior."""
    current_groups = [
        {
            'wd_mult': 1.0,
            'lr_mult': 1.0,
            'is_expert_parallel': False,
            'is_decoupled_lr': False,
            'params': ['runtime'],
        }
    ]
    state_dict_groups = [{**current_groups[0], 'max_lr': 2e-5, 'params': ['saved']}]

    restored = MegatronOptimizer._filter_and_reorder_param_groups(
        current_groups, state_dict_groups
    )

    assert restored[0]['max_lr'] == 2e-5
