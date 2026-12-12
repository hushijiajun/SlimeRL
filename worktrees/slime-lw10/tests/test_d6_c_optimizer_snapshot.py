from types import SimpleNamespace


def test_optimizer_runtime_telemetry_returns_step_snapshots():
    from slime.backends.megatron_utils.online_dflash_joint.telemetry import optimizer_runtime_telemetry

    telemetry = {"update_successful": True, "amp_overflow": False}
    metrics = {"losses": {"joint_loss": 0.5}, "grad_norm": 0.4}
    optimizer = SimpleNamespace(
        _slime_last_joint_step_telemetry=telemetry,
        _slime_last_train_step_metrics=metrics,
    )

    assert optimizer_runtime_telemetry(optimizer) == {
        "last_joint_step_telemetry": telemetry,
        "last_train_step_metrics": metrics,
    }


def test_optimizer_runtime_telemetry_handles_pretraining_state():
    from slime.backends.megatron_utils.online_dflash_joint.telemetry import optimizer_runtime_telemetry

    assert optimizer_runtime_telemetry(SimpleNamespace()) == {
        "last_joint_step_telemetry": None,
        "last_train_step_metrics": None,
    }
