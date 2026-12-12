from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path("/root/hujiajun/SlimeRL")
BUILDER = ROOT / "scripts/d5_build_args.py"
DRIVER = ROOT / "worktrees/slime-joint-dflash-lrx-a512/tools/d5_joint_update.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("d5_build_args", BUILDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def value(args, option):
    return args[args.index(option) + 1]


def test_real_d5_freezes_four_rollout_gpus_and_constant_joint_lrs():
    module = load_builder()
    args = module.build_args("run")
    module.validate(args, "run")
    assert value(args, "--rollout-batch-size") == "256"
    assert value(args, "--global-batch-size") == "2048"
    assert value(args, "--rollout-num-gpus") == "4"
    assert value(args, "--online-dflash-num-anchors") == "64"
    assert value(args, "--online-dflash-forward-chunk-blocks") == "16"
    assert value(args, "--online-dflash-objective-chunk-blocks") == "4"
    assert "--online-dflash-forward-checkpoint" in args
    assert value(args, "--online-dflash-loss-weight") == "0.1"
    assert value(args, "--save-interval") == "1"


def test_recovery_loads_committed_actor_and_draft_pair():
    module = load_builder()
    args = module.build_args("recovery")
    module.validate(args, "recovery")
    assert value(args, "--load").endswith("/d5")
    assert value(args, "--start-rollout-id") == "1"
    assert value(args, "--sglang-speculative-draft-model-path").endswith("/pairs/D1")
    assert value(args, "--online-dflash-model-path").endswith("/pairs/D1")


def test_real_driver_uses_atomic_pair_transaction_and_symmetric_rollback():
    source = DRIVER.read_text(encoding="utf-8")
    assert "PairTransaction(" in source
    assert "update_draft_weights_from_disk" in source
    assert "update_weights_from_disk" in source
    assert "rollback_pair" in source
    assert "D5_RECOVERY_GATE.json" in source
