#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


ROOT = __import__("slimerl_paths").root_path('')
BASE_CONFIG = ROOT / "configs/experiments/qwen3_8b_dapo_frozen_official_dflash_kl0_l8k_lp_p72_g16_fresh512.json"
OUTPUT = ROOT / "outputs/experiments/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
REPORT = ROOT / "reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5"
D0 = ROOT / "checkpoints/draft/Qwen3-8B-DFlash-lrx"
D1 = OUTPUT / "pairs/D1"


def load_base_module():
    path = ROOT / "scripts/frozen_dflash_formal.py"
    spec = importlib.util.spec_from_file_location("d5_frozen_base", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace(args: list[str], option: str, value) -> None:
    if option in args:
        args[args.index(option) + 1] = str(value)
    else:
        args.extend([option, str(value)])


def build_args(mode: str) -> list[str]:
    module = load_base_module()
    config = module.load_config(BASE_CONFIG)
    args = module.build_full_train_args(config, 1, False)
    replacements = {
        "--load": OUTPUT if mode in ("recovery", "resume_publish") else OUTPUT / "fresh_finetune_sentinel",
        "--save": OUTPUT,
        "--save-interval": 1,
        "--num-rollout": 1,
        "--rollout-batch-size": 256,
        "--n-samples-per-prompt": 8,
        "--global-batch-size": 2048,
        "--rollout-num-gpus": 4,
        "--sglang-server-concurrency": 64,
        "--sglang-cuda-graph-max-bs": 64,
        "--sglang-speculative-draft-model-path": D1 if mode == "recovery" else D0,
        "--dump-details": REPORT / "dumps" / mode,
        "--lr": 1e-6,
        "--min-lr": 1e-6,
        "--lr-warmup-init": 1e-6,
        "--lr-warmup-iters": 0,
        "--lr-decay-iters": 1048576,
        "--lr-decay-style": "constant",
        "--online-dflash-model-path": D1 if mode == "recovery" else D0,
        "--online-dflash-objective": "soft",
        "--online-dflash-loss-weight": 0.1,
        "--online-dflash-num-anchors": 64,
        "--online-dflash-loss-decay-gamma": 7,
        "--online-dflash-objective-chunk-blocks": 4,
        "--online-dflash-forward-chunk-blocks": 16,
        "--online-dflash-warmup-init": 1.5e-4,
        "--online-dflash-max-lr": 1.5e-4,
        "--online-dflash-min-lr": 1.5e-4,
    }
    for option, value in replacements.items():
        replace(args, option, value)
    if "--online-dflash-joint" not in args:
        args.append("--online-dflash-joint")
    if "--online-dflash-forward-checkpoint" not in args:
        args.append("--online-dflash-forward-checkpoint")
    if "--rollout-global-dataset" not in args:
        args.append("--rollout-global-dataset")
    if mode in ("recovery", "resume_publish"):
        replace(args, "--start-rollout-id", 1)
    return args


def validate(args: list[str], mode: str) -> None:
    def value(option):
        return args[args.index(option) + 1]

    assert value("--rollout-batch-size") == "256"
    assert value("--n-samples-per-prompt") == "8"
    assert value("--global-batch-size") == "2048"
    assert value("--rollout-num-gpus") == "4"
    assert value("--online-dflash-num-anchors") == "64"
    assert value("--online-dflash-forward-chunk-blocks") == "16"
    assert value("--online-dflash-objective-chunk-blocks") == "4"
    assert "--online-dflash-forward-checkpoint" in args
    assert value("--lr") == value("--min-lr") == value("--lr-warmup-init") == "1e-06"
    assert value("--online-dflash-warmup-init") == value("--online-dflash-max-lr")
    assert value("--online-dflash-max-lr") == value("--online-dflash-min-lr") == "0.00015"
    assert value("--lr-warmup-iters") == "0" and value("--lr-decay-style") == "constant"
    assert "--online-dflash-step-telemetry" not in args
    assert value("--sglang-speculative-draft-model-path") == str(D1 if mode == "recovery" else D0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "resume_publish", "recovery"), default="run")
    parsed = parser.parse_args()
    args = build_args(parsed.mode)
    validate(args, parsed.mode)
    for item in args:
        sys.stdout.buffer.write(str(item).encode() + b"\0")


if __name__ == "__main__":
    main()
