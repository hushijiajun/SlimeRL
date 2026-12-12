#!/usr/bin/env python3
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = __import__("slimerl_paths").root_path('')
CASE = "qwen3_8b_dapo_joint_dflash_lrx_e0s10000_a64_lw10_long512_ps3407_gs271828_fresh_20261031"
OUTPUT = ROOT / "outputs/experiments" / CASE
REPORT = ROOT / "reports/joint_loss_function" / CASE
D0 = ROOT / "checkpoints/draft/Qwen3-8B-DFlash-lrx-e0s10000"


def builder():
    path = ROOT / "scripts/d5_build_args.py"
    spec = importlib.util.spec_from_file_location("joint_d5_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace(args, option, value):
    if option in args:
        args[args.index(option) + 1] = str(value)
    else:
        args.extend([option, str(value)])


def build(start):
    args = builder().build_args("run" if start == 0 else "recovery")
    draft = D0 if start == 0 else OUTPUT / f"pairs/D{start}"
    replacements = {
        "--load": OUTPUT / "fresh_finetune_sentinel" if start == 0 else OUTPUT,
        "--save": OUTPUT,
        "--save-hf": OUTPUT / "pairs/actor_iter_{rollout_id}",
        "--save-interval": 1,
        "--num-rollout": 512,
        "--start-rollout-id": start,
        "--dump-details": REPORT / "dumps",
        "--online-dflash-model-path": draft,
        "--sglang-speculative-draft-model-path": draft,
        "--online-dflash-loss-weight": 10.0,
        "--online-dflash-forward-chunk-blocks": 32,
        "--online-dflash-objective-chunk-blocks": 4,
        "--rollout-shuffle-seed": 3407,
        "--rollout-sampling-seed": 271828,
    }
    for option, value in replacements.items():
        replace(args, option, value)
    for flag in ("--online-dflash-step-telemetry", "--override-opt-param-scheduler"):
        if flag not in args:
            args.append(flag)
    return args


def validate(args, start):
    value = lambda option: args[args.index(option) + 1]
    assert value("--start-rollout-id") == str(start)
    assert value("--num-rollout") == "512" and value("--save-interval") == "1"
    assert value("--rollout-num-gpus") == "4" and value("--rollout-batch-size") == "256"
    assert value("--n-samples-per-prompt") == "8" and value("--global-batch-size") == "2048"
    assert value("--seed") == value("--rollout-seed") == "42"
    assert value("--rollout-shuffle-seed") == "3407"
    assert value("--rollout-sampling-seed") == "271828"
    assert value("--online-dflash-objective") == "soft"
    assert value("--online-dflash-loss-weight") == "10.0"
    assert value("--online-dflash-num-anchors") == "64"
    assert value("--online-dflash-loss-decay-gamma") == "7"
    assert value("--online-dflash-forward-chunk-blocks") == "32"
    assert value("--online-dflash-objective-chunk-blocks") == "4"
    assert value("--lr") == value("--min-lr") == value("--lr-warmup-init") == "1e-06"
    assert value("--online-dflash-max-lr") == value("--online-dflash-min-lr") == "0.00015"
    assert all(
        flag in args
        for flag in (
            "--online-dflash-forward-checkpoint",
            "--online-dflash-step-telemetry",
            "--override-opt-param-scheduler",
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parsed = parser.parse_args()
    assert 0 <= parsed.start < 512
    argv = build(parsed.start)
    validate(argv, parsed.start)
    for item in argv:
        sys.stdout.buffer.write(str(item).encode() + b"\0")
