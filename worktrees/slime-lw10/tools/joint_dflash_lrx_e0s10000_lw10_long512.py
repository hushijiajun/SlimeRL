#!/usr/bin/env python3
from pathlib import Path

import joint_dflash_lrx_e0s10000_long512 as impl
from slime.utils.arguments import parse_args


ROOT = __import__("slimerl_paths").root_path('')
CASE = "qwen3_8b_dapo_joint_dflash_lrx_e0s10000_a64_lw10_long512_ps3407_gs271828_fresh_20261031"
OUT = ROOT / "outputs/experiments" / CASE
REPORT = ROOT / "reports/joint_loss_function" / CASE
STATE = REPORT / "joint_state"
D0 = ROOT / "checkpoints/draft/Qwen3-8B-DFlash-lrx-e0s10000"

impl.CASE = CASE
impl.OUT = OUT
impl.REP = REPORT
impl.STATE = STATE
impl.D0 = D0
impl.STOP = ROOT / "run" / CASE / "STOP_REQUESTED"
impl.b.OUTPUT_ROOT = OUT
impl.b.REPORT_ROOT = REPORT
impl.b.STATE_ROOT = STATE
impl.b.D5_D1 = D0

_base_contract = impl.contract


def contract():
    value = _base_contract()
    value["objective"]["lambda"] = 10.0
    value["random_seeds"] = {
        "training": 42,
        "legacy_rollout_fallback": 42,
        "prompt_shuffle": 3407,
        "generation_sampling": 271828,
    }
    return value


impl.contract = contract
impl.b.frozen_contract = contract

if __name__ == "__main__":
    impl.run(parse_args())
