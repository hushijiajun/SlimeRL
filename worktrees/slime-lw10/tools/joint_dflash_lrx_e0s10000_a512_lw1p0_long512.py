#!/usr/bin/env python3
from pathlib import Path

import joint_dflash_lrx_e0s10000_lw1p0_long512 as parent
from slime.utils.arguments import parse_args


ROOT = __import__("slimerl_paths").root_path('')
CASE = "qwen3_8b_dapo_joint_dflash_lrx_e0s10000_a512_lw1p0_long512_ps3407_gs271828_fresh_20261014"
OUT = ROOT / "outputs/experiments" / CASE
REPORT = ROOT / "reports/joint_loss_function" / CASE
STATE = REPORT / "joint_state"
D0 = ROOT / "checkpoints/draft/Qwen3-8B-DFlash-lrx-e0s10000"

impl = parent.impl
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


def contract():
    value = parent.contract()
    value["objective"]["num_anchors"] = 512
    return value


impl.contract = contract
impl.b.frozen_contract = contract

if __name__ == "__main__":
    impl.run(parse_args())
