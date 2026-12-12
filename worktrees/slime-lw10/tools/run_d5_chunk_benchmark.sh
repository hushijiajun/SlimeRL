#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 {f16_o4|f32_o4|f16_o8|f32_o8}" >&2
  exit 2
fi

CONFIG=$1
case "$CONFIG" in
  f16_o4) FORWARD=16; OBJECTIVE=4 ;;
  f32_o4) FORWARD=32; OBJECTIVE=4 ;;
  f16_o8) FORWARD=16; OBJECTIVE=8 ;;
  f32_o8) FORWARD=32; OBJECTIVE=8 ;;
  *) echo "unknown config: $CONFIG" >&2; exit 2 ;;
esac

ROOT=/root/hujiajun/SlimeRL
WORKTREE=$ROOT/worktrees/slime-joint-dflash-lrx-a512
PY=$ROOT/.venv-rl-sglang0518-cu130/bin/python
TORCHRUN=$ROOT/.venv-rl-sglang0518-cu130/bin/torchrun
BUILDER=$ROOT/scripts/d5_build_args.py
INPUT=$ROOT/reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5/dumps/run/train_data/0.pt
REPORT=$ROOT/reports/joint_loss_function/qwen3_8b_dapo_joint_dflash_lrx_a512_20260930/d5/chunk_benchmark_20261001
OUTPUT=$REPORT/$CONFIG/result.json

replace_arg() {
  local option=$1 value=$2 i
  for ((i=0; i<${#ARGS[@]}; i++)); do
    if [[ ${ARGS[$i]} == "$option" ]]; then
      ARGS[$((i+1))]=$value
      return
    fi
  done
  ARGS+=("$option" "$value")
}

mapfile -d '' ARGS < <("$PY" "$BUILDER" --mode recovery)
replace_arg --online-dflash-forward-chunk-blocks "$FORWARD"
replace_arg --online-dflash-objective-chunk-blocks "$OBJECTIVE"
if [[ ! " ${ARGS[*]} " =~ " --online-dflash-step-telemetry " ]]; then
  ARGS+=(--online-dflash-step-telemetry)
fi

mkdir -p "$REPORT/$CONFIG"
cd "$WORKTREE"
source scripts/models/qwen3-8B.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$ROOT/upstream/SpecForge:$ROOT/worktrees/Megatron-LM-slime:.

exec "$TORCHRUN" --standalone --nproc-per-node=4 \
  tools/d5_chunk_benchmark.py \
  "${MODEL_ARGS[@]}" \
  "${ARGS[@]}" \
  --d5-benchmark-input "$INPUT" \
  --d5-benchmark-output "$OUTPUT" \
  --d5-benchmark-config "$CONFIG" \
  --d5-benchmark-microbatches 20
