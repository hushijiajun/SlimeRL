#!/bin/bash
set -euo pipefail
objective=$1
budget=$2
steps=$3
draft_max_lr=$4
output_json=$5
anchors=$6
max_response_tokens=$7
loss_weight=$8
log_file="$output_json.log"
cd /root/hujiajun/SlimeRL/worktrees/slime-joint-dflash-lrx-a512
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=/root/hujiajun/SlimeRL/upstream/SpecForge:/root/hujiajun/SlimeRL/worktrees/Megatron-LM-slime:.
export CUDA_DEVICE_MAX_CONNECTIONS=1
/root/hujiajun/SlimeRL/.venv-rl-sglang0518-cu130/bin/torchrun --standalone --nproc-per-node=4 \
  tools/d4_joint_step_gate.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 \
  --swiglu --num-layers 36 --hidden-size 4096 --ffn-hidden-size 12288 \
  --num-attention-heads 32 --group-query-attention --num-query-groups 8 \
  --use-rotary-position-embeddings --disable-bias-linear --normalization RMSNorm \
  --norm-epsilon 1e-6 --rotary-base 1000000 --vocab-size 151936 --kv-channels 128 \
  --qk-layernorm --untie-embeddings-and-output-weights \
  --hf-checkpoint /root/hujiajun/SlimeRL/checkpoints/hf/Qwen3-8B \
  --load /root/hujiajun/SlimeRL/checkpoints/megatron/Qwen3-8B-torch-dist-r7 \
  --num-rollout 4 --rollout-batch-size 1 --n-samples-per-prompt 1 \
  --global-batch-size "$budget" --micro-batch-size 1 \
  --loss-type policy_loss --advantage-estimator grpo \
  --tensor-model-parallel-size 2 --sequence-parallel \
  --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --use-distributed-optimizer --bf16 --attention-dropout 0 --hidden-dropout 0 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash \
  --optimizer adam --lr 1e-6 --min-lr 1e-7 --lr-warmup-init 1e-7 \
  --lr-warmup-iters 16 --lr-decay-iters 512 --lr-decay-style cosine \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --online-dflash-joint \
  --online-dflash-model-path /root/hujiajun/SlimeRL/checkpoints/draft/Qwen3-8B-DFlash-lrx \
  --online-dflash-objective "$objective" --online-dflash-loss-weight "$loss_weight" \
  --online-dflash-num-anchors "$anchors" --online-dflash-loss-decay-gamma 7 \
  --online-dflash-objective-chunk-blocks 4 --online-dflash-forward-chunk-blocks 64 \
  --online-dflash-warmup-init 1.5e-5 --online-dflash-max-lr "$draft_max_lr" \
  --online-dflash-min-lr 1.5e-5 --online-dflash-step-telemetry \
  --seed 42 --seq-length 4096 --max-position-embeddings 4096 \
  --d4-raw-response-dir /root/hujiajun/SlimeRL/outputs/experiments/qwen3_8b_base_vs_iter177_dflash_lrx_t1_20260929/cells/base_trainA/raw_requests \
  --d4-budget "$budget" --d4-steps "$steps" --d4-max-response-tokens "$max_response_tokens" \
  --d4-output-json "$output_json" > "$log_file" 2>&1
