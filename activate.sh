#!/usr/bin/env bash
export SLIMERL_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export VIRTUAL_ENV="$SLIMERL_ROOT/.venv-rl-sglang0518-cu130"
export CUDA_HOME="$SLIMERL_ROOT/.runtime/cuda-13.0"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
_slimerl_site="$VIRTUAL_ENV/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$_slimerl_site/torch/lib:$CUDA_HOME/lib64:$_slimerl_site/nvidia/cudnn/lib:$_slimerl_site/nvidia/nccl/lib:$_slimerl_site/nvidia/cu13/lib:$_slimerl_site/nvidia/cusparselt/lib:$_slimerl_site/nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
_slimerl_wt="$SLIMERL_ROOT/worktrees/slime-lw10"
export PYTHONPATH="$_slimerl_wt:$_slimerl_wt/tools:$SLIMERL_ROOT/worktrees/Megatron-LM-slime:$SLIMERL_ROOT/upstream/SpecForge:$_slimerl_wt/async_s1/baseline/project_tools:$SLIMERL_ROOT/scripts:$SLIMERL_ROOT/upstream/verl-dapo-reproduction"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$SLIMERL_ROOT/cache/xdg" HF_HOME="$SLIMERL_ROOT/cache/huggingface" TORCH_HOME="$SLIMERL_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$SLIMERL_ROOT/cache/torch_extensions" CUDA_CACHE_PATH="$SLIMERL_ROOT/cache/nvidia"
export FLASHINFER_WORKSPACE_BASE="$SLIMERL_ROOT/cache/flashinfer"
# Ray Unix sockets and Triton caches must be on a local filesystem, not CPFS/NFS.
_slimerl_id=$(printf '%s' "$SLIMERL_ROOT" | sha256sum | cut -c1-10)
export SLIMERL_IPC=${SLIMERL_IPC:-/tmp/slimerl-${UID}-${_slimerl_id}}
export TRITON_CACHE_DIR="$SLIMERL_IPC/triton" TMPDIR="$SLIMERL_IPC/tmp" RAY_TMPDIR="$SLIMERL_IPC/r"
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_NVLS_ENABLE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NVTE_FRAMEWORK=pytorch
export SLIMERL_OBJECTIVE_CHUNK_BLOCKS=${SLIMERL_OBJECTIVE_CHUNK_BLOCKS:-32}
unset _slimerl_site _slimerl_wt _slimerl_id
