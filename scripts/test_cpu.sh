#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
source activate.sh
mkdir -p "$TMPDIR"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/validate_bundle.py
python -m pytest -q \
 worktrees/slime-lw10/tests/test_async_s1.py \
 worktrees/slime-lw10/tests/test_background_commit.py \
 worktrees/slime-lw10/tests/test_background_recovery.py \
 worktrees/slime-lw10/tests/test_background_driver.py \
 worktrees/slime-lw10/tests/test_objective_chunk_parity.py -k 'not frozen'
python -m pytest -q worktrees/slime-lw10/tests/test_async_s1_config.py -k launcher_refuses_busy
