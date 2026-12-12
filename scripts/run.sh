#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export SLIMERL_ROOT="$ROOT"
export SLIMERL_OBJECTIVE_CHUNK_BLOCKS=${SLIMERL_OBJECTIVE_CHUNK_BLOCKS:-32}
exec bash "$ROOT/worktrees/slime-lw10/async_s1/run.sh" "${1:-check}"
