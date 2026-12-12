#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/activate.sh"
mkdir -p "$SLIMERL_IPC/tmp" "$SLIMERL_IPC/r" "$TRITON_CACHE_DIR"
# Do not remount shared filesystems or alter another experiment's runtime.
shm_bytes=$(df -B1 --output=size /dev/shm | tail -n 1)
((shm_bytes >= 274877906944)) || { echo 'Require /dev/shm >=256 GiB; provision container with --shm-size=256g.' >&2; exit 2; }
