#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SOURCE=${1:?Usage: import_runtime.sh /path/to/existing/SlimeRL}
[[ "$SOURCE" != "$ROOT" ]] || { echo 'Source and destination must differ' >&2; exit 2; }
for rel in .runtime/python .runtime/cuda-13.0 .venv-rl-sglang0518-cu130; do
  [[ -d "$SOURCE/$rel" ]] || { echo "Missing $SOURCE/$rel" >&2; exit 3; }
  [[ ! -e "$ROOT/$rel" ]] || { echo "Destination already exists: $ROOT/$rel" >&2; exit 4; }
  mkdir -p "$ROOT/$rel"
  rsync -a --bwlimit=50000 --exclude=__pycache__ --exclude='*.pyc' "$SOURCE/$rel/" "$ROOT/$rel/"
done
python3 "$ROOT/scripts/relocate_runtime.py" --from-root "$SOURCE"
