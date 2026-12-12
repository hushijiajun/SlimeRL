#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:?Usage: export_runtime.sh /destination/runtime.tar.gz}
[[ ! -e "$OUT" ]] || { echo 'Refusing overwrite' >&2; exit 2; }
for rel in .runtime/python .runtime/cuda-13.0 .venv-rl-sglang0518-cu130; do [[ -d "$ROOT/$rel" ]]; done
mkdir -p "$ROOT/local"
printf '%s\n' "$ROOT" > "$ROOT/local/exported-runtime-root.txt"
tar --use-compress-program='gzip -1' --exclude=__pycache__ --exclude='*.pyc' -cf "$OUT" -C "$ROOT" .runtime/python .runtime/cuda-13.0 .venv-rl-sglang0518-cu130 local/exported-runtime-root.txt
(cd "$(dirname -- "$OUT")" && sha256sum "$(basename -- "$OUT")" > "$(basename -- "$OUT").sha256")
printf 'After extraction: python3 scripts/relocate_runtime.py --from-root %q\n' "$ROOT"
