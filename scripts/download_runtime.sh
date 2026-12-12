#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
GH=${GH_BIN:-gh}
TAG=${1:-runtime-cu130-py312-20261213}
DEST="$ROOT/local/runtime-download/$TAG"
[[ ! -e "$ROOT/.venv-rl-sglang0518-cu130" && ! -e "$ROOT/.runtime/python" && ! -e "$ROOT/.runtime/cuda-13.0" ]] || { echo 'Runtime already exists; refusing overwrite' >&2; exit 2; }
mkdir -p "$DEST"
"$GH" release download "$TAG" --repo hushijiajun/SlimeRL --dir "$DEST" --pattern 'runtime.tar.gz.part-*' --pattern SHA256SUMS --pattern runtime-manifest.json
(cd "$DEST" && sha256sum -c SHA256SUMS)
cat "$DEST"/runtime.tar.gz.part-* | tar -xzf - -C "$ROOT"
python3 "$ROOT/scripts/relocate_runtime.py" --from-root "$(cat "$ROOT/local/exported-runtime-root.txt")"
echo 'Runtime installed. Next: source activate.sh; mkdir -p "$TMPDIR"; python scripts/download_assets.py --models --data'
