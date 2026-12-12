#!/usr/bin/env bash
set -euo pipefail
WT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=$(cd -- "$WT/../.." && pwd)
export SLIMERL_ROOT="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
cd "$WT"
export SLIMERL_ASYNC_CASE=${SLIMERL_ASYNC_CASE:-$(/usr/bin/python3 -m async_s1.config --case)}
mode=${1:-check}
case "$mode" in check|start|resume) ;; *) echo 'Usage: run.sh [check|start|resume]' >&2; exit 2 ;; esac
# The default check is stdlib-only: no Ray connection, GPU allocation or writes.
/usr/bin/python3 -m async_s1.config >/dev/null
if [[ "$mode" == check ]]; then
  /usr/bin/python3 -m async_s1.config
  exit 0
fi
# Refuse before mounting, creating files, or invoking any Ray command.
if pgrep -x gcs_server >/dev/null; then
  echo 'Existing Ray cluster detected. Refusing to start or stop any cluster.' >&2; exit 5
fi
for gpu in {0..7}; do
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  ((used <= 64)) || { echo "GPU $gpu is busy; refusing launch" >&2; exit 6; }
done
[[ "$SLIMERL_ASYNC_CASE" == *_bgverify_* ]] || { echo 'Background verifier requires a new _bgverify_ case' >&2; exit 8; }
OUT=$ROOT/outputs/experiments/$SLIMERL_ASYNC_CASE
REPORT=$ROOT/reports/joint_loss_function/$SLIMERL_ASYNC_CASE
LOG=$ROOT/logs/$SLIMERL_ASYNC_CASE
RUN=$ROOT/run/$SLIMERL_ASYNC_CASE
if [[ "$mode" == start ]]; then
  [[ ! -e "$OUT" && ! -e "$REPORT/joint_state/active_pair.json" ]] || { echo 'Fresh output already exists' >&2; exit 3; }
  active=0
else
  active=$(/usr/bin/python3 - "$REPORT/joint_state/active_pair.json" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text());m=json.loads(Path(p['manifest']).read_text())
assert p['status']==m['status']=='committed' and p['update']==m['update']
assert 0 < p['update'] < 512
print(p['update'])
PY
)
  /usr/bin/python3 -m async_s1.recovery --out "$OUT" --state "$REPORT/joint_state" --kind pair --start "$active"
fi
python3 "$ROOT/scripts/preflight.py" --require-idle
bash "$ROOT/scripts/prepare_runtime.sh"
source "$ROOT/activate.sh"
export PYTHONPATH="$WT:$ROOT/worktrees/Megatron-LM-slime:$ROOT/upstream/SpecForge:$WT/async_s1/baseline/project_tools:$ROOT/scripts:$ROOT/upstream/verl-dapo-reproduction"
export TRITON_CACHE_DIR="$SLIMERL_IPC/async_s1_triton"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
mkdir -p "$TRITON_CACHE_DIR" "$LOG" "$RUN" "$REPORT"
[[ ! -e "$RUN/STOP_REQUESTED" ]] || { echo 'STOP_REQUESTED is present; remove it intentionally before resuming' >&2; exit 7; }
# Avoid a shared mutable checkout: ensure imports resolve to this copy.
python -c 'import slime,pathlib,sys; assert pathlib.Path(slime.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]))' "$WT"
source "$WT/scripts/models/qwen3-8B.sh"
node_ip=$(hostname -I | awk '{print $1}')
export NODE_IP="$node_ip" RAY_ADDRESS="$node_ip:21100"
ray_tmp=$(mktemp -d "$SLIMERL_IPC/as1.XXXXXX")
export RAY_TMPDIR="$ray_tmp"
started=0
cleanup() {
  local rc=$?
  if ((started)); then
    ray stop --force >/dev/null 2>&1 || true
    mkdir -p "$LOG/ray/$(basename "$ray_tmp")"
    rsync -a "$ray_tmp/session_latest/logs/" "$LOG/ray/$(basename "$ray_tmp")/" || true
  fi
  printf 'EXIT rc=%s\n' "$rc" >> "$RUN/status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
started=1
ray start --head --object-store-memory=137438953472 --node-ip-address "$node_ip" --num-gpus 8 --port=21100 \
  --node-manager-port=21101 --object-manager-port=21102 --dashboard-port=21103 \
  --min-worker-port=21200 --max-worker-port=21599 --disable-usage-stats \
  --include-dashboard=false --temp-dir "$ray_tmp"
mapfile -d '' ARGS < <(python -m async_s1.config --start "$active" --emit)
((${#ARGS[@]} > 0))
printf 'RUNNING start_update=%s max_staleness=1\n' "$active" > "$RUN/status"
printf '%s\n' "$$" > "$RUN/launcher.pid"
python tools/joint_dflash_lw10_async_s1.py "${MODEL_ARGS[@]}" "${ARGS[@]}" 2>&1 | tee -a "$LOG/driver.log"
