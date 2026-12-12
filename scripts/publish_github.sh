#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
GH=${GH_BIN:-$ROOT/local/gh}
export GH_CONFIG_DIR=${GH_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/gh}
OWNER=hushijiajun
REPO=hushijiajun/SlimeRL
[[ -x "$GH" ]] || { echo 'Install GitHub CLI or set GH_BIN to its path' >&2; exit 2; }
login=$("$GH" api user --jq .login)
[[ "$login" == "$OWNER" ]] || { echo "Authenticated as $login; expected $OWNER" >&2; exit 3; }
python3 scripts/validate_bundle.py
[[ -s docs/VALIDATION.md ]] || { echo 'Validation document missing' >&2; exit 4; }
[[ -d .git ]] || git init -b main
id=$("$GH" api user --jq .id)
git config user.name "$OWNER"
git config user.email "$id+$OWNER@users.noreply.github.com"
git add .
# No runtime, model weights or user authentication may be tracked.
python3 scripts/check_upload.py
if ! git diff --cached --quiet; then git commit -m 'Package LW10 chunk32 async training with reproducible runtime handoff'; fi
"$GH" auth setup-git
if "$GH" repo view "$REPO" --json name >/dev/null 2>&1; then
  url="https://github.com/$REPO.git"
  if git remote get-url origin >/dev/null 2>&1; then
    [[ "$(git remote get-url origin)" == "$url" ]] || { echo 'origin points elsewhere; refusing' >&2; exit 5; }
  else git remote add origin "$url"; fi
  refs=$(git ls-remote origin)
  if [[ -n "$refs" ]]; then
    branch="lw10-oc32-bundle-$(date -u +%Y%m%d-%H%M%S)"
    git push -u origin "HEAD:refs/heads/$branch"
    echo "Existing repository preserved; uploaded branch $branch"
  else git push -u origin HEAD:main; fi
else
  "$GH" repo create "$REPO" --private --description 'LW10 joint DFlash training: chunk32, async staleness=1, background checkpoint verification' --source . --remote origin --push
fi
"$GH" repo view "$REPO" --json url,visibility,defaultBranchRef
