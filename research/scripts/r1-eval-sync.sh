#!/usr/bin/env bash
# One-way sync of local research/r1_eval into the AI container mirror.
set -euo pipefail

: "${NOA_AI_HOST:?NOA_AI_HOST is required}"
NOA_AI_PORT="${NOA_AI_PORT:-22}"
NOA_AI_REMOTE_ROOT="${NOA_AI_REMOTE_ROOT:-noa-research}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOCAL_SRC="$NOA_ROOT/research/r1_eval"
REMOTE_MIRROR="$NOA_AI_REMOTE_ROOT/r1_eval"

if [ ! -d "$LOCAL_SRC" ]; then
  echo "r1-eval-sync: local source directory missing: $LOCAL_SRC" >&2
  exit 1
fi

SSH_CMD=(ssh -F /dev/null -o BatchMode=yes -p "$NOA_AI_PORT")
RSYNC_SSH="ssh -F /dev/null -o BatchMode=yes -p $NOA_AI_PORT"

EXCLUDES=(
  --exclude='__pycache__'
  --exclude='*.pyc'
  --exclude='*.pyo'
  --exclude='*.log'
  --exclude='*.tmp'
  --exclude='.git'
)

manifest_for_local() {
  local out="$1"
  (
    cd "$LOCAL_SRC"
    find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -name '*.pyo' \
      ! -name '*.log' ! -name '*.tmp' ! -path './.git/*' -printf '%P\n' |
      LC_ALL=C sort | while IFS= read -r rel; do
        printf '%s  %s\n' "$(sha256sum -- "$rel" | awk '{print $1}')" "$rel"
      done
  ) > "$out"
}

manifest_for_remote() {
  local out="$1"
  "${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s -- "$NOA_AI_REMOTE_ROOT" <<'REMOTE_MANIFEST' > "$out"
set -euo pipefail
remote_root="$1"
cd "$HOME/$remote_root/r1_eval"
find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -name '*.pyo' \
  ! -name '*.log' ! -name '*.tmp' ! -path './.git/*' -printf '%P\n' |
  LC_ALL=C sort | while IFS= read -r rel; do
    printf '%s  %s\n' "$(sha256sum -- "$rel" | awk '{print $1}')" "$rel"
  done
REMOTE_MANIFEST
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/r1-eval-sync.XXXXXX")"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

manifest_for_local "$TMP_DIR/local-sha256.txt"
"${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s -- "$REMOTE_MIRROR" <<'REMOTE_MKDIR'
set -euo pipefail
mkdir -p "$HOME/$1"
REMOTE_MKDIR
rsync -az --delete "${EXCLUDES[@]}" -e "$RSYNC_SSH" \
  "$LOCAL_SRC/" "$NOA_AI_HOST:$REMOTE_MIRROR/"
manifest_for_remote "$TMP_DIR/remote-sha256.txt"
if ! cmp -s "$TMP_DIR/local-sha256.txt" "$TMP_DIR/remote-sha256.txt"; then
  echo "r1-eval-sync: local/remote source manifest mismatch" >&2
  diff -u "$TMP_DIR/local-sha256.txt" "$TMP_DIR/remote-sha256.txt" >&2 || true
  exit 1
fi
printf 'R1_EVAL_SYNC_OK\n'
