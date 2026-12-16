#!/usr/bin/env bash
# One-way sync of local research/r1 into the AI container mirror.
set -euo pipefail

: "${NOA_AI_HOST:?NOA_AI_HOST is required}"
NOA_AI_PORT="${NOA_AI_PORT:-22}"
NOA_AI_REMOTE_ROOT="${NOA_AI_REMOTE_ROOT:-noa-research}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOCAL_SRC="$NOA_ROOT/research/r1"

if [ ! -d "$LOCAL_SRC" ]; then
  echo "r1-sync: local source directory missing: $LOCAL_SRC" >&2
  exit 1
fi

SSH_CMD=(ssh -F /dev/null -o BatchMode=yes -p "$NOA_AI_PORT")
RSYNC_SSH="ssh -F /dev/null -o BatchMode=yes -p $NOA_AI_PORT"
REMOTE_MIRROR="$NOA_AI_REMOTE_ROOT/r1"

EXCLUDES=(
  --exclude=go.work
  --exclude=go.work.sum
  --exclude='*.test'
  --exclude='*.out'
  --exclude='*.log'
  --exclude='*.tmp'
  --exclude='/r1lab'
  --exclude='.git'
  --exclude='/logs'
  --exclude='/artifacts'
)

manifest_for_local() {
  local out="$1"
  (
    cd "$LOCAL_SRC"
    find . -type f \
      ! -name 'go.work' ! -name 'go.work.sum' \
      ! -name '*.test' ! -name '*.out' ! -name '*.log' ! -name '*.tmp' \
      ! -path './.git/*' ! -path './logs/*' ! -path './artifacts/*' \
      -printf '%P\n' | LC_ALL=C sort | while IFS= read -r rel; do
        printf '%s  %s\n' "$(sha256sum -- "$rel" | awk '{print $1}')" "$rel"
      done
  ) > "$out"
}

manifest_for_remote() {
  local out="$1"
  "${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s -- "$NOA_AI_REMOTE_ROOT" <<'REMOTE_MANIFEST' > "$out"
set -euo pipefail
remote_root="$1"
cd "$HOME/$remote_root/r1"
find . -type f \
  ! -name 'go.work' ! -name 'go.work.sum' \
  ! -name '*.test' ! -name '*.out' ! -name '*.log' ! -name '*.tmp' \
  ! -path './.git/*' ! -path './logs/*' ! -path './artifacts/*' \
  -printf '%P\n' | LC_ALL=C sort | while IFS= read -r rel; do
    printf '%s  %s\n' "$(sha256sum -- "$rel" | awk '{print $1}')" "$rel"
  done
REMOTE_MANIFEST
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/r1-sync.XXXXXX")"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

LOCAL_MANIFEST="${R1_MANIFEST_OUT:-$TMP_DIR/source-sha256.txt}"
mkdir -p "$(dirname "$LOCAL_MANIFEST")"
manifest_for_local "$LOCAL_MANIFEST"

"${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s -- "$REMOTE_MIRROR" <<'REMOTE_MKDIR'
set -euo pipefail
mkdir -p "$HOME/$1"
REMOTE_MKDIR

rsync -az --delete "${EXCLUDES[@]}" -e "$RSYNC_SSH" \
  "$LOCAL_SRC/" "$NOA_AI_HOST:$REMOTE_MIRROR/"

manifest_for_remote "$TMP_DIR/remote-sha256.txt"
if ! cmp -s "$LOCAL_MANIFEST" "$TMP_DIR/remote-sha256.txt"; then
  echo "r1-sync: local/remote source manifest mismatch" >&2
  diff -u "$LOCAL_MANIFEST" "$TMP_DIR/remote-sha256.txt" >&2 || true
  exit 1
fi
if [ -s "$TMP_DIR/remote-sha256.txt" ] && [ "$(grep -c 'go.work' "$TMP_DIR/remote-sha256.txt" || true)" != "0" ]; then
  echo "r1-sync: local workspace files leaked into source manifest" >&2
  exit 1
fi
SHA="$(sha256sum "$LOCAL_MANIFEST" | awk '{print $1}')"
printf 'NOA_R1_SOURCE_SHA256=%s\n' "$SHA"
printf 'R1_SOURCE_MANIFEST=%s\n' "$LOCAL_MANIFEST"
