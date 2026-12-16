#!/usr/bin/env bash
# Synchronize research/r1, check remote prerequisites, then launch a detached
# tmux job on the AI container. The actual job exit code is stored in
# $RUN_ROOT/exit_code; startup success only means the job was submitted.
set -euo pipefail

RUN_ID="${1:-}"
if [ -z "$RUN_ID" ]; then
  echo "usage: r1-run.sh <run-id> (stdin: task bash script)" >&2
  exit 2
fi
case "$RUN_ID" in
  *[!A-Za-z0-9._-]*)
    echo "r1-run: run-id contains unsafe characters: $RUN_ID" >&2
    exit 2
    ;;
esac
: "${NOA_AI_HOST:?NOA_AI_HOST is required}"
NOA_AI_PORT="${NOA_AI_PORT:-22}"
NOA_AI_REMOTE_ROOT="${NOA_AI_REMOTE_ROOT:-noa-research}"
NOA_R1_YUUKA_COMMIT="8d76d5e236da3934d12b7eb197acf0868c4eacf4"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SSH_CMD=(ssh -F /dev/null -o BatchMode=yes -p "$NOA_AI_PORT")

# Refuse to start if another R1 tmux job is running on the remote module.
ACTIVE="$("${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s <<'REMOTE_CHECK'
set -euo pipefail
if command -v tmux >/dev/null 2>&1; then
  tmux list-sessions -F '#{session_name}' 2>/dev/null | grep -E '^r1-' || true
fi
REMOTE_CHECK
)"
if [ -n "$ACTIVE" ]; then
  echo "r1-run: active remote R1 tmux sessions present:" >&2
  echo "$ACTIVE" >&2
  exit 5
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/r1-run.XXXXXX")"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT
TASK_FILE="$TMP_DIR/task.sh"
MANIFEST_FILE="$TMP_DIR/source-sha256.txt"
cat > "$TASK_FILE"
if [ ! -s "$TASK_FILE" ]; then
  echo "r1-run: stdin task script is empty" >&2
  exit 2
fi

SYNC_OUT="$(R1_MANIFEST_OUT="$MANIFEST_FILE" bash "$SCRIPT_DIR/r1-sync.sh" </dev/null)"
SOURCE_SHA="$(printf '%s\n' "$SYNC_OUT" | awk -F= '$1=="NOA_R1_SOURCE_SHA256"{print $2; exit}')"
if [ -z "$SOURCE_SHA" ]; then
  echo "r1-run: r1-sync.sh did not report NOA_R1_SOURCE_SHA256" >&2
  exit 1
fi
export NOA_R1_SOURCE_SHA256="$SOURCE_SHA"

{
  cat <<'BOOTSTRAP_HEAD'
set -euo pipefail
export PATH="$HOME/.local/go/bin:$PATH"
if ! command -v tmux >/dev/null 2>&1; then
  echo "r1-run: remote tmux is required" >&2
  exit 1
fi
if [ ! -d "$HOME/yuuka" ]; then
  echo "r1-run: remote yuuka directory missing: $HOME/yuuka" >&2
  exit 5
fi
YUUKA_HEAD="$(git -C "$HOME/yuuka" rev-parse HEAD 2>/dev/null || true)"
if [ "$YUUKA_HEAD" != "8d76d5e236da3934d12b7eb197acf0868c4eacf4" ]; then
  echo "r1-run: remote yuuka HEAD $YUUKA_HEAD != 8d76d5e236da3934d12b7eb197acf0868c4eacf4" >&2
  exit 5
fi
BOOTSTRAP_HEAD
  cat <<EOF
cd "\$HOME/$NOA_AI_REMOTE_ROOT/r1"
if [ ! -f go.work ]; then
  go work init . ../../yuuka
else
  grep -Eq '^[[:space:]]*\\.([[:space:]]|$)' go.work && grep -Eq '^[[:space:]]*\\.\\./\\.\\./yuuka([[:space:]]|$)' go.work || {
    echo "r1-run: existing go.work does not include . and ../../yuuka" >&2
    exit 5
  }
fi
export RUN_ID="$RUN_ID"
export RUN_ROOT="\$HOME/$NOA_AI_REMOTE_ROOT/r1-runs/$RUN_ID"
mkdir -p "\$HOME/$NOA_AI_REMOTE_ROOT/r1-runs"
if ! mkdir "\$RUN_ROOT" 2>/dev/null; then
  echo "r1-run: RUN_ROOT already exists: \$RUN_ROOT" >&2
  exit 3
fi
cat > "\$RUN_ROOT/task.sh" <<'R1_TASK_EOF'
EOF
  cat "$TASK_FILE"
  cat <<'BOOTSTRAP_MID'
R1_TASK_EOF
cat > "$RUN_ROOT/source-sha256.txt" <<'R1_MANIFEST_EOF'
BOOTSTRAP_MID
  cat "$MANIFEST_FILE"
  cat <<EOF
R1_MANIFEST_EOF
cat > "\$RUN_ROOT/launch.sh" <<'R1_LAUNCH_EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "\$HOME/$NOA_AI_REMOTE_ROOT/r1"
export PATH="\$HOME/.local/go/bin:\$PATH"
export RUN_ID="$RUN_ID"
export R1_RUN_ID="$RUN_ID"
export RUN_ROOT="\$HOME/$NOA_AI_REMOTE_ROOT/r1-runs/$RUN_ID"
export NOA_R1_SOURCE_SHA256="$SOURCE_SHA"
set +e
bash "\$RUN_ROOT/task.sh" > "\$RUN_ROOT/run.log" 2>&1
rc=\$?
echo "\$rc" > "\$RUN_ROOT/exit_code.tmp"
mv "\$RUN_ROOT/exit_code.tmp" "\$RUN_ROOT/exit_code"
exit \$rc
R1_LAUNCH_EOF
chmod +x "\$RUN_ROOT/launch.sh"
SESSION="r1-$RUN_ID"
if tmux has-session -t "\$SESSION" 2>/dev/null; then
  echo "r1-run: tmux session already exists: \$SESSION" >&2
  exit 5
fi
tmux new-session -d -s "\$SESSION" "bash '\$RUN_ROOT/launch.sh'"
echo "R1_RUN_ID=$RUN_ID"
echo "RUN_ROOT=\$RUN_ROOT"
echo "NOA_R1_SOURCE_SHA256=$SOURCE_SHA"
echo "TMUX_SESSION=\$SESSION"
EOF
} | "${SSH_CMD[@]}" "$NOA_AI_HOST" bash -s
