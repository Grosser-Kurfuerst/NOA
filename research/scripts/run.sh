#!/usr/bin/env bash
# 同步源码后在 AI 容器中执行标准输入命令。
# 用法：run.sh <run-id> <<'BASH' ... BASH
set -euo pipefail

RUN_ID="${1:?用法: run.sh <run-id>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${NOA_AI_HOST:?请设置 NOA_AI_HOST（如 user@host）}"
NOA_AI_PORT="${NOA_AI_PORT:-22}"
REMOTE_ROOT="${NOA_AI_REMOTE_ROOT:-noa-research}"

bash "$SCRIPT_DIR/sync.sh" </dev/null

{
  printf '%s\n' 'set -euo pipefail'
  printf 'cd "$HOME/%s"\n' "$REMOTE_ROOT"
  printf '%s\n' 'export PATH="$PWD/.tools:$PATH"'
  printf '%s\n' 'source .venv/bin/activate'
  printf 'export RUN="$HOME/%s/runs/%s"\n' "$REMOTE_ROOT" "$RUN_ID"
  printf '%s\n' 'test -d "$RUN" || { echo "run 目录不存在: $RUN" >&2; exit 1; }'
  cat
} | ssh -F /dev/null -o BatchMode=yes -p "$NOA_AI_PORT" "$NOA_AI_HOST" 'bash -s'
