#!/usr/bin/env bash
# 单向同步本地 research/ 源码到 AI 容器 ~/noa-research/。
# 仅镜像 noa_r0/、tests/、configs/（各自内部允许 --delete），绝不清理远端根目录。
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${NOA_AI_HOST:?请设置 NOA_AI_HOST（如 user@host）}"
NOA_AI_PORT="${NOA_AI_PORT:-22}"
REMOTE_ROOT="${NOA_AI_REMOTE_ROOT:-noa-research}"

command -v rsync >/dev/null || { echo "本地缺少 rsync" >&2; exit 1; }
command -v ssh >/dev/null || { echo "本地缺少 ssh" >&2; exit 1; }

SSH_OPTS=(-F /dev/null -o BatchMode=yes -p "$NOA_AI_PORT")
RSYNC_RSH="ssh -F /dev/null -o BatchMode=yes -p ${NOA_AI_PORT}"

ssh "${SSH_OPTS[@]}" "$NOA_AI_HOST" \
  "command -v rsync >/dev/null && mkdir -p \"\$HOME/${REMOTE_ROOT}\""

# 三个镜像子目录：仅在其中清理已删除的源码文件
for d in noa_r0 tests configs; do
  [ -d "$SRC_DIR/$d" ] || { echo "缺少本地目录 $SRC_DIR/$d" >&2; exit 1; }
  rsync -a --delete \
    --exclude '__pycache__/' --exclude '*.pyc' --exclude '.pytest_cache/' \
    -e "$RSYNC_RSH" \
    "$SRC_DIR/$d/" "$NOA_AI_HOST:${REMOTE_ROOT}/$d/"
done

# 顶层文件：只更新，不删除远端其他内容
FILES=(pyproject.toml)
for lock in uv.lock requirements.lock; do
  [ -f "$SRC_DIR/$lock" ] && FILES+=("$lock")
done
(cd "$SRC_DIR" && rsync -a -e "$RSYNC_RSH" "${FILES[@]}" "$NOA_AI_HOST:${REMOTE_ROOT}/")
