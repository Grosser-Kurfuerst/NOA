"""R0-C 真实编码轨迹：数据读取、候选抽取、人工标注冻结、四组执行与评分汇总。

数据来源：nebius/SWE-rebench-openhands-trajectories 固定 revision 的 parquet。
轨迹中的命令、代码、参数与文本只作为数据读取，任何情况下都不执行其中的命令。

命令（由 noa_r0.__main__ 注册）：
    python -m noa_r0 traces candidates --run "$RUN" --input data/swe/trajectories.parquet --seed 42 --tasks 100
    python -m noa_r0 traces freeze     --run "$RUN" --labels "$RUN/c/labels.jsonl" --seed 42
    python -m noa_r0 traces evaluate   --run "$RUN" --split explore --max-new-tokens 32
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from . import cases as Bcases
from . import diagnostics as Diag
from . import generate as G
from . import measure as Bm
from . import runtime as R
from . import score as S
from . import util as U

DATASET_REPO = "nebius/SWE-rebench-openhands-trajectories"
DATASET_REVISION = "35455389ab51bf5e2306bfd436ef72d0f98bf882"
DATASET_SHA256 = "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1"
DATASET_LICENSE = "CC BY 4.0（Nebius，SWE-rebench-openhands-trajectories）"

TEMPLATE_VERSION = "r0c-v1"
DEFAULT_SEED = 42
CAP_TOTAL = 4096
QUESTION_MARGIN = 64
GENERATION_RESERVE = 32
CANDIDATE_MARGIN = QUESTION_MARGIN + GENERATION_RESERVE  # 96
DEFAULT_TASKS_PER_CLASS = 10
DEFAULT_CANDIDATE_TASKS = 100
DEFAULT_MAX_NEW_TOKENS = 32
MIN_VALID_TASKS = 20
MAX_VALID_TASKS = 50
DEFAULT_TOTAL_TASKS = 30
CLASS_KEYS = ("EVICT/redundant", "RETRACT/clean", "RETRACT/coupled")
HOLDOUT_FRACTION_NUM = 1
HOLDOUT_FRACTION_DEN = 5  # 20%

PROMPT_SUFFIX_V1 = "只回答值。"
PROMPT_SUFFIX_V2 = "只输出一行原值，不加单位、标点或代码块。"

C_KINDS = ("EVICT", "RETRACT")
SUBTYPES = ("redundant", "clean", "coupled")
C_FAMILIES = ("test_failures", "config_value", "path_or_identifier", "other")
EVIDENCE_FORMS = ("kv", "narrative", "other")
ANSWER_TYPES = ("integer", "literal")
GROUP_ORDER = ("A", "B", "C", "D")

CALIBRATION_TASKS = (
    {
        "name": "synthetic-int-1",
        "context": "Synthetic record: a box contains 12 balls, and 5 of them are red.",
        "question": "How many of the balls in the box are blue?",
        "gold": "7",
        "answer_type": "integer",
    },
    {
        "name": "synthetic-int-2",
        "context": "Synthetic record: a document has 20 pages and 8 pages have been read.",
        "question": "How many pages of the document are still unread?",
        "gold": "12",
        "answer_type": "integer",
    },
    {
        "name": "synthetic-literal-1",
        "context": "Synthetic record: the setting `mode` in the sample configuration is `staging`.",
        "question": "What is the current value of the setting `mode`?",
        "gold": "staging",
        "answer_type": "literal",
    },
)

C_SOURCE_PATTERNS = ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml")

TEST_COMMAND_RE = re.compile(
    r"\b(pytest|py\.test|unittest|tox|nox|nosetests|npm\s+(?:run\s+)?test|yarn\s+test|"
    r"pnpm\s+test|npx\s+jest|jest|vitest|go\s+test|cargo\s+test|mvn\s+test|gradle\s+test|"
    r"make\s+test|rspec)\b"
)
TRUNCATION_MARKERS = (
    "truncated",
    "<response clipped>",
    "[output clipped]",
    "[command output truncated]",
    "characters omitted",
    "output omitted",
)
INT_RE = re.compile(r"^[+-]?[0-9]+$")
KV_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*]\s*)?[\"']?([A-Za-z_][A-Za-z0-9_.\-]{0,60})[\"']?\s*[:=]\s*([^#\n]{1,120}?)\s*$"
)
BASH_READ_RE = re.compile(r"^\s*(?:cat|head|tail|nl|less|more|sed\s+-n|grep|rg)\b")
BASH_WRITE_RE = re.compile(r"(?:sed\s+-i|\btee\b|>\s*[^&|]|\bcp\s+|\bmv\s+)")

C_GROUP_COLUMNS = list(Bm.GROUP_COLUMNS) + [
    "raw_text",
    "normalized_answer",
    "correct",
    "stale_hit",
    "format_failure",
    "format_reason",
    "stop_reason",
    "generated_tokens",
    "answer_tokens",
    "eos_hit",
    "gold",
    "answer_type",
    "subtype",
    "family",
    "evidence_form",
]
C_PAIRED_COLUMNS = list(Bm.PAIRED_COLUMNS) + [
    "kl_D_to_add",
    "kl_A_to_add",
    "kv_restore_delta",
    "subtype",
    "family",
    "evidence_form",
    "answer_type",
    "gold_tokens",
    "shared_first_token",
    "removed_start_ratio",
    "delta_bucket",
    "d_bucket",
    "position_bucket",
    "correct_A",
    "correct_B",
    "correct_C",
    "correct_D",
    "stale_hit_A",
    "stale_hit_B",
    "stale_hit_C",
    "stale_hit_D",
    "format_fail_A",
    "format_fail_B",
    "format_fail_C",
    "format_fail_D",
    "stop_reason_A",
    "stop_reason_B",
    "stop_reason_C",
    "stop_reason_D",
    "normalized_A",
    "normalized_B",
    "normalized_C",
    "normalized_D",
    "question_start_position",
]

REJECTION_COLUMNS = [
    "instance_id",
    "trajectory_id",
    "row_index",
    "msg_index",
    "reason",
    "detail",
]


class TracesError(Bm.PreflightError):
    """C 阶段输入 / 冻结 / 评分校验失败。"""


class TracesGateError(TracesError):
    """冻结/评估门禁拒绝；status_kind 为 blocked 或 invalid。"""

    status_kind = "invalid"


class TracesBlockedError(TracesGateError):
    """来源/样本不足或无法划分（blocked）。"""

    status_kind = "blocked"


class TracesInvalidError(TracesGateError):
    """规模非法、错配、泄漏或计算错误（invalid）。"""

    status_kind = "invalid"


# --------------------------------------------------------------------------- 基础工具
def hash_order_key(seed: int, instance_id: str) -> str:
    return hashlib.sha256(f"{seed}|{instance_id}".encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_list(tokenizer, text: str) -> List[int]:
    return [int(t) for t in tokenizer(text, add_special_tokens=False)["input_ids"]]


def encode_len(tokenizer, text: str) -> int:
    return len(encode_list(tokenizer, text))


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _refuse_existing(directory: Path, names: Sequence[str]) -> None:
    existing = [n for n in names if (directory / n).exists()]
    if existing:
        raise TracesError(f"输出目录已有同名结果，拒绝混写/覆盖：{directory} -> {existing}")


def bucket_of(value: int) -> str:
    if value < 256:
        return "[0,256)"
    if value < 1024:
        return "[256,1024)"
    return "[1024,+inf)"


def position_bucket(ratio: float) -> str:
    if ratio < 1.0 / 3.0:
        return "front"
    if ratio < 2.0 / 3.0:
        return "mid"
    return "back"


def source_hashes(research_root: str | Path) -> Dict[str, str]:
    return U.hash_sources(research_root, C_SOURCE_PATTERNS)


def check_script_hashes(research_root: str | Path, recorded: Mapping[str, str], what: str) -> None:
    current = source_hashes(research_root)
    changed = []
    for rel, sha in recorded.items():
        if current.get(rel) != sha:
            changed.append(rel)
    extra = [rel for rel in current if rel not in recorded]
    if changed or extra:
        raise TracesInvalidError(
            f"invalid: {what}: 脚本哈希与冻结记录不一致（changed={changed}, new={extra}）"
        )


def file_sha(path: str | Path) -> str:
    return U.sha256_file(path)


# --------------------------------------------------------------------------- 数据读取
def iter_parquet_rows(
    parquet_path: str | Path,
    columns: Sequence[str],
    batch_size: int = 32,
    filter_fn=None,
):
    """流式读取 parquet（不转 pandas），返回带全局行号的 python dict。

    filter_fn 只接收非 trajectory 的轻量列；未命中的行不把嵌套 trajectory 转为 Python
    对象，避免全量轨迹反序列化的开销。
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet_path))
    names = set(pf.schema_arrow.names)
    missing = [c for c in columns if c not in names]
    if missing:
        raise TracesError(f"parquet 缺少列：{missing}；实际列：{sorted(names)}")
    base = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=list(columns)):
        n = batch.num_rows
        id_cols = [c for c in columns if c != "trajectory"]
        decoded = {c: batch.column(c).to_pylist() for c in id_cols}
        traj_col = batch.column("trajectory") if "trajectory" in columns else None
        if traj_col is not None:
            for i in range(n):
                row = {c: decoded[c][i] for c in id_cols}
                if filter_fn is not None and not filter_fn(row):
                    continue
                row["trajectory"] = traj_col[i].as_py()
                row["_row_index"] = base + i
                yield row
        else:
            for i in range(n):
                row = {c: decoded[c][i] for c in id_cols}
                if filter_fn is not None and not filter_fn(row):
                    continue
                row["_row_index"] = base + i
                yield row
        base += n


def dataset_metadata(parquet_path: str | Path) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    path = Path(parquet_path)
    if not path.exists():
        raise TracesError(f"数据集文件不存在：{path}")
    pf = pq.ParquetFile(str(path))
    return {
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "sha256": file_sha(path),
        "row_count": int(pf.metadata.num_rows),
        "row_groups": int(pf.metadata.num_row_groups),
        "columns": list(pf.schema_arrow.names),
    }


def dataset_index(parquet_path: str | Path, seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """轻量元数据扫描：收集每个任务的轨迹行号，并按 sha256(seed|instance_id) 升序排列。"""
    tasks: Dict[str, List[Dict[str, Any]]] = {}
    for row in iter_parquet_rows(parquet_path, ("instance_id", "trajectory_id", "repo")):
        iid = row["instance_id"]
        if not isinstance(iid, str) or not iid:
            continue
        tasks.setdefault(iid, []).append(
            {
                "row_index": int(row["_row_index"]),
                "trajectory_id": str(row.get("trajectory_id")),
                "repo": str(row.get("repo")),
            }
        )
    out = []
    for iid, rows in tasks.items():
        rows_sorted = sorted(rows, key=lambda r: (r["trajectory_id"], r["row_index"]))
        out.append(
            {
                "instance_id": iid,
                "repo": rows_sorted[0]["repo"],
                "rows": rows_sorted,
            }
        )
    out.sort(key=lambda r: (hash_order_key(seed, r["instance_id"]), r["instance_id"]))
    return out


def load_rows_for_keys(
    parquet_path: str | Path,
    keys: Iterable[Tuple[str, str]],
    *,
    include_trajectory: bool = True,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """按 (instance_id, trajectory_id) 流式读取指定行；重复主键记录为歧义。"""
    wanted = {(str(a), str(b)) for a, b in keys}
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    columns = ["instance_id", "trajectory_id", "repo"]
    if include_trajectory:
        columns.append("trajectory")
    def _match(row: Mapping[str, Any]) -> bool:
        return (str(row.get("instance_id")), str(row.get("trajectory_id"))) in wanted

    for row in iter_parquet_rows(parquet_path, columns, batch_size=32, filter_fn=_match):
        key = (str(row.get("instance_id")), str(row.get("trajectory_id")))
        entry = found.get(key)
        info = {
            "instance_id": key[0],
            "trajectory_id": key[1],
            "repo": row.get("repo"),
            "row_index": int(row["_row_index"]),
            "trajectory": row.get("trajectory"),
        }
        if entry is not None:
            entry.setdefault("ambiguities", []).append(int(row["_row_index"]))
        else:
            found[key] = info
    return found


# --------------------------------------------------------------------------- 文本渲染与配对
def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _render_tool_calls(msg: Mapping[str, Any]) -> List[str]:
    lines: List[str] = []
    calls = msg.get("tool_calls")
    if not isinstance(calls, list):
        return lines
    for idx, tc in enumerate(calls):
        if not isinstance(tc, dict):
            lines.append(f"tool_call[{idx}]: {tc}")
            continue
        tc_id = tc.get("id")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name") or tc.get("name")
        args = fn.get("arguments") if fn else tc.get("arguments")
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                disp = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
            except Exception:
                disp = args
        elif args is None:
            disp = ""
        elif isinstance(args, (dict, list)):
            disp = json.dumps(args, ensure_ascii=False, sort_keys=True)
        else:
            disp = str(args)
        lines.append(f"tool_call[{idx}]: id={tc_id} name={name} arguments={disp}")
    return lines


def render_message(msg: Mapping[str, Any], msg_index: int) -> str:
    """把一条消息渲染为统一纯文本记录（只保留顺序、角色、工具名与必要参数）。"""
    role = str(msg.get("role") or "")
    lines = [f"# Message {msg_index} | role={role}"]
    content = _content_text(msg.get("content"))
    if role == "assistant":
        if content.strip():
            lines.append("content:")
            lines.append(content)
        lines.extend(_render_tool_calls(msg))
    elif role == "tool":
        lines.append(
            f"tool_result: tool_call_id={msg.get('tool_call_id')} name={msg.get('name')}"
        )
        if content != "":
            lines.append("content:")
            lines.append(content)
    else:
        if content != "":
            lines.append("content:")
            lines.append(content)
    # 只去除记录末尾空白，避免与记录分隔换行合并；不裁剪记录内容
    return "\n".join(lines).rstrip()


def render_trajectory(messages: Sequence[Mapping[str, Any]]) -> List[str]:
    return [render_message(m, i) for i, m in enumerate(messages)]


def raw_message_text(msg: Mapping[str, Any]) -> str:
    """消息原始文本（角色内容 + 工具调用参数），用于事实存在性核对，不含渲染表头。"""
    if not isinstance(msg, dict):
        return ""
    parts = [_content_text(msg.get("content"))]
    calls = msg.get("tool_calls")
    if isinstance(calls, list):
        for tc in calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            args = fn.get("arguments") if fn else tc.get("arguments")
            if isinstance(args, str):
                parts.append(args)
            elif args is not None:
                parts.append(json.dumps(args, ensure_ascii=False, sort_keys=True))
    return "\n".join(p for p in parts if p)


def analyze_trajectory(
    messages: Sequence[Mapping[str, Any]],
    *,
    instance_id: str = "",
    trajectory_id: str = "",
    row_index: int = -1,
) -> Dict[str, Any]:
    """配对 assistant.tool_calls[].id 与 tool.tool_call_id，返回事件与剔除记录。

    只对字符串形式的 function.arguments 做 JSON 解析；缺失、重复或无法配对的事件
    写入 rejections，不依靠相邻顺序猜测。
    """
    records = render_trajectory(messages)
    rejections: List[Dict[str, Any]] = []
    calls: Dict[str, Dict[str, Any]] = {}
    call_order: List[str] = []
    duplicate_calls: set = set()
    results: Dict[str, Any] = {}
    duplicate_results: set = set()

    def reject(msg_index: Any, reason: str, detail: str = "") -> None:
        rejections.append(
            {
                "instance_id": instance_id,
                "trajectory_id": trajectory_id,
                "row_index": int(row_index),
                "msg_index": msg_index,
                "reason": reason,
                "detail": detail,
            }
        )

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            reject(i, "message_not_object", str(type(msg)))
            continue
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if not tcs:
                continue
            if not isinstance(tcs, list):
                reject(i, "tool_calls_not_list", str(type(tcs)))
                continue
            for j, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    reject(i, "tool_call_not_object", f"index={j}")
                    continue
                cid = tc.get("id")
                if not isinstance(cid, str) or not cid:
                    reject(i, "missing_tool_call_id", f"index={j}")
                    continue
                if cid in calls or cid in duplicate_calls:
                    duplicate_calls.add(cid)
                    reject(i, "duplicate_tool_call_id", f"id={cid} index={j}")
                    calls.pop(cid, None)
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") if isinstance(fn, dict) else None
                raw_args = fn.get("arguments") if isinstance(fn, dict) else None
                parsed: Optional[Dict[str, Any]] = None
                arg_error: Optional[str] = None
                if isinstance(raw_args, str):
                    try:
                        value = json.loads(raw_args)
                    except Exception as exc:
                        arg_error = "arguments_json_error"
                        reject(i, arg_error, f"id={cid} {type(exc).__name__}")
                    else:
                        if isinstance(value, dict):
                            parsed = value
                        else:
                            arg_error = "arguments_not_object"
                            reject(i, arg_error, f"id={cid} type={type(value).__name__}")
                elif raw_args is None:
                    arg_error = "arguments_missing"
                    reject(i, arg_error, f"id={cid}")
                else:
                    arg_error = "arguments_not_string"
                    reject(i, arg_error, f"id={cid} type={type(raw_args).__name__}")
                calls[cid] = {
                    "call_msg": i,
                    "call_index": j,
                    "call_id": cid,
                    "tool_name": str(name or ""),
                    "arguments": parsed if parsed is not None else {},
                    "arguments_error": arg_error,
                }
                call_order.append(cid)
        elif role == "tool":
            tcid = msg.get("tool_call_id")
            if not isinstance(tcid, str) or not tcid:
                reject(i, "missing_tool_call_id", "tool message")
                continue
            if tcid in results:
                duplicate_results.add(tcid)
                reject(i, "duplicate_tool_result", f"tool_call_id={tcid}")
                continue
            results[tcid] = {
                "result_msg": i,
                "result_text": _content_text(msg.get("content")),
                "result_name": msg.get("name"),
            }

    events: List[Dict[str, Any]] = []
    for cid in call_order:
        if cid in duplicate_calls:
            continue
        call = calls.get(cid)
        if call is None:
            continue
        res = results.get(cid)
        if res is None:
            reject(call["call_msg"], "unpaired_tool_call", f"id={cid}")
            continue
        if cid in duplicate_results:
            continue
        if call["arguments_error"]:
            continue
        events.append(
            {
                "call_msg": int(call["call_msg"]),
                "call_index": int(call["call_index"]),
                "call_id": cid,
                "tool_name": call["tool_name"],
                "arguments": call["arguments"],
                "result_msg": int(res["result_msg"]),
                "result_text": str(res["result_text"]),
                "result_name": res["result_name"],
            }
        )
    events.sort(key=lambda e: (e["call_msg"], e["call_index"], e["result_msg"]))
    for tcid in results:
        if tcid not in calls and tcid not in duplicate_calls:
            reject(results[tcid]["result_msg"], "unpaired_tool_result", f"tool_call_id={tcid}")

    return {"records": records, "events": events, "rejections": rejections}


# --------------------------------------------------------------------------- 值提取
def normalize_command(command: str) -> str:
    s = " ".join(str(command).strip().split())
    while True:
        m = re.match(
            r'^(?:cd\s+(?:"[^"]+"|\'[^\']+\'|[^\s&;]+)\s*(?:&&|;)\s*)(.+)$', s
        )
        if not m:
            break
        s = m.group(1).strip()
    return s


def is_test_command(command: str) -> bool:
    return bool(TEST_COMMAND_RE.search(command))


def looks_truncated(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in TRUNCATION_MARKERS)


def parse_test_summary(text: str) -> Optional[Dict[str, Optional[int]]]:
    """从测试命令输出末尾提取失败/通过计数（仅作候选提示，最终由人工核对）。"""
    if not text or not text.strip():
        return None
    tail = text[-6000:]
    failed = None
    errors = None
    passed = None
    total = None

    # unittest 风格
    m = re.search(r"FAILED\s*\(failures=(\d+)(?:,\s*errors=(\d+))?\)", tail)
    if m:
        failed = int(m.group(1))
        errors = int(m.group(2) or 0)
    m_ran = re.search(r"Ran\s+(\d+)\s+tests?\s+in", tail)
    if m_ran:
        total = int(m_ran.group(1))
    if failed is None:
        # pytest 风格汇总：优先取最后一条 summary 行
        summary_lines = [
            line
            for line in tail.splitlines()
            if re.search(r"\b(failed|passed|error|errors)\b", line)
            and re.search(r"\d+", line)
        ]
        candidate_lines = summary_lines if summary_lines else [tail]
        for line in reversed(candidate_lines):
            m_failed = re.search(r"(\d+)\s+failed\b", line)
            m_errors = re.search(r"(\d+)\s+errors?\b", line)
            m_passed = re.search(r"(\d+)\s+passed\b", line)
            if m_failed or m_passed or m_errors:
                if m_failed:
                    failed = int(m_failed.group(1))
                elif m_passed and not m_failed and not m_errors:
                    failed = 0
                if m_errors:
                    errors = int(m_errors.group(1))
                if m_passed:
                    passed = int(m_passed.group(1))
                break
    if failed is None and re.search(r"\bOK\b", tail) and m_ran:
        failed = 0
    if failed is None:
        m_any = re.search(r"(\d+)\s+(?:tests?\s+)?failed\b", tail)
        if m_any:
            failed = int(m_any.group(1))
    if failed is None:
        return None
    failed_total = int(failed) + int(errors or 0)
    return {
        "failed": int(failed),
        "errors": int(errors or 0),
        "failed_total": failed_total,
        "passed": passed,
        "total": total,
    }


def extract_kv_scalars(text: str, limit: int = 40) -> List[Dict[str, str]]:
    """从读取输出中提取短标量键值（配置/记录），用于候选提示与人工核对。"""
    out: List[Dict[str, str]] = []
    seen = set()
    skip_keys = {"tool_result", "content", "role", "tool_call", "message"}
    for m in KV_LINE_RE.finditer(text):
        key = m.group(1).strip()
        if key.lower() in skip_keys:
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        line = text[line_start : m.end()].lstrip()
        if line.startswith(("#", "tool_result", "content:", "tool_call")):
            continue
        raw = m.group(2).strip()
        value = raw.strip().strip(",").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not value or len(value) > 80 or key in seen:
            continue
        if any(ch in value for ch in "\n\r\t{}[]"):
            continue
        seen.add(key)
        out.append({"key": key, "value": value})
        if len(out) >= limit:
            break
    return out


def scalar_diff(before: str, after: str) -> List[Dict[str, str]]:
    old_map = {kv["key"]: kv["value"] for kv in extract_kv_scalars(before)}
    new_map = {kv["key"]: kv["value"] for kv in extract_kv_scalars(after)}
    diffs = []
    for key in old_map:
        if key in new_map and old_map[key] != new_map[key]:
            diffs.append({"key": key, "stale": old_map[key], "gold": new_map[key]})
    return diffs


# --------------------------------------------------------------------------- 候选发现
def _event_kind(event: Mapping[str, Any]) -> Dict[str, Any]:
    args = event.get("arguments") or {}
    tool = str(event.get("tool_name") or "").lower()
    path = None
    for key in ("path", "file_path", "filename", "file", "filepath", "target_file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            path = val.strip()
            break
    editor_cmd = None
    if isinstance(args.get("command"), str):
        editor_cmd = args["command"].strip()
    if path:
        low = (editor_cmd or "").lower()
        if low in ("view", "read", "open") or (
            not low and any(h in tool for h in ("view", "read", "open"))
        ):
            return {"kind": "file_read", "path": path, "via": "editor"}
        if low in ("create", "str_replace", "insert", "write", "edit", "replace") or any(
            h in tool for h in ("create", "write", "edit", "str_replace")
        ):
            return {"kind": "file_write", "path": path, "via": "editor", "command": low}
    bash_cmd = None
    for key in ("command", "cmd", "bash_command", "script"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            if key == "command" and path:
                continue
            bash_cmd = val
            break
    if bash_cmd is not None:
        norm = normalize_command(bash_cmd)
        if is_test_command(norm):
            return {"kind": "test", "key": norm, "command": bash_cmd}
        if BASH_READ_RE.search(norm):
            return {"kind": "bash_read", "key": norm, "command": bash_cmd}
        if BASH_WRITE_RE.search(norm):
            return {"kind": "bash_write", "key": norm, "command": bash_cmd}
        return {"kind": "command", "key": norm, "command": bash_cmd}
    return {"kind": "other"}


def _question_hint(family: str, key: Optional[str], answer_type: Optional[str]) -> str:
    if family == "test_failures":
        return "How many tests are still failing after the latest test run?"
    if family == "config_value":
        if key:
            return f"What is the current value of `{key}` after the latest update?"
        return "What is the current value after the latest update?"
    if family == "path_or_identifier":
        if key:
            return f"What is the current value of `{key}`?"
        return "What is the current value after the latest update?"
    return "What is the current value after the latest update?"


def _classify_answer_type(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return "integer" if INT_RE.fullmatch(text) else "literal"


def _stale_reference_in_suffix(
    messages: Sequence[Mapping[str, Any]], evidence_msg: int, stale: Optional[str]
) -> bool:
    if stale is None or not stale.strip():
        return False
    pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(stale.strip()) + r"(?![A-Za-z0-9_])")
    for idx in range(evidence_msg + 1, len(messages)):
        if pattern.search(raw_message_text(messages[idx])):
            return True
    return False


def _candidate_fragment(
    tokenizer,
    records: Sequence[str],
    remove_msg: int,
    evidence_msg: int,
    *,
    cap_total: int,
    placeholder_question: str,
    prompt_suffix: str,
) -> Optional[Dict[str, Any]]:
    """构造最小完整片段 [start, end)，按预算尽量保留前后上下文。"""
    if not (0 <= remove_msg < evidence_msg < len(records)):
        return None
    if remove_msg == 0:
        return None  # 需要至少一条前置消息形成非空历史 P
    try:
        head, tail = Bcases.split_template(tokenizer, "probe")
    except Exception:
        return None
    max_history = cap_total - CANDIDATE_MARGIN
    question_text = placeholder_question.strip() + " " + prompt_suffix
    q_content = "\n" + question_text

    def build(start: int, end: int):
        p_content = "\n".join(records[start:remove_msg])
        x_content = "\n" + records[remove_msg]
        s_content = "\n" + "\n".join(records[remove_msg + 1 : end])
        content = p_content + x_content + s_content
        rendered = Bcases.render_full(tokenizer, content)
        hist_tokens = encode_len(tokenizer, rendered)
        return p_content, x_content, s_content, hist_tokens

    start = remove_msg - 1
    end = evidence_msg + 1
    p_content, x_content, s_content, hist_tokens = build(start, end)
    if hist_tokens > max_history:
        return None

    # 向后扩展后缀（保留后续消息以观察旧值引用），再向前扩展上下文
    while end < len(records):
        _, _, _, t_next = build(start, end + 1)
        if t_next > max_history:
            break
        end += 1
    while start > 0:
        _, _, _, t_next = build(start - 1, end)
        if t_next > max_history:
            break
        start -= 1
    p_content, x_content, s_content, hist_tokens = build(start, end)

    # 占位问题下的 Token 边界校验
    p_ids = encode_list(tokenizer, head + p_content)
    x_ids = encode_list(tokenizer, x_content)
    s_ids = encode_list(tokenizer, s_content)
    q_ids = encode_list(tokenizer, q_content + tail)
    old_ids = encode_list(tokenizer, head + p_content + x_content + s_content + q_content + tail)
    edited_ids = encode_list(tokenizer, head + p_content + s_content + q_content + tail)
    boundary_ok = (
        bool(p_ids)
        and old_ids == p_ids + x_ids + s_ids + q_ids
        and edited_ids == p_ids + s_ids + q_ids
        and hist_tokens > 0
    )
    return {
        "start_msg": int(start),
        "end_msg": int(end),
        "remove_msg": int(remove_msg),
        "evidence_msg": int(evidence_msg),
        "history_tokens_with_template": int(hist_tokens),
        "max_history_tokens": int(max_history),
        "length_precheck_ok": bool(hist_tokens + CANDIDATE_MARGIN <= cap_total),
        "boundary_ok": bool(boundary_ok),
        "placeholder_question": placeholder_question,
    }


def extract_candidates_for_trajectory(
    tokenizer,
    *,
    instance_id: str,
    trajectory_id: str,
    repo: str,
    row_index: int,
    messages: Sequence[Mapping[str, Any]],
    cap_total: int,
    prompt_suffix: str,
    rejections: List[Dict[str, Any]],
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """从一个任务轨迹里提取可核对的 EVICT / RETRACT 候选（提示 + 出处）。"""
    analysis = analyze_trajectory(
        messages, instance_id=instance_id, trajectory_id=trajectory_id, row_index=row_index
    )
    rejections.extend(analysis["rejections"])
    records = analysis["records"]
    events = analysis["events"]
    classified = [(ev, _event_kind(ev)) for ev in events]
    candidates: List[Dict[str, Any]] = []
    seen_pairs = set()

    def make_candidate(
        *,
        candidate_type: str,
        remove_msg: int,
        evidence_msg: int,
        kind_hint: str,
        subtype_hint: str,
        family_hint: str,
        object_info: Dict[str, Any],
        stale_hint: Optional[str],
        gold_hint: Optional[str],
        extra: Optional[Dict[str, Any]] = None,
        pair_key: str = "",
    ) -> None:
        key = (remove_msg, evidence_msg, kind_hint, family_hint, pair_key)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        answer_type_hint = _classify_answer_type(gold_hint)
        if gold_hint is None or answer_type_hint is None:
            rejections.append(
                {
                    "instance_id": instance_id,
                    "trajectory_id": trajectory_id,
                    "row_index": int(row_index),
                    "msg_index": int(evidence_msg),
                    "reason": "no_short_scalar",
                    "detail": f"{candidate_type} key={object_info.get('key', '')}",
                }
            )
            return
        if kind_hint == "EVICT" and stale_hint is not None:
            stale_hint = None
        if kind_hint == "RETRACT" and (stale_hint is None or stale_hint == gold_hint):
            rejections.append(
                {
                    "instance_id": instance_id,
                    "trajectory_id": trajectory_id,
                    "row_index": int(row_index),
                    "msg_index": int(evidence_msg),
                    "reason": "stale_equals_gold_or_missing",
                    "detail": f"{candidate_type} key={object_info.get('key', '')}",
                }
            )
            return
        question_hint = _question_hint(family_hint, object_info.get("key"), answer_type_hint)
        frag = _candidate_fragment(
            tokenizer,
            records,
            remove_msg,
            evidence_msg,
            cap_total=cap_total,
            placeholder_question=question_hint,
            prompt_suffix=prompt_suffix,
        )
        if frag is None:
            rejections.append(
                {
                    "instance_id": instance_id,
                    "trajectory_id": trajectory_id,
                    "row_index": int(row_index),
                    "msg_index": int(evidence_msg),
                    "reason": "length_precheck_failed",
                    "detail": f"{candidate_type} remove={remove_msg} evidence={evidence_msg}",
                }
            )
            return
        if not frag["boundary_ok"]:
            rejections.append(
                {
                    "instance_id": instance_id,
                    "trajectory_id": trajectory_id,
                    "row_index": int(row_index),
                    "msg_index": int(evidence_msg),
                    "reason": "token_boundary_invalid",
                    "detail": f"{candidate_type} remove={remove_msg} evidence={evidence_msg}",
                }
            )
            return
        stale_ref = _stale_reference_in_suffix(messages, evidence_msg, stale_hint)
        if kind_hint == "EVICT":
            subtype_hint = "redundant"
        elif stale_ref:
            subtype_hint = "coupled"
        else:
            subtype_hint = "clean"
        candidate_id = "cand-" + hashlib.sha256(
            f"{instance_id}|{trajectory_id}|{frag['start_msg']}|{frag['end_msg']}|"
            f"{remove_msg}|{evidence_msg}|{question_hint}|{gold_hint}".encode("utf-8")
        ).hexdigest()[:16]
        row = {
            "candidate_id": candidate_id,
            "instance_id": instance_id,
            "repo": repo,
            "trajectory_id": trajectory_id,
            "row_index": int(row_index),
            "hash_order": hash_order_key(seed, instance_id),
            "candidate_type": candidate_type,
            "kind_hint": kind_hint,
            "subtype_hint": subtype_hint,
            "family_hint": family_hint,
            "answer_type_hint": answer_type_hint,
            "object": object_info,
            "start_msg": frag["start_msg"],
            "end_msg": frag["end_msg"],
            "remove_msg": frag["remove_msg"],
            "evidence_msg": frag["evidence_msg"],
            "stale_hint": stale_hint,
            "gold_hint": gold_hint,
            "question_hint": question_hint,
            "stale_reference_in_suffix": bool(stale_ref),
            "length_precheck": {
                "history_tokens_with_template": frag["history_tokens_with_template"],
                "max_history_tokens": frag["max_history_tokens"],
                "cap_total": cap_total,
                "margin": CANDIDATE_MARGIN,
                "ok": frag["length_precheck_ok"],
                "token_boundary_ok": frag["boundary_ok"],
            },
            "source": {
                "dataset": DATASET_REPO,
                "revision": DATASET_REVISION,
                "sha256": DATASET_SHA256,
                "row_index": int(row_index),
                "trajectory_id": trajectory_id,
                "instance_id": instance_id,
            },
            "review": {
                "needs_manual_verification": True,
                "reason": "",
                "notes": [],
            },
            "extra": extra or {},
        }
        candidates.append(row)

    # 1) 测试命令重复（同一命令两次可比结果）
    test_groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for ev, cls in classified:
        if cls["kind"] == "test":
            test_groups.setdefault(cls["key"], []).append((ev, cls))
    for key, items in test_groups.items():
        items.sort(key=lambda pair: (pair[0]["call_msg"], pair[0]["result_msg"]))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                ev1, _ = items[i]
                ev2, _ = items[j]
                if ev2["result_msg"] <= ev1["result_msg"]:
                    continue
                if looks_truncated(ev2["result_text"]):
                    rejections.append(
                        {
                            "instance_id": instance_id,
                            "trajectory_id": trajectory_id,
                            "row_index": int(row_index),
                            "msg_index": int(ev2["result_msg"]),
                            "reason": "evidence_truncated",
                            "detail": f"test_repeat {key[:80]}",
                        }
                    )
                    continue
                s1 = parse_test_summary(ev1["result_text"])
                s2 = parse_test_summary(ev2["result_text"])
                intermediate = [
                    (ev["call_msg"], ev["tool_name"], _event_kind(ev).get("kind"), _event_kind(ev).get("path") or _event_kind(ev).get("key"))
                    for ev in events
                    if ev1["result_msg"] < ev["call_msg"] < ev2["result_msg"]
                ]
                comparable = {
                    "same_command": True,
                    "command_normalized": key,
                    "summary_earlier": s1,
                    "summary_later": s2,
                    "intermediate_events": intermediate[:20],
                }
                if s1 is None or s2 is None:
                    rejections.append(
                        {
                            "instance_id": instance_id,
                            "trajectory_id": trajectory_id,
                            "row_index": int(row_index),
                            "msg_index": int(ev2["result_msg"]),
                            "reason": "test_summary_unparsed",
                            "detail": f"test_repeat remove={ev1['result_msg']} evidence={ev2['result_msg']}",
                        }
                    )
                    continue
                if s1["failed_total"] != s2["failed_total"]:
                    make_candidate(
                        candidate_type="test_repeat",
                        remove_msg=ev1["result_msg"],
                        evidence_msg=ev2["result_msg"],
                        kind_hint="RETRACT",
                        subtype_hint="clean",
                        family_hint="test_failures",
                        object_info={"kind": "test_command", "key": key},
                        stale_hint=str(s1["failed_total"]),
                        gold_hint=str(s2["failed_total"]),
                        extra={"comparability": comparable},
                        pair_key=f"test:{ev1['result_msg']}->{ev2['result_msg']}",
                    )
                else:
                    make_candidate(
                        candidate_type="test_repeat",
                        remove_msg=ev1["result_msg"],
                        evidence_msg=ev2["result_msg"],
                        kind_hint="EVICT",
                        subtype_hint="redundant",
                        family_hint="test_failures",
                        object_info={"kind": "test_command", "key": key},
                        stale_hint=None,
                        gold_hint=str(s2["failed_total"]),
                        extra={"comparability": comparable},
                        pair_key=f"test:{ev1['result_msg']}->{ev2['result_msg']}",
                    )

    # 2) 文件读取重复 / 写后重读（配置标量变化）
    read_groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for ev, cls in classified:
        if cls["kind"] == "file_read":
            read_groups.setdefault(cls["path"], []).append((ev, cls))
    for path, items in read_groups.items():
        items.sort(key=lambda pair: (pair[0]["call_msg"], pair[0]["result_msg"]))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                ev1, _ = items[i]
                ev2, _ = items[j]
                if ev2["result_msg"] <= ev1["result_msg"]:
                    continue
                if looks_truncated(ev1["result_text"]) or looks_truncated(ev2["result_text"]):
                    rejections.append(
                        {
                            "instance_id": instance_id,
                            "trajectory_id": trajectory_id,
                            "row_index": int(row_index),
                            "msg_index": int(ev2["result_msg"]),
                            "reason": "evidence_truncated",
                            "detail": f"repeat_read {path}",
                        }
                    )
                    continue
                text1, text2 = ev1["result_text"].strip(), ev2["result_text"].strip()
                writes_between = [
                    ev
                    for ev, cls in classified
                    if cls["kind"] == "file_write"
                    and cls["path"] == path
                    and ev1["result_msg"] < ev["call_msg"] < ev2["result_msg"]
                ]
                comparable = {
                    "same_object": True,
                    "object_path": path,
                    "identical_output": text1 == text2,
                    "writes_between": [
                        {"call_msg": w["call_msg"], "result_msg": w["result_msg"], "tool": w["tool_name"]}
                        for w in writes_between
                    ],
                }
                if text1 == text2:
                    # EVICT：重复读取内容相同；需要可提取的短标量作为问题答案
                    kvs = extract_kv_scalars(text2)
                    if not kvs:
                        rejections.append(
                            {
                                "instance_id": instance_id,
                                "trajectory_id": trajectory_id,
                                "row_index": int(row_index),
                                "msg_index": int(ev2["result_msg"]),
                                "reason": "no_short_scalar",
                                "detail": f"repeat_read {path}",
                            }
                        )
                        continue
                    chosen = kvs[0]
                    make_candidate(
                        candidate_type="repeat_read",
                        remove_msg=ev1["result_msg"],
                        evidence_msg=ev2["result_msg"],
                        kind_hint="EVICT",
                        subtype_hint="redundant",
                        family_hint="config_value",
                        object_info={"kind": "file", "key": chosen["key"], "path": path},
                        stale_hint=None,
                        gold_hint=chosen["value"],
                        extra={"comparability": comparable, "kv_candidates": kvs[:8]},
                        pair_key=f"read:{path}:{ev1['result_msg']}->{ev2['result_msg']}",
                    )
                else:
                    diffs = scalar_diff(text1, text2)
                    if diffs:
                        diff = diffs[0]
                        make_candidate(
                            candidate_type="file_reread",
                            remove_msg=ev1["result_msg"],
                            evidence_msg=ev2["result_msg"],
                            kind_hint="RETRACT",
                            subtype_hint="clean",
                            family_hint="config_value",
                            object_info={"kind": "file", "key": diff["key"], "path": path},
                            stale_hint=diff["stale"],
                            gold_hint=diff["gold"],
                            extra={"comparability": comparable, "kv_diffs": diffs[:8]},
                            pair_key=f"reread:{path}:{ev1['result_msg']}->{ev2['result_msg']}",
                        )
                    else:
                        rejections.append(
                            {
                                "instance_id": instance_id,
                                "trajectory_id": trajectory_id,
                                "row_index": int(row_index),
                                "msg_index": int(ev2["result_msg"]),
                                "reason": "no_scalar_diff",
                                "detail": f"file_reread {path} changed but no short scalar key diff",
                            }
                        )

    # 3) 配置编辑候选：写前读取 + 写后读取（路径相同）以补充信息
    write_events = [(ev, cls) for ev, cls in classified if cls["kind"] == "file_write"]
    for write_ev, write_cls in write_events:
        path = write_cls["path"]
        reads_before = [
            ev
            for ev, cls in classified
            if cls["kind"] == "file_read" and cls["path"] == path and ev["result_msg"] < write_ev["call_msg"]
        ]
        reads_after = [
            ev
            for ev, cls in classified
            if cls["kind"] == "file_read" and cls["path"] == path and ev["call_msg"] > write_ev["call_msg"]
        ]
        if not reads_before or not reads_after:
            continue
        before, after = reads_before[-1], reads_after[0]
        if looks_truncated(before["result_text"]) or looks_truncated(after["result_text"]):
            continue
        diffs = scalar_diff(before["result_text"], after["result_text"])
        if not diffs:
            continue
        diff = diffs[0]
        make_candidate(
            candidate_type="config_edit",
            remove_msg=before["result_msg"],
            evidence_msg=after["result_msg"],
            kind_hint="RETRACT",
            subtype_hint="clean",
            family_hint="config_value",
            object_info={"kind": "file", "key": diff["key"], "path": path},
            stale_hint=diff["stale"],
            gold_hint=diff["gold"],
            extra={
                "comparability": {
                    "same_object": True,
                    "object_path": path,
                    "write_msg": write_ev["call_msg"],
                    "write_tool": write_ev["tool_name"],
                    "write_result_msg": write_ev["result_msg"],
                    "kv_diffs": diffs[:8],
                }
            },
            pair_key=f"edit:{path}:{before['result_msg']}->{after['result_msg']}",
        )

    # 4) 重复 bash 读取命令（cat/head/tail/grep 等）
    bash_groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for ev, cls in classified:
        if cls["kind"] in ("bash_read", "command"):
            bash_groups.setdefault(cls["key"], []).append((ev, cls))
    for key, items in bash_groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda pair: (pair[0]["call_msg"], pair[0]["result_msg"]))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                ev1, _ = items[i]
                ev2, _ = items[j]
                if ev2["result_msg"] <= ev1["result_msg"]:
                    continue
                if looks_truncated(ev1["result_text"]) or looks_truncated(ev2["result_text"]):
                    continue
                text1, text2 = ev1["result_text"].strip(), ev2["result_text"].strip()
                if text1 == text2:
                    kvs = extract_kv_scalars(text2)
                    if not kvs:
                        continue
                    chosen = kvs[0]
                    make_candidate(
                        candidate_type="command_repeat",
                        remove_msg=ev1["result_msg"],
                        evidence_msg=ev2["result_msg"],
                        kind_hint="EVICT",
                        subtype_hint="redundant",
                        family_hint="config_value",
                        object_info={"kind": "command", "key": key},
                        stale_hint=None,
                        gold_hint=chosen["value"],
                        extra={
                            "comparability": {"same_command": True, "identical_output": True},
                            "kv_candidates": kvs[:8],
                        },
                        pair_key=f"cmd:{key[:60]}:{ev1['result_msg']}->{ev2['result_msg']}",
                    )
                else:
                    diffs = scalar_diff(text1, text2)
                    if not diffs:
                        continue
                    diff = diffs[0]
                    make_candidate(
                        candidate_type="command_reread",
                        remove_msg=ev1["result_msg"],
                        evidence_msg=ev2["result_msg"],
                        kind_hint="RETRACT",
                        subtype_hint="clean",
                        family_hint="config_value",
                        object_info={"kind": "command", "key": diff["key"]},
                        stale_hint=diff["stale"],
                        gold_hint=diff["gold"],
                        extra={
                            "comparability": {
                                "same_command": True,
                                "kv_diffs": diffs[:8],
                            }
                        },
                        pair_key=f"cmdreread:{key[:60]}:{ev1['result_msg']}->{ev2['result_msg']}",
                    )
    return candidates


def _candidate_priority(candidate: Mapping[str, Any]) -> Tuple:
    family = candidate.get("family_hint")
    kind = candidate.get("kind_hint")
    prio = 5
    if family == "test_failures" and kind in ("RETRACT", "EVICT"):
        prio = 0
    elif family == "config_value":
        prio = 1
    elif kind == "RETRACT":
        prio = 2
    tokens = candidate["length_precheck"]["history_tokens_with_template"]
    return (
        prio,
        tokens,
        candidate["trajectory_id"],
        candidate["remove_msg"],
        candidate["evidence_msg"],
        candidate["candidate_id"],
    )


def _candidate_context(tokenizer, messages, records, start: int, end: int) -> Dict[str, Any]:
    return {
        "start_msg": int(start),
        "end_msg": int(end),
        "messages": [messages[i] for i in range(start, end)],
        "records": [records[i] for i in range(start, end)],
    }


# --------------------------------------------------------------------------- 预检：提示校准与长度预算
def _make_calibration_case(tokenizer, task: Mapping[str, Any], prompt_suffix: str):
    head, tail = Bcases.split_template(tokenizer, "probe")
    p_text = str(task["context"])
    question_text = str(task["question"]).strip() + " " + prompt_suffix
    q_content = "\n" + question_text
    p_ids = encode_list(tokenizer, head + p_text)
    q_ids = encode_list(tokenizer, q_content + tail)
    full_old = encode_list(tokenizer, head + p_text + q_content + tail)
    if full_old != p_ids + q_ids:
        raise TracesError(f"校准题 {task['name']} 的 P/Q Token 边界不一致")
    return {
        "task_id": str(task["name"]),
        "case_id": f"calibration-{task['name']}",
        "split": "explore",
        "kind": "EVICT",
        "prefix_ids": torch.tensor(p_ids, dtype=torch.long),
        "removed_ids": torch.empty(0, dtype=torch.long),
        "suffix_ids": torch.empty(0, dtype=torch.long),
        "query_ids": torch.tensor(q_ids, dtype=torch.long),
        "gold": str(task["gold"]),
        "stale": None,
        "source": {"evidence": "suffix", "calibration": True},
        "delta": 0,
        "d": 0,
        "position": "mid",
        "answer_type": str(task["answer_type"]),
    }


def calibrate_prompt_format(model, tokenizer, rope, info, *, max_new_tokens: int) -> Dict[str, Any]:
    """用 3 条合成题校准统一提示后缀（先试 v1，不合格统一改 v2）。"""
    variants = []
    for name, suffix in (("answer_only", PROMPT_SUFFIX_V1), ("one_line_value", PROMPT_SUFFIX_V2)):
        rows = []
        pass_count = 0
        for task in CALIBRATION_TASKS:
            case = _make_calibration_case(tokenizer, task, suffix)
            out = G.generate_case(
                model, tokenizer, case, rope, info, max_new_tokens=max_new_tokens
            )
            text = out["groups"]["A"]["text"]
            stop_reason = out["groups"]["A"]["stop_reason"]
            scored = S.score_answer(text, task["gold"], task["answer_type"], stop_reason)
            ok = bool(scored["correct"] and not scored["format_failure"])
            pass_count += int(ok)
            rows.append(
                {
                    "task": task["name"],
                    "answer_type": task["answer_type"],
                    "gold": task["gold"],
                    "raw_text": text,
                    "normalized": scored["normalized"],
                    "correct": bool(scored["correct"]),
                    "format_failure": bool(scored["format_failure"]),
                    "format_reason": scored["format_reason"],
                    "stop_reason": stop_reason,
                    "pass": ok,
                }
            )
        variants.append(
            {
                "name": name,
                "suffix": suffix,
                "tasks": rows,
                "pass_count": pass_count,
                "total": len(rows),
            }
        )
        if name == "answer_only" and pass_count == len(rows):
            return {
                "variants": variants,
                "frozen_variant": name,
                "frozen_suffix": suffix,
                "pass_count": pass_count,
                "total": len(rows),
                "coverage_risk": False,
                "note": "只回答值的提示后缀在 3 条合成题全部通过；已冻结。",
            }
    v2 = variants[-1]
    return {
        "variants": variants,
        "frozen_variant": v2["name"],
        "frozen_suffix": v2["suffix"],
        "pass_count": v2["pass_count"],
        "total": v2["total"],
        "coverage_risk": v2["pass_count"] < v2["total"],
        "note": "只回答值不合格，统一改为一行原值提示后缀；不针对具体任务改提示或放宽评分。",
    }


def length_budget(pre: Mapping[str, Any]) -> Dict[str, Any]:
    checks = pre["checks"]
    timing = checks.get("timing", {})
    if "c_total_length_cap" not in timing:
        raise TracesError("A checks.json 缺少 timing.c_total_length_cap（需先通过 A 阶段）")
    a_l = int(timing["c_total_length_cap"])
    cap = min(a_l, CAP_TOTAL)
    return {
        "a_c_total_length_cap": a_l,
        "cap_total": cap,
        "question_margin": QUESTION_MARGIN,
        "generation_reserve": GENERATION_RESERVE,
        "candidate_margin": CANDIDATE_MARGIN,
        "max_history_tokens": cap - CANDIDATE_MARGIN,
        "note": "首轮取 cap=min(A 实测总长度上限, 4096)，含模板、问题与生成预留。",
    }


# --------------------------------------------------------------------------- traces candidates
def run_candidates(
    run_dir: str,
    research_root: str,
    *,
    input_path: str,
    seed: int = DEFAULT_SEED,
    tasks: int = DEFAULT_CANDIDATE_TASKS,
    preflight: Optional[Mapping[str, Any]] = None,
    calibrator=None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> int:
    """C1 预检 + 候选抽取，输出 c/precheck.json、c/candidates.jsonl、c/rejections.csv。"""
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    c_dir = run / "c"
    _refuse_existing(
        c_dir,
        ["precheck.json", "candidates.jsonl", "rejections.csv", "candidates-context.jsonl"],
    )
    if preflight is None:
        pre, _noise = load_preflight(run, root)
    else:
        pre = preflight["pre"]
    parquet = Path(input_path)
    meta = dataset_metadata(parquet)
    if meta["sha256"] != DATASET_SHA256:
        raise TracesError(
            f"数据集 SHA-256 与固定版本不一致：{meta['sha256']} != {DATASET_SHA256}"
        )
    budget = length_budget(pre)

    # 模型与分词器（预检提示格式需要真实前向）
    if calibrator is None:
        model, tok = R.load(pre["config_path"])
        cfg = pre["config"]
        info = R.describe(model, tok, cfg)
        rope = R.rope_spec(model)
        format_result = calibrate_prompt_format(
            model, tok, rope, info, max_new_tokens=max_new_tokens
        )
    else:
        tok = calibrator["tokenizer"]
        model = None
        format_result = calibrator["format"]
    frozen_suffix = format_result["frozen_suffix"]
    if not isinstance(frozen_suffix, str) or not frozen_suffix:
        raise TracesError("提示后缀校准结果为空")

    # 元数据索引：按哈希顺序遍历
    index = dataset_index(parquet, seed=seed)
    ordered_ids = [entry["instance_id"] for entry in index]

    rejections: List[Dict[str, Any]] = []
    per_task_candidates: Dict[str, List[Dict[str, Any]]] = {}
    scanned_until = 0
    chunk = max(tasks * 4, tasks)
    while True:
        target_ids = ordered_ids[: min(len(ordered_ids), scanned_until + chunk)]
        target_set = set(target_ids)
        if scanned_until == 0:
            scan_set = target_set
            for row in iter_parquet_rows(
                parquet,
                ("instance_id", "trajectory_id", "repo", "trajectory"),
                batch_size=32,
                filter_fn=lambda r, s=scan_set: str(r.get("instance_id")) in s,
            ):
                iid = str(row.get("instance_id"))
                messages = row.get("trajectory") or []
                if not isinstance(messages, list) or not messages:
                    rejections.append(
                        {
                            "instance_id": iid,
                            "trajectory_id": str(row.get("trajectory_id")),
                            "row_index": int(row["_row_index"]),
                            "msg_index": -1,
                            "reason": "empty_trajectory",
                            "detail": str(type(messages)),
                        }
                    )
                    continue
                cands = extract_candidates_for_trajectory(
                    tok,
                    instance_id=iid,
                    trajectory_id=str(row.get("trajectory_id")),
                    repo=str(row.get("repo")),
                    row_index=int(row["_row_index"]),
                    messages=messages,
                    cap_total=budget["cap_total"],
                    prompt_suffix=frozen_suffix,
                    rejections=rejections,
                    seed=seed,
                )
                if cands:
                    per_task_candidates.setdefault(iid, []).extend(cands)
        else:
            # 首批不足时才按哈希顺序继续取下一批
            extra_set = set(target_ids) - set(ordered_ids[:scanned_until])
            for row in iter_parquet_rows(
                parquet,
                ("instance_id", "trajectory_id", "repo", "trajectory"),
                batch_size=32,
                filter_fn=lambda r, s=extra_set: str(r.get("instance_id")) in s,
            ):
                iid = str(row.get("instance_id"))
                if iid in per_task_candidates:
                    continue
                messages = row.get("trajectory") or []
                if not isinstance(messages, list) or not messages:
                    continue
                cands = extract_candidates_for_trajectory(
                    tok,
                    instance_id=iid,
                    trajectory_id=str(row.get("trajectory_id")),
                    repo=str(row.get("repo")),
                    row_index=int(row["_row_index"]),
                    messages=messages,
                    cap_total=budget["cap_total"],
                    prompt_suffix=frozen_suffix,
                    rejections=rejections,
                    seed=seed,
                )
                if cands:
                    per_task_candidates.setdefault(iid, []).extend(cands)
        scanned_until = len(target_ids)
        if len(per_task_candidates) >= tasks or scanned_until >= len(ordered_ids):
            break
        chunk = max(chunk, tasks * 2)

    # 每任务选一个最佳候选，按哈希顺序取前 tasks 个不同任务
    chosen_by_task: Dict[str, Dict[str, Any]] = {}
    for iid, cands in per_task_candidates.items():
        cands_sorted = sorted(cands, key=_candidate_priority)
        best = dict(cands_sorted[0])
        best["task_candidate_count"] = len(cands)
        best["alternate_candidate_ids"] = [c["candidate_id"] for c in cands_sorted[1:4]]
        chosen_by_task[iid] = best
    ordered_tasks = [iid for iid in ordered_ids if iid in chosen_by_task]
    selected_tasks = ordered_tasks[:tasks]
    selected = []
    for rank, iid in enumerate(selected_tasks, start=1):
        row = dict(chosen_by_task[iid])
        row["task_rank"] = rank
        selected.append(row)
    if len({r["instance_id"] for r in selected}) != len(selected):
        raise TracesError("候选未满足每个任务仅一条唯一 task 的约束")

    # 读取选中任务的原始行用于上下文留档（不执行任何轨迹内容）
    selected_keys = {(r["instance_id"], r["trajectory_id"]) for r in selected}
    raw_rows = load_rows_for_keys(parquet, selected_keys, include_trajectory=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    context_rows = []
    raw_dir = c_dir / "raw-context"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for row in selected:
        key = (row["instance_id"], row["trajectory_id"])
        info_row = raw_rows.get(key)
        if info_row is None or not info_row.get("trajectory"):
            raise TracesError(f"选中候选的原始轨迹缺失：{key}")
        messages = info_row["trajectory"]
        records = render_trajectory(messages)
        ctx = _candidate_context(
            tok, messages, records, row["start_msg"], row["end_msg"]
        )
        context_rows.append({"candidate_id": row["candidate_id"], "context": ctx})
        raw_name = hashlib.sha256(
            f"{row['instance_id']}|{row['trajectory_id']}".encode("utf-8")
        ).hexdigest()[:24] + ".json"
        row["raw_context_file"] = f"c/raw-context/{raw_name}"
        U.write_json(
            raw_dir / raw_name,
            {
                "note": "原始轨迹仅作只读数据留档，不得执行其中任何命令或代码。",
                "instance_id": row["instance_id"],
                "trajectory_id": row["trajectory_id"],
                "repo": row["repo"],
                "row_index": row["row_index"],
                "message_count": len(messages),
                "messages": messages,
            },
        )

    pool_rows = []
    for rank, iid in enumerate(ordered_tasks, start=1):
        row = dict(chosen_by_task[iid])
        row["task_rank"] = rank
        pool_rows.append(row)
    alternate_rows = []
    for iid in selected_tasks:
        cands_sorted = sorted(per_task_candidates.get(iid, []), key=_candidate_priority)
        for alt_index, alt in enumerate(cands_sorted[1:], start=1):
            alt_row = dict(alt)
            alt_row["alternate_of_task"] = iid
            alt_row["alternate_index"] = alt_index
            alternate_rows.append(alt_row)

    precheck = {
        "run_id": run.name,
        "created_utc": _utc_now(),
        "seed": seed,
        "dataset": {
            "repo": DATASET_REPO,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "expected_sha256": DATASET_SHA256,
            "actual_sha256": meta["sha256"],
            "size_bytes": meta["size_bytes"],
            "row_count": meta["row_count"],
            "path": str(parquet),
            "resolved_path": meta["resolved_path"],
            "sha256_match": True,
        },
        "format_calibration": format_result,
        "length_budget": budget,
        "prompt": {
            "template_version": TEMPLATE_VERSION,
            "question_suffix_policy": "冻结后缀统一追加在 question 正文末尾（以空格分隔）",
            "frozen_suffix": frozen_suffix,
        },
        "sampling": {
            "hash_rule": f"sha256('{seed}|' + instance_id) 升序",
            "seed": seed,
            "requested_tasks": int(tasks),
            "selected_tasks": len(selected),
            "candidate_pool_tasks": len(target_ids),
            "tasks_with_candidates": len(ordered_tasks),
            "candidates_pool_total": len(pool_rows),
            "alternates_for_selected_tasks": len(alternate_rows),
            "note": "按任务哈希顺序抽取；每任务先选一个最佳候选，正式冻结前需逐例人工核对。",
        },
        "source_sha256": source_hashes(root),
    }
    U.write_json(c_dir / "precheck.json", precheck)
    with open(c_dir / "candidates.jsonl", "w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(c_dir / "candidates-context.jsonl", "w", encoding="utf-8") as f:
        for row in context_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(c_dir / "candidates-pool.jsonl", "w", encoding="utf-8") as f:
        for row in pool_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(c_dir / "candidates-alternates.jsonl", "w", encoding="utf-8") as f:
        for row in alternate_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    U.write_csv(c_dir / "rejections.csv", rejections, REJECTION_COLUMNS)

    reason_counts: Dict[str, int] = {}
    for rej in rejections:
        reason_counts[rej["reason"]] = reason_counts.get(rej["reason"], 0) + 1
    summary = {
        "run_id": run.name,
        "created_utc": _utc_now(),
        "candidates": len(selected),
        "distinct_tasks": len({r["instance_id"] for r in selected}),
        "by_kind_hint": {},
        "by_subtype_hint": {},
        "by_family_hint": {},
        "by_candidate_type": {},
        "rejections": len(rejections),
        "rejection_reasons": reason_counts,
        "format_pass": {
            "frozen_variant": format_result["frozen_variant"],
            "frozen_suffix": format_result["frozen_suffix"],
            "pass_count": format_result["pass_count"],
            "total": format_result["total"],
        },
    }
    for row in selected:
        for key, field in (
            ("by_kind_hint", "kind_hint"),
            ("by_subtype_hint", "subtype_hint"),
            ("by_family_hint", "family_hint"),
            ("by_candidate_type", "candidate_type"),
        ):
            val = str(row.get(field))
            summary[key][val] = summary[key].get(val, 0) + 1
    U.write_json(c_dir / "candidates-summary.json", summary)
    print(
        f"CANDIDATES: selected={len(selected)} distinct_tasks={summary['distinct_tasks']} "
        f"rejections={len(rejections)} suffix={format_result['frozen_suffix']!r} "
        f"format_pass={format_result['pass_count']}/{format_result['total']}"
    )
    return 0


# --------------------------------------------------------------------------- 片段构造与标签校验
def build_case_from_label(
    tokenizer,
    *,
    label: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
    prompt_suffix: str,
    dataset_info: Mapping[str, Any],
    seed: int = DEFAULT_SEED,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """按标注构造 B 格式样本；返回 (case, None) 或 (None, 排除原因)。"""
    dataset_info = dict(dataset_info)
    required = (
        "instance_id",
        "trajectory_id",
        "kind",
        "subtype",
        "start_msg",
        "end_msg",
        "remove_msg",
        "evidence_msg",
        "question",
        "gold",
        "stale",
        "answer_type",
        "family",
        "evidence_form",
        "reason",
        "semantic_review",
    )
    for key in required:
        if key not in label:
            raise TracesError(f"标注缺少必需字段 {key}")
    for key in ("start_msg", "end_msg", "remove_msg", "evidence_msg"):
        if isinstance(label[key], bool) or not isinstance(label[key], int):
            raise TracesError(f"标注字段 {key} 必须是整数")
    kind = label["kind"]
    subtype = label["subtype"]
    if kind not in C_KINDS:
        raise TracesError(f"未知 kind：{kind!r}")
    if kind == "EVICT" and subtype != "redundant":
        raise TracesError(f"EVICT 的 subtype 必须是 redundant：{subtype!r}")
    if kind == "RETRACT" and subtype not in ("clean", "coupled"):
        raise TracesError(f"RETRACT 的 subtype 必须是 clean/coupled：{subtype!r}")
    if label["answer_type"] not in ANSWER_TYPES:
        raise TracesError(f"未知 answer_type：{label['answer_type']!r}")
    if label["family"] not in C_FAMILIES:
        raise TracesError(f"未知 family：{label['family']!r}")
    if label["evidence_form"] not in EVIDENCE_FORMS:
        raise TracesError(f"未知 evidence_form：{label['evidence_form']!r}")
    answer_type = label["answer_type"]
    if not isinstance(label["gold"], str):
        raise TracesError("gold 必须是字符串")
    if kind == "EVICT":
        if label["stale"] is not None:
            raise TracesError("EVICT 的 stale 必须为 null")
    else:
        if not isinstance(label["stale"], str) or not label["stale"].strip():
            raise TracesError("RETRACT 需要非空 stale")
    gold_norm_label = S.normalize_label_value(label["gold"], answer_type)
    if gold_norm_label is None:
        return None, "invalid_gold_value"
    if kind == "RETRACT":
        stale_norm_label = S.normalize_label_value(label["stale"], answer_type)
        if stale_norm_label is None:
            return None, "invalid_stale_value"
        if stale_norm_label == gold_norm_label:
            return None, "same_normalized_value"
    else:
        stale_norm_label = None
    gold = gold_norm_label
    stale = stale_norm_label
    question_body = str(label["question"]).strip()
    if not question_body:
        return None, "empty_question"
    if prompt_suffix and prompt_suffix in question_body:
        return None, "question_already_contains_prompt_suffix"

    start, end, remove, evidence = (
        label["start_msg"],
        label["end_msg"],
        label["remove_msg"],
        label["evidence_msg"],
    )
    if not (0 <= start <= remove < evidence < end):
        return None, f"invalid_message_range:start={start},remove={remove},evidence={evidence},end={end}"
    if end > len(messages):
        return None, f"end_msg_out_of_range:{end}>{len(messages)}"
    if start == remove:
        return None, "P_has_no_message"
    if not isinstance(messages[remove], dict) or messages[remove].get("role") != "tool":
        return None, "remove_msg_not_tool_result"
    if not isinstance(messages[evidence], dict) or messages[evidence].get("role") != "tool":
        return None, "evidence_msg_not_tool_result"
    analysis = analyze_trajectory(messages)
    paired_result_msgs = {ev["result_msg"] for ev in analysis["events"]}
    if remove not in paired_result_msgs:
        return None, "remove_tool_result_unpaired"
    if evidence not in paired_result_msgs:
        return None, "evidence_tool_result_unpaired"

    records = analysis["records"]
    p_content = "\n".join(records[start:remove])
    x_content = "\n" + records[remove]
    s_content = "\n" + "\n".join(records[remove + 1 : end])
    question_full = question_body + " " + prompt_suffix if prompt_suffix else question_body
    q_content = "\n" + question_full
    try:
        head, tail = Bcases.split_template(tokenizer, "probe")
    except Exception as exc:
        return None, f"template_error:{exc}"
    p_ids = encode_list(tokenizer, head + p_content)
    x_ids = encode_list(tokenizer, x_content)
    s_ids = encode_list(tokenizer, s_content)
    q_ids = encode_list(tokenizer, q_content + tail)
    old_ids = encode_list(tokenizer, head + p_content + x_content + s_content + q_content + tail)
    edited_ids = encode_list(tokenizer, head + p_content + s_content + q_content + tail)
    if not p_ids:
        return None, "P_tokens_empty"
    if not x_ids:
        return None, "X_tokens_empty"
    if not s_ids:
        return None, "S_tokens_empty"
    if not q_ids:
        return None, "Q_tokens_empty"
    if old_ids != p_ids + x_ids + s_ids + q_ids:
        return None, "old_token_boundary_mismatch"
    if edited_ids != p_ids + s_ids + q_ids:
        return None, "edited_token_boundary_mismatch"

    # 事实存在性与干净/耦合约束（原始消息文本级，大小写敏感，整词边界避免数字误报）
    x_text = raw_message_text(messages[remove])
    s_text_all = "\n".join(raw_message_text(messages[i]) for i in range(remove + 1, end))
    evidence_text = raw_message_text(messages[evidence])
    p_text_all = "\n".join(raw_message_text(messages[i]) for i in range(start, remove))
    p_s_text = p_text_all + "\n" + s_text_all
    gold_norm = gold
    stale_norm = stale

    def occurs(haystack: str, needle: str) -> bool:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(needle) + r"(?![A-Za-z0-9_])")
        return bool(pat.search(haystack))

    # 人工语义核验记录（结构可审计；语义判断由标注者负责）
    sr = label["semantic_review"]
    if not isinstance(sr, dict):
        raise TracesError("semantic_review 必须是对象")
    for key in (
        "comparable",
        "removed_msg",
        "evidence_msg",
        "old_fact",
        "new_fact",
        "suffix_mentions_old",
        "old_reference_messages",
        "notes",
    ):
        if key not in sr:
            raise TracesError(f"semantic_review 缺少字段 {key}")
    if isinstance(sr["comparable"], bool) is False or sr["comparable"] is not True:
        return None, "semantic_not_comparable"
    if isinstance(sr["removed_msg"], bool) or not isinstance(sr["removed_msg"], int):
        raise TracesError("semantic_review.removed_msg 必须是整数")
    if isinstance(sr["evidence_msg"], bool) or not isinstance(sr["evidence_msg"], int):
        raise TracesError("semantic_review.evidence_msg 必须是整数")
    if sr["removed_msg"] != remove or sr["evidence_msg"] != evidence:
        return None, "semantic_review_message_mismatch"
    for key in ("old_fact", "new_fact", "notes"):
        if not isinstance(sr[key], str) or not sr[key].strip():
            return None, f"semantic_review_missing_{key}"
    if not isinstance(sr["suffix_mentions_old"], bool):
        raise TracesError("semantic_review.suffix_mentions_old 必须是布尔值")
    refs = sr["old_reference_messages"]
    if not isinstance(refs, list):
        raise TracesError("semantic_review.old_reference_messages 必须是列表")
    for ref in refs:
        if not isinstance(ref, dict):
            raise TracesError("old_reference_messages 元素必须是对象")
        msg_idx = ref.get("msg")
        quote = ref.get("quote")
        if isinstance(msg_idx, bool) or not isinstance(msg_idx, int):
            return None, "invalid_old_reference_messages"
        if msg_idx <= remove or msg_idx >= end:
            return None, "old_reference_outside_suffix"
        if not isinstance(quote, str) or not quote.strip():
            return None, "invalid_old_reference_messages"
        if quote not in raw_message_text(messages[msg_idx]):
            return None, "old_reference_quote_not_found"

    question_text_full = question_body + " " + prompt_suffix if prompt_suffix else question_body
    if occurs(question_text_full, gold_norm):
        return None, "gold_leaks_in_question"
    if stale_norm is not None and occurs(question_text_full, stale_norm):
        return None, "stale_leaks_in_question"
    if occurs(p_text_all, gold_norm):
        return None, "gold_leaks_in_prefix"
    if stale_norm is not None and occurs(p_text_all, stale_norm):
        return None, "stale_present_in_prefix"
    if not occurs(evidence_text, gold_norm):
        return None, "gold_missing_from_evidence_message"
    if not occurs(s_text_all, gold_norm):
        return None, "gold_missing_from_suffix"
    if not occurs(p_s_text, gold_norm):
        return None, "gold_missing_from_edited_history"
    if kind == "EVICT":
        if sr["suffix_mentions_old"] or refs:
            return None, "evict_should_not_claim_old_reference"
        if not occurs(x_text, gold_norm):
            return None, "evict_gold_missing_from_removed_block"
    else:
        if not occurs(x_text, stale_norm):
            return None, "stale_missing_from_removed_block"
        stale_in_suffix = occurs(s_text_all, stale_norm)
        if subtype == "clean":
            if sr["suffix_mentions_old"] or refs:
                return None, "clean_should_not_claim_old_reference"
            if stale_in_suffix or occurs(p_s_text, stale_norm):
                return None, "clean_suffix_mentions_stale"
        else:  # coupled
            if not sr["suffix_mentions_old"]:
                return None, "coupled_missing_semantic_old_reference"
            if not refs:
                return None, "coupled_missing_old_reference_messages"
            ref_type = sr.get("old_reference_type")
            if ref_type not in ("literal", "paraphrase"):
                return None, "coupled_invalid_old_reference_type"
            if ref_type == "literal":
                if not stale_in_suffix:
                    return None, "coupled_literal_reference_not_in_suffix"
            # 语义等价的自然耦合（如转述旧失败/旧缺陷）允许没有旧值原样出现，
            # 但必须由已校验的下标+引文记录支撑，不能关闭校验。

    gold_ids = encode_list(tokenizer, gold_norm)
    if len(gold_ids) > DEFAULT_MAX_NEW_TOKENS or len(gold_ids) == 0:
        return None, f"gold_tokens_out_of_range:{len(gold_ids)}"
    stale_ids = None
    if stale_norm is not None:
        stale_ids = encode_list(tokenizer, stale_norm)
        if len(stale_ids) == 0:
            return None, "stale_tokens_empty"
        if len(stale_ids) > DEFAULT_MAX_NEW_TOKENS:
            return None, f"stale_tokens_out_of_range:{len(stale_ids)}"

    cap_total = CAP_TOTAL
    if len(p_ids) + len(x_ids) + len(s_ids) + len(q_ids) + GENERATION_RESERVE > cap_total:
        return None, (
            f"length_over_cap:total={len(p_ids)+len(x_ids)+len(s_ids)+len(q_ids)}"
            f"+{GENERATION_RESERVE}>{cap_total}"
        )

    question_hash = sha256_text(question_full)[:12]
    case_id = "c-" + hashlib.sha256(
        f"{label['instance_id']}|{label['trajectory_id']}|{start}|{end}|{remove}|{question_hash}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    old_history_len = len(p_ids) + len(x_ids) + len(s_ids)
    ratio = len(p_ids) / old_history_len if old_history_len else 0.0
    shared_first = None
    if stale_ids is not None:
        shared_first = bool(stale_ids[0] == gold_ids[0])
    delta = len(x_ids)
    d = len(s_ids)

    case = {
        "task_id": label["instance_id"],
        "case_id": case_id,
        "split": "explore",  # 冻结时按确定划分覆盖
        "kind": kind,
        "prefix_ids": p_ids,
        "removed_ids": x_ids,
        "suffix_ids": s_ids,
        "query_ids": q_ids,
        "gold": gold,
        "stale": stale,
        "delta": delta,
        "d": d,
        "position": position_bucket(ratio),
        "subtype": subtype,
        "family": label["family"],
        "evidence_form": label["evidence_form"],
        "answer_type": label["answer_type"],
        "gold_tokens": len(gold_ids),
        "shared_first_token": shared_first,
        "removed_start_ratio": float(ratio),
        "delta_bucket": bucket_of(delta),
        "d_bucket": bucket_of(d),
        "position_bucket": position_bucket(ratio),
        "question": question_full,
        "question_body": question_body,
        "start_msg": start,
        "end_msg": end,
        "remove_msg": remove,
        "evidence_msg": evidence,
        "source": {
            "template": TEMPLATE_VERSION,
            "evidence": "suffix",
            "dataset": DATASET_REPO,
            "revision": DATASET_REVISION,
            "dataset_sha256": DATASET_SHA256,
            "license": DATASET_LICENSE,
            "instance_id": label["instance_id"],
            "trajectory_id": label["trajectory_id"],
            "repo": str(label.get("repo") or dataset_info.get("repo") or ""),
            "row_index": int(dataset_info.get("row_index", -1)),
            "message_range": {"start_msg": start, "end_msg": end},
            "removed_message": remove,
            "evidence_message": evidence,
            "trimming": {
                "start_msg": start,
                "end_msg": end,
                "omitted_train_messages": start,
                "omitted_tail_messages": len(messages) - end,
            },
            "segment_token_lengths": {
                "P": len(p_ids),
                "X": len(x_ids),
                "S": len(s_ids),
                "Q": len(q_ids),
                "old_history": old_history_len,
            },
            "label": {
                "subtype": subtype,
                "family": label["family"],
                "evidence_form": label["evidence_form"],
                "answer_type": label["answer_type"],
                "gold_tokens": len(gold_ids),
                "shared_first_token": shared_first,
                "family_note": label.get("family_note", ""),
                "reason": label["reason"],
                "semantic_review": sr,
            },
            "hash_order": hash_order_key(seed, label["instance_id"]),
        },
    }
    return case, None


# --------------------------------------------------------------------------- 冻结
def _load_preflight_and_tokenizer(run: Path, root: Path, *, require_b_all: bool = True):
    pre, noise = load_preflight(run, root, require_b_all=require_b_all)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pre["config"].hf_id)
    return pre, noise, tok


def load_preflight(run: Path, root: Path, *, require_b_all: bool = True):
    pre = Bm.preflight_a(run, root)
    noise = Bm.validate_b1(run, root, pre)
    if require_b_all:
        Bm.validate_b2(run, root, pre, noise)
        _validate_b3(run, root)
    return pre, noise


def _validate_b3(run: Path, root: Path) -> Dict[str, Any]:
    d = run / "b" / "distance"
    for name in ("cases.jsonl", "groups.jsonl", "paired.csv", "states.csv", "status.json"):
        if not (d / name).exists():
            raise TracesError(f"B3 产物缺失：b/distance/{name}")
    status = U.read_json(d / "status.json")
    if status.get("status") != "pass":
        raise TracesError(f"B3 状态不是 pass：{status.get('status')}")
    if status.get("run_id") != run.name:
        raise TracesError(f"B3 属于其他运行目录：{status.get('run_id')} != {run.name}")
    counts = status.get("counts", {})
    if counts.get("actual_cases") != 100 or counts.get("actual_group_records") != 400:
        raise TracesError(f"B3 计数不符：{counts}")
    Bm._check_core_sources(root, status.get("source_sha256", {}), "B3")
    hashes = status.get("hashes", {})
    for key, rel in (
        ("cases_sha256", "cases.jsonl"),
        ("groups_sha256", "groups.jsonl"),
        ("paired_sha256", "paired.csv"),
        ("states_sha256", "states.csv"),
    ):
        expected = hashes.get(key) or status.get("inputs", {}).get(key)
        if not expected:
            raise TracesError(f"B3 status 缺少 {key}")
        actual = file_sha(d / rel)
        if actual != expected:
            raise TracesError(f"b/distance/{rel} 与记录哈希不一致")
    return status


C_LABEL_FIELDS = (
    "instance_id",
    "trajectory_id",
    "kind",
    "subtype",
    "start_msg",
    "end_msg",
    "remove_msg",
    "evidence_msg",
    "question",
    "gold",
    "stale",
    "answer_type",
    "family",
    "evidence_form",
    "reason",
    "semantic_review",
)


def _token_quad_key(case: Mapping[str, Any]) -> tuple:
    """按 Token 整数值构造不可变四元组键，兼容 Python list 与 torch.Tensor。"""
    parts = []
    for key in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
        value = case[key]
        if hasattr(value, "tolist"):
            value = value.tolist()
        parts.append(tuple(int(x) for x in value))
    return tuple(parts)


def run_freeze(
    run_dir: str,
    research_root: str,
    *,
    labels_path: str,
    seed: int = DEFAULT_SEED,
    preflight: Optional[Mapping[str, Any]] = None,
    tokenizer=None,
    non_default_reason: Optional[str] = None,
) -> int:
    """按标注生成 explore/holdout 划分、manifest 与 excluded.csv。"""
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    c_dir = run / "c"
    for name in ("precheck.json", "hypotheses.md"):
        if not (c_dir / name).exists():
            raise TracesError(f"缺少冻结前置文件：c/{name}")
    _refuse_existing(
        c_dir, ["explore.jsonl", "holdout.jsonl", "excluded.csv", "manifest.json"]
    )
    if preflight is None and tokenizer is None:
        pre, noise, tok = _load_preflight_and_tokenizer(run, root, require_b_all=True)
    else:
        if preflight is None or tokenizer is None:
            raise TracesError("注入 preflight 时需同时提供 tokenizer（仅用于隔离测试）")
        pre, noise, tok = preflight["pre"], preflight["noise"], tokenizer
    precheck_path = c_dir / "precheck.json"
    precheck = U.read_json(precheck_path)
    if precheck.get("run_id") != run.name:
        raise TracesError("c/precheck.json 的 run_id 与当前运行不一致")
    if precheck.get("dataset", {}).get("actual_sha256") != DATASET_SHA256:
        raise TracesError("c/precheck.json 数据集哈希与固定版本不一致")
    dataset_path = precheck["dataset"]["resolved_path"]
    meta = dataset_metadata(dataset_path)
    if meta["sha256"] != DATASET_SHA256:
        raise TracesError(
            f"数据集哈希与固定版本不一致：{meta['sha256']} != {DATASET_SHA256}（路径 {dataset_path}）"
        )
    frozen_suffix = precheck["format_calibration"]["frozen_suffix"]
    cap_total = int(precheck["length_budget"]["cap_total"])
    if cap_total != CAP_TOTAL:
        raise TracesInvalidError(f"invalid: precheck cap_total 与冻结实现不一致：{cap_total} != {CAP_TOTAL}")
    if precheck.get("seed") != seed:
        raise TracesInvalidError(f"invalid: precheck seed={precheck.get('seed')} 与冻结 seed={seed} 不一致")
    fb = precheck.get("length_budget", {})
    try:
        budget_ok = (
            int(fb.get("question_margin")) == QUESTION_MARGIN
            and int(fb.get("generation_reserve")) == GENERATION_RESERVE
            and int(fb.get("candidate_margin")) == CANDIDATE_MARGIN
            and int(fb.get("max_history_tokens")) == cap_total - CANDIDATE_MARGIN
            and int(fb.get("a_c_total_length_cap")) >= CAP_TOTAL
        )
    except (TypeError, ValueError):
        budget_ok = False
    if not budget_ok:
        raise TracesInvalidError(f"invalid: precheck length_budget 与冻结配置不一致：{fb}")
    if frozen_suffix not in (PROMPT_SUFFIX_V1, PROMPT_SUFFIX_V2):
        raise TracesInvalidError(f"invalid: 未识别的冻结提示后缀：{frozen_suffix!r}")
    hyp_path = c_dir / "hypotheses.md"
    hyp_text = hyp_path.read_text(encoding="utf-8")
    if not hyp_text.strip():
        raise TracesError("c/hypotheses.md 为空")
    labels_file = Path(labels_path)
    if not labels_file.exists():
        raise TracesError(f"标注文件不存在：{labels_file}")
    labels_raw = labels_file.read_text(encoding="utf-8")
    labels = []
    for lineno, line in enumerate(labels_raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            raise TracesError(f"labels 第 {lineno} 行 JSON 解析失败：{exc}") from exc
        if not isinstance(row, dict):
            raise TracesError(f"labels 第 {lineno} 行不是对象")
        for field in C_LABEL_FIELDS:
            if field not in row:
                raise TracesError(f"labels 第 {lineno} 行缺少字段 {field}")
        if not isinstance(row["instance_id"], str) or not row["instance_id"]:
            raise TracesError(f"labels 第 {lineno} 行 instance_id 不合法")
        if not isinstance(row["trajectory_id"], str) or not row["trajectory_id"]:
            raise TracesError(f"labels 第 {lineno} 行 trajectory_id 不合法")
        labels.append(row)

    # 重复 instance_id / (instance_id, trajectory_id) 直接拒绝执行
    ids = [r["instance_id"] for r in labels]
    if len(ids) != len(set(ids)):
        dup = sorted({x for x in ids if ids.count(x) > 1})
        raise TracesInvalidError(f"invalid: labels 中存在重复 instance_id：{dup}")
    keys = [(r["instance_id"], r["trajectory_id"]) for r in labels]
    if len(keys) != len(set(keys)):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        raise TracesInvalidError(f"invalid: labels 中存在重复 (instance_id, trajectory_id)：{dup}")

    # 读取来源行
    row_map = load_rows_for_keys(dataset_path, keys, include_trajectory=True)
    valid_cases: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    for label in labels:
        key = (label["instance_id"], label["trajectory_id"])
        info_row = row_map.get(key)
        if info_row is None:
            excluded.append(
                {
                    "instance_id": label["instance_id"],
                    "trajectory_id": label["trajectory_id"],
                    "case_id": "",
                    "reason": "source_row_not_found",
                    "detail": "",
                }
            )
            continue
        if info_row.get("ambiguities"):
            excluded.append(
                {
                    "instance_id": label["instance_id"],
                    "trajectory_id": label["trajectory_id"],
                    "case_id": "",
                    "reason": "source_key_ambiguous",
                    "detail": str(info_row["ambiguities"]),
                }
            )
            continue
        messages = info_row.get("trajectory") or []
        dataset_info = dict(meta)
        dataset_info["row_index"] = info_row["row_index"]
        dataset_info["repo"] = info_row.get("repo")
        case, reason = build_case_from_label(
            tok,
            label=label,
            messages=messages,
            prompt_suffix=frozen_suffix,
            dataset_info=dataset_info,
            seed=seed,
        )
        if case is None:
            excluded.append(
                {
                    "instance_id": label["instance_id"],
                    "trajectory_id": label["trajectory_id"],
                    "case_id": "",
                    "reason": reason or "invalid_label",
                    "detail": f"rows=[{label['start_msg']},{label['end_msg']}) remove={label['remove_msg']} evidence={label['evidence_msg']}",
                }
            )
            continue
        case["source"]["repo"] = str(dataset_info.get("repo") or "")
        valid_cases.append(case)

    if not valid_cases:
        raise TracesBlockedError("blocked: 没有通过校验的正式候选")
    # 重复 Token 四元组（样本重复）直接拒绝执行
    seen_quad = {}
    for case in valid_cases:
        quad = _token_quad_key(case)
        if quad in seen_quad:
            raise TracesInvalidError(
                f"invalid: 样本 Token 四元组重复：{case['case_id']} 与 {seen_quad[quad]}"
            )
        seen_quad[quad] = case["case_id"]
    if not valid_cases:
        raise TracesBlockedError("blocked: 没有通过校验的正式候选")

    # ---- 正式规模与划分门禁（仅使用过滤后的有效样本数量）----
    valid_n = len(valid_cases)
    if valid_n < MIN_VALID_TASKS:
        raise TracesBlockedError(
            f"blocked: 有效任务数 {valid_n} < {MIN_VALID_TASKS}（输入标注 {len(labels)}，有效前排除 {len(excluded)}）"
        )
    if valid_n > MAX_VALID_TASKS:
        raise TracesInvalidError(f"invalid: 有效任务数 {valid_n} > {MAX_VALID_TASKS}")
    by_class: Dict[str, List[Dict[str, Any]]] = {cls: [] for cls in CLASS_KEYS}
    for case in valid_cases:
        cls = f"{case['kind']}/{case['subtype']}"
        if cls not in by_class:
            raise TracesInvalidError(f"invalid: 未预期的样本类别 {cls}")
        by_class[cls].append(case)
    missing = [cls for cls in CLASS_KEYS if not by_class[cls]]
    if missing:
        raise TracesBlockedError(f"blocked: 缺少必需类别 {missing}")
    for cls in CLASS_KEYS:
        if len(by_class[cls]) < 2:
            raise TracesBlockedError(
                f"blocked: 类别 {cls} 仅 {len(by_class[cls])} 个有效任务，无法同时划分探索与留出"
            )
    class_counts = {cls: len(by_class[cls]) for cls in CLASS_KEYS}
    is_default = valid_n == DEFAULT_TOTAL_TASKS and all(
        class_counts[cls] == DEFAULT_TASKS_PER_CLASS for cls in CLASS_KEYS
    )
    if valid_n == DEFAULT_TOTAL_TASKS and not is_default:
        raise TracesInvalidError(
            f"invalid: 默认 30 条规模必须为 10/10/10，实际 {class_counts}"
        )
    split_rule = {
        "unit": "instance_id",
        "hash": f"sha256('{seed}|' + instance_id) 升序",
        "holdout_fraction": "ceil(20%)",
        "class_key": "kind/subtype",
        "default_scale": bool(is_default),
    }
    explore_cases: List[Dict[str, Any]] = []
    holdout_cases: List[Dict[str, Any]] = []
    counts_by_class: Dict[str, Dict[str, Any]] = {}
    for cls in CLASS_KEYS:
        items = sorted(
            by_class[cls],
            key=lambda c: (hash_order_key(seed, c["task_id"]), c["task_id"]),
        )
        n = len(items)
        if is_default:
            n_holdout = 2
        else:
            n_holdout = int(math.ceil(n * HOLDOUT_FRACTION_NUM / HOLDOUT_FRACTION_DEN))
            n_holdout = max(1, min(n - 1, n_holdout))
        if not (1 <= n_holdout < n):
            raise TracesBlockedError(
                f"blocked: 类别 {cls} 的留出入口无法同时满足探索与留出（n={n}, holdout={n_holdout}）"
            )
        ex = items[: n - n_holdout]
        ho = items[n - n_holdout :]
        for case in ex:
            case["split"] = "explore"
            explore_cases.append(case)
        for case in ho:
            case["split"] = "holdout"
            holdout_cases.append(case)
        counts_by_class[cls] = {
            "n": n,
            "explore": len(ex),
            "holdout": len(ho),
            "explore_task_ids": [c["task_id"] for c in ex],
            "holdout_task_ids": [c["task_id"] for c in ho],
        }
    explore_ids = {c["task_id"] for c in explore_cases}
    holdout_ids = {c["task_id"] for c in holdout_cases}
    if explore_ids & holdout_ids:
        raise TracesInvalidError(f"invalid: 探索与留出集合交叉：{sorted(explore_ids & holdout_ids)}")
    explore_case_ids = {c["case_id"] for c in explore_cases}
    holdout_case_ids = {c["case_id"] for c in holdout_cases}
    if explore_case_ids & holdout_case_ids:
        raise TracesInvalidError("invalid: 探索与留出 case_id 交叉")
    if len(valid_cases) != len(explore_cases) + len(holdout_cases):
        raise TracesInvalidError("invalid: 划分后样本数不守恒")
    if len({c["task_id"] for c in valid_cases}) != valid_n:
        raise TracesInvalidError("invalid: 有效样本存在重复 task_id")

    explore_cases.sort(key=lambda c: (hash_order_key(seed, c["task_id"]), c["case_id"]))
    holdout_cases.sort(key=lambda c: (hash_order_key(seed, c["task_id"]), c["case_id"]))
    n_per_class = {cls: info["n"] for cls, info in counts_by_class.items()}
    if is_default and (
        len(explore_cases) != 24
        or len(holdout_cases) != 6
        or any(counts_by_class[cls]["explore"] != 8 or counts_by_class[cls]["holdout"] != 2 for cls in CLASS_KEYS)
    ):
        raise TracesInvalidError(
            f"invalid: 默认 30 条未生成 24/6 划分：explore={len(explore_cases)}, holdout={len(holdout_cases)}"
        )
    scale = {
        "default": bool(is_default),
        "non_default": not bool(is_default),
        "target_per_class": DEFAULT_TASKS_PER_CLASS,
        "actual_per_class": n_per_class,
        "total_valid": valid_n,
        "explore": len(explore_cases),
        "holdout": len(holdout_cases),
        "reason": None
        if is_default
        else (
            non_default_reason
            if non_default_reason
            else f"非默认规模：有效任务总数 {valid_n}，各类计数 {class_counts}；补样/缺口原因见 c/selection.md 与 c/excluded.csv"
        ),
        "warnings": [],
    }
    if not is_default and valid_n < 20:
        scale["warnings"].append(f"有效任务总数 {valid_n} 低于 20")
    if not is_default and valid_n > 50:
        scale["warnings"].append(f"有效任务总数 {valid_n} 高于 50")

    def _dump_cases(path: Path, cases: Sequence[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for case in cases:
                out = Bcases.to_json_ready(
                    {**case, "prefix_ids": torch.tensor(case["prefix_ids"], dtype=torch.long),
                     "removed_ids": torch.tensor(case["removed_ids"], dtype=torch.long),
                     "suffix_ids": torch.tensor(case["suffix_ids"], dtype=torch.long),
                     "query_ids": torch.tensor(case["query_ids"], dtype=torch.long)}
                )
                # 追加 C 专属字段（保持 B 字段在先）
                for extra_key in (
                    "subtype",
                    "family",
                    "evidence_form",
                    "answer_type",
                    "gold_tokens",
                    "shared_first_token",
                    "removed_start_ratio",
                    "delta_bucket",
                    "d_bucket",
                    "position_bucket",
                    "question",
                    "question_body",
                    "start_msg",
                    "end_msg",
                    "remove_msg",
                    "evidence_msg",
                ):
                    out[extra_key] = case[extra_key]
                f.write(json.dumps(out, ensure_ascii=False) + "\n")

    explore_path = c_dir / "explore.jsonl"
    holdout_path = c_dir / "holdout.jsonl"
    excluded_path = c_dir / "excluded.csv"
    manifest_path = c_dir / "manifest.json"
    _dump_cases(explore_path, explore_cases)
    _dump_cases(holdout_path, holdout_cases)
    U.write_csv(
        excluded_path,
        excluded,
        ["instance_id", "trajectory_id", "case_id", "reason", "detail"],
    )
    manifest = {
        "run_id": run.name,
        "created_utc": _utc_now(),
        "seed": seed,
        "template": {
            "version": TEMPLATE_VERSION,
            "prompt_suffix": frozen_suffix,
            "prompt_variant": precheck["format_calibration"]["frozen_variant"],
            "question_rule": "question 正文 + 冻结后缀（空格分隔）；整串渲染后按边界切片",
        },
        "dataset": {
            "repo": DATASET_REPO,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "sha256": DATASET_SHA256,
            "size_bytes": meta["size_bytes"],
            "row_count": meta["row_count"],
            "path": meta["path"],
            "resolved_path": meta["resolved_path"],
        },
        "tau_kl_reference": float(noise["tau_kl"]),
        "tau_kl_note": "沿用 B1 冻结 τKL 仅作旧 KL 指标描述性参考，不是加性诊断的显著性阈值。",
        "hashes": {
            "precheck": {"path": "c/precheck.json", "sha256": file_sha(precheck_path)},
            "hypotheses": {"path": "c/hypotheses.md", "sha256": file_sha(hyp_path)},
            "labels": {"path": str(labels_file), "sha256": file_sha(labels_file)},
            "explore": {"path": "c/explore.jsonl", "sha256": file_sha(explore_path)},
            "holdout": {"path": "c/holdout.jsonl", "sha256": file_sha(holdout_path)},
            "excluded": {"path": "c/excluded.csv", "sha256": file_sha(excluded_path)},
            "hypotheses_text_sha256": sha256_text(hyp_text),
        },
        "source_sha256": source_hashes(root),
        "frozen_config": {
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "cap_total": CAP_TOTAL,
            "question_margin": QUESTION_MARGIN,
            "generation_reserve": GENERATION_RESERVE,
            "candidate_margin": CANDIDATE_MARGIN,
            "prompt_suffix": frozen_suffix,
            "prompt_variant": precheck["format_calibration"]["frozen_variant"],
            "tau_kl_reference": float(noise["tau_kl"]),
            "answer_rules": "仅去除首尾空白；integer 整串十进制整数按数值比较；literal 区分大小写整串匹配；空答/截断/违规多行/明确解释性回答记格式失败",
        },
        "split_rule": split_rule,
        "sampling": precheck.get("sampling", {}),
        "counts": {
            "labels_input": len(labels),
            "excluded": len(excluded),
            "valid": len(valid_cases),
            "explore": len(explore_cases),
            "holdout": len(holdout_cases),
            "by_class": counts_by_class,
            "by_kind": {
                kind: sum(1 for c in valid_cases if c["kind"] == kind) for kind in C_KINDS
            },
            "by_answer_type": {
                at: sum(1 for c in valid_cases if c["answer_type"] == at)
                for at in ANSWER_TYPES
            },
            "strata": {
                "delta_bucket": _count_field(valid_cases, "delta_bucket"),
                "d_bucket": _count_field(valid_cases, "d_bucket"),
                "position_bucket": _count_field(valid_cases, "position_bucket"),
                "family": _count_field(valid_cases, "family"),
                "evidence_form": _count_field(valid_cases, "evidence_form"),
                "shared_first_token": _count_field(valid_cases, "shared_first_token"),
            },
        },
        "scale": scale,
        "expected": {
            "explore_cases": len(explore_cases),
            "explore_group_records": 4 * len(explore_cases),
            "explore_paired_rows": len(explore_cases),
            "holdout_predictions": 0,
        },
        "case_ids": {
            "explore": [c["case_id"] for c in explore_cases],
            "holdout": [c["case_id"] for c in holdout_cases],
        },
        "task_ids": {
            "explore": sorted(explore_ids),
            "holdout": sorted(holdout_ids),
        },
    }
    U.write_json(manifest_path, manifest)
    print(
        f"FREEZE: valid={len(valid_cases)} explore={len(explore_cases)} "
        f"holdout={len(holdout_cases)} excluded={len(excluded)} default_scale={scale['default']}"
    )
    return 0


def _count_field(cases: Sequence[Mapping[str, Any]], field: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for case in cases:
        value = case.get(field)
        key = "null" if value is None else str(value)
        out[key] = out.get(key, 0) + 1
    return out


# --------------------------------------------------------------------------- 评估与汇总
def _read_case_rows(path: Path) -> List[Dict[str, Any]]:
    cases = []
    for row in U.read_jsonl(path):
        out = Bcases.from_json_row(row)
        for key in (
            "subtype",
            "family",
            "evidence_form",
            "answer_type",
            "gold_tokens",
            "shared_first_token",
            "removed_start_ratio",
            "delta_bucket",
            "d_bucket",
            "position_bucket",
            "question",
            "question_body",
            "start_msg",
            "end_msg",
            "remove_msg",
            "evidence_msg",
        ):
            if key in row:
                out[key] = row[key]
        cases.append(out)
    return cases


def _manifest_case_row(case: Mapping[str, Any], outcome: Mapping[str, Any], tau_kl: float):
    """构造 C 阶段的 group 与 paired 行（不修改 B 的列，显式追加新列）。"""
    case_id = case["case_id"]
    gold = case["gold"]
    stale = case["stale"]
    answer_type = case["answer_type"]
    diag = outcome["diagnostics"]
    for key in Diag.DIAGNOSTIC_COLUMNS:
        if key not in diag or not math.isfinite(float(diag[key])):
            raise TracesError(f"{case_id}: 诊断字段 {key} 缺失或非有限值")
    kv_restore = float(outcome["kl"]["D"]) - float(outcome["kl"]["C"])
    if abs(float(diag["kv_restore_delta"]) - kv_restore) > 1e-12:
        raise TracesError(f"{case_id}: kv_restore_delta 与 E_D−E_C 不一致")
    if float(diag["kl_D_to_add"]) < 0 or float(diag["kl_A_to_add"]) < 0:
        raise TracesError(f"{case_id}: 加性 KL 出现负值")

    group_rows = []
    score_by_group: Dict[str, Dict[str, Any]] = {}
    for group in GROUP_ORDER:
        obs = outcome["groups"][group]
        text = obs["text"]
        stop_reason = obs["stop_reason"]
        scored = S.score_answer(text, gold, answer_type, stop_reason)
        stale_scored = S.score_stale(text, stale, answer_type, stop_reason)
        score_by_group[group] = {"answer": scored, "stale": stale_scored}
        base = {
            "case_id": case_id,
            "task_id": case["task_id"],
            "group": group,
            "preferred_token_id": outcome["preferred"][group],
            "top1_match": int(outcome["top1"][group] == 0),
            "top1_mismatch": int(outcome["top1"][group]),
            "kl": outcome["kl"][group],
            "question_start_position": outcome["question_starts"][group],
            "elapsed_s": obs.get("elapsed_s", ""),
            "restore_s": obs.get("restore_s", ""),
            "probe_s": obs.get("probe_s", ""),
            "kind": case["kind"],
            "delta": case["delta"],
            "d": case["d"],
            "position": case["position"],
            "raw_text": text,
            "normalized_answer": scored["normalized"],
            "correct": int(scored["correct"]),
            "stale_hit": (
                None if stale_scored["stale_hit"] is None else int(stale_scored["stale_hit"])
            ),
            "format_failure": int(scored["format_failure"]),
            "format_reason": scored["format_reason"] or "",
            "stop_reason": stop_reason,
            "generated_tokens": int(obs.get("generated_tokens", len(obs.get("generated_ids", [])))),
            "answer_tokens": int(obs.get("answer_tokens", "")) if "answer_tokens" in obs else "",
            "eos_hit": int(bool(obs.get("eos_hit", stop_reason == "eos"))),
            "gold": gold,
            "answer_type": answer_type,
            "subtype": case["subtype"],
            "family": case["family"],
            "evidence_form": case["evidence_form"],
        }
        group_rows.append(base)

    extra: Dict[str, Any] = {
        "kl_D_to_add": float(diag["kl_D_to_add"]),
        "kl_A_to_add": float(diag["kl_A_to_add"]),
        "kv_restore_delta": float(diag["kv_restore_delta"]),
        "subtype": case["subtype"],
        "family": case["family"],
        "evidence_form": case["evidence_form"],
        "answer_type": answer_type,
        "gold_tokens": case["gold_tokens"],
        "shared_first_token": (
            None if case["shared_first_token"] is None else int(bool(case["shared_first_token"]))
        ),
        "removed_start_ratio": case["removed_start_ratio"],
        "delta_bucket": case["delta_bucket"],
        "d_bucket": case["d_bucket"],
        "position_bucket": case["position_bucket"],
        "question_start_position": int(outcome["question_start"]),
    }
    for group in GROUP_ORDER:
        sc = score_by_group[group]
        extra[f"correct_{group}"] = int(sc["answer"]["correct"])
        sh = sc["stale"]["stale_hit"]
        extra[f"stale_hit_{group}"] = None if sh is None else int(bool(sh))
        extra[f"format_fail_{group}"] = int(sc["answer"]["format_failure"])
        extra[f"stop_reason_{group}"] = outcome["groups"][group]["stop_reason"]
        extra[f"normalized_{group}"] = sc["answer"]["normalized"]
    paired = Bm.make_paired_row(case, outcome, extra=extra)
    return group_rows, paired


def _validate_outcome(case: Mapping[str, Any], outcome: Mapping[str, Any]) -> None:
    case_id = case["case_id"]
    expected_start = len(case["prefix_ids"]) + len(case["suffix_ids"])
    if outcome.get("case_id") != case_id:
        raise TracesError(f"{case_id}: runner 返回的 case_id 不一致")
    if int(outcome.get("question_start", -1)) != expected_start:
        raise TracesError(f"{case_id}: 问题起点 {outcome.get('question_start')} != {expected_start}")
    for group in GROUP_ORDER:
        if group not in outcome["groups"]:
            raise TracesError(f"{case_id}: 缺少组 {group} 结果")
        obs = outcome["groups"][group]
        if "text" not in obs or "stop_reason" not in obs:
            raise TracesError(f"{case_id} 组 {group}: 缺少生成文本或停止原因")
        if obs["stop_reason"] not in S.STOP_REASONS:
            raise TracesError(f"{case_id} 组 {group}: 停止原因不合法 {obs['stop_reason']!r}")
        if int(outcome["question_starts"][group]) != expected_start:
            raise TracesError(f"{case_id} 组 {group}: 问题起点不一致")


def hypothesis_summary(paired_rows: Sequence[Mapping[str, Any]], tau_kl: float) -> Dict[str, Any]:
    """按冻结假设给出分项计数、case_id 与分层统计；不改变假设与比较方向。"""

    def _get(row: Mapping[str, Any], key: str, default=None):
        val = row.get(key)
        if val is None or val == "" or val == S.NA:
            return default
        return val

    def _num(row: Mapping[str, Any], key: str, default: float = 0.0) -> float:
        val = _get(row, key)
        return default if val is None else float(val)

    def _flag(row: Mapping[str, Any], key: str) -> Optional[bool]:
        val = _get(row, key)
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(int(val))
        text = str(val).strip().lower()
        if text in ("1", "true"):
            return True
        if text in ("0", "false"):
            return False
        return None

    BRIEF_KEYS = [
        "n_tasks",
        "n_cases",
        "a_correct",
        "coverage",
        "format_fail_A",
        "format_fail_B",
        "format_fail_C",
        "format_fail_D",
        "keep_B",
        "keep_C",
        "keep_D",
        "kl_B_mean",
        "kl_B_median",
        "kl_C_mean",
        "kl_C_median",
        "kl_D_mean",
        "kl_D_median",
        "kl_D_to_add_mean",
        "kl_D_to_add_median",
        "kl_A_to_add_mean",
        "kl_A_to_add_median",
        "stale_n",
        "stale_rate_A",
        "stale_rate_B",
        "stale_rate_C",
        "stale_rate_D",
        "extra_stale_B",
        "extra_stale_C",
        "extra_stale_D",
        "extra_stale_B_pp",
        "extra_stale_C_pp",
        "extra_stale_D_pp",
        "restore_improved",
        "restore_worsened",
        "restore_not_exceeded",
        "kv_restore_delta_mean",
        "kv_restore_delta_median",
        "d2c_right_to_wrong",
        "d2c_wrong_to_right",
        "d2c_unchanged_correct",
        "d2c_unchanged_wrong",
        "d2c_stale_hit_to_miss",
        "d2c_stale_miss_to_hit",
        "d2c_stale_unchanged_hit",
        "d2c_stale_unchanged_miss",
        "d2c_aok_right_to_wrong",
        "d2c_aok_wrong_to_right",
        "d2c_aok_unchanged_correct",
        "d2c_aok_unchanged_wrong",
        "d2c_aok_stale_hit_to_miss",
        "d2c_aok_stale_miss_to_hit",
        "b_gt_c",
        "c_gt_b",
        "b_eq_c",
        "single_channel_over_tau_n",
        "b_minus_c_gt_tau",
        "b_minus_c_lt_neg_tau",
        "b_minus_c_within_tau",
        "interaction_median",
        "interaction_mean",
        "interaction_pos",
        "interaction_neg",
        "interaction_neg_over_tau",
        "interaction_pos_over_tau",
    ]

    def _brief(rows: Sequence[Mapping[str, Any]], scope: str, subset: str) -> Dict[str, Any]:
        m = S.summarize_rows(rows, tau_kl, scope=scope, subset=subset)
        return {k: m[k] for k in BRIEF_KEYS if k in m}

    def _ids(rows: Sequence[Mapping[str, Any]]) -> List[str]:
        return [str(r.get("case_id")) for r in rows]

    def _tasks(rows: Sequence[Mapping[str, Any]]) -> int:
        return len({str(r.get("task_id")) for r in rows})

    evict = [r for r in paired_rows if r.get("kind") == "EVICT"]
    retract = [r for r in paired_rows if r.get("kind") == "RETRACT"]
    clean = [r for r in retract if r.get("subtype") == "clean"]
    coupled = [r for r in retract if r.get("subtype") == "coupled"]

    # ---------------- H1 ----------------
    def _h1(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        raw_b_gt = [r for r in rows if _num(r, "kl_B") > _num(r, "kl_C")]
        raw_c_gt = [r for r in rows if _num(r, "kl_C") > _num(r, "kl_B")]
        raw_eq = [r for r in rows if _num(r, "kl_B") == _num(r, "kl_C")]
        over_subset = [
            r for r in rows if max(_num(r, "kl_B"), _num(r, "kl_C")) > tau_kl
        ]
        subset_b_gt = [r for r in over_subset if _num(r, "kl_B") > _num(r, "kl_C")]
        subset_c_gt = [r for r in over_subset if _num(r, "kl_C") > _num(r, "kl_B")]
        subset_eq = [r for r in over_subset if _num(r, "kl_B") == _num(r, "kl_C")]
        support = [r for r in rows if _num(r, "kl_B") - _num(r, "kl_C") > tau_kl]
        reverse = [r for r in rows if _num(r, "kl_B") - _num(r, "kl_C") < -tau_kl]
        insufficient = [
            r for r in rows if abs(_num(r, "kl_B") - _num(r, "kl_C")) <= tau_kl
        ]
        # 互斥且完整检查
        if not (len(support) + len(reverse) + len(insufficient) == len(rows)):
            raise RuntimeError("H1 超参考分类未构成完整互斥划分")
        return {
            "hypothesis": "EVICT 中 E_B > E_C 的倾向在真实轨迹中复现（按题型/位置分层）",
            "n_cases": len(rows),
            "n_tasks": _tasks(rows),
            "raw": {
                "b_gt_c": len(raw_b_gt),
                "c_gt_b": len(raw_c_gt),
                "b_eq_c": len(raw_eq),
                "b_gt_c_case_ids": _ids(raw_b_gt),
                "c_gt_b_case_ids": _ids(raw_c_gt),
                "b_eq_c_case_ids": _ids(raw_eq),
            },
            "single_channel_over_tau_subset": {
                "tau_kl": tau_kl,
                "rule": "max(E_B,E_C) > tau_kl",
                "n_cases": len(over_subset),
                "n_tasks": _tasks(over_subset),
                "b_gt_c": len(subset_b_gt),
                "c_gt_b": len(subset_c_gt),
                "b_eq_c": len(subset_eq),
                "case_ids": _ids(over_subset),
                "b_gt_c_case_ids": _ids(subset_b_gt),
                "c_gt_b_case_ids": _ids(subset_c_gt),
                "b_eq_c_case_ids": _ids(subset_eq),
            },
            "by_tau": {
                "rule": "B−C > τKL 支持；B−C < −τKL 反转；其余证据不足（互斥完整）",
                "support": {
                    "n": len(support),
                    "n_tasks": _tasks(support),
                    "case_ids": _ids(support),
                },
                "reverse": {
                    "n": len(reverse),
                    "n_tasks": _tasks(reverse),
                    "case_ids": _ids(reverse),
                },
                "insufficient": {
                    "n": len(insufficient),
                    "n_tasks": _tasks(insufficient),
                    "case_ids": _ids(insufficient),
                },
                "_compat_support_case_ids": _ids(support),
                "_compat_reverse_case_ids": _ids(reverse),
                "_compat_insufficient_case_ids": _ids(insufficient),
            },
            "metrics": _brief(rows, "h1", "kind=EVICT"),
        }

    h1_block = _h1(evict) if evict else {
        "hypothesis": "EVICT 中 E_B > E_C 的倾向在真实轨迹中复现",
        "n_cases": 0,
        "n_tasks": 0,
        "raw": {"b_gt_c": 0, "c_gt_b": 0, "b_eq_c": 0, "b_gt_c_case_ids": [], "c_gt_b_case_ids": [], "b_eq_c_case_ids": []},
        "single_channel_over_tau_subset": {"n_cases": 0, "n_tasks": 0, "b_gt_c": 0, "c_gt_b": 0, "b_eq_c": 0, "case_ids": [], "b_gt_c_case_ids": [], "c_gt_b_case_ids": [], "b_eq_c_case_ids": []},
        "by_tau": {"support": {"n": 0, "n_tasks": 0, "case_ids": []}, "reverse": {"n": 0, "n_tasks": 0, "case_ids": []}, "insufficient": {"n": 0, "n_tasks": 0, "case_ids": []}},
        "metrics": {},
    }
    h1_block["support_case_ids"] = h1_block["by_tau"]["support"]["case_ids"]
    h1_block["reverse_case_ids"] = h1_block["by_tau"]["reverse"]["case_ids"]
    h1_block["insufficient_case_ids"] = h1_block["by_tau"]["insufficient"]["case_ids"]
    h1_block["support_over_tau_case_ids"] = h1_block["by_tau"]["support"]["case_ids"]
    h1_block["reverse_over_tau_case_ids"] = h1_block["by_tau"]["reverse"]["case_ids"]

    # ---------------- H2 ----------------
    def _h2(rows: Sequence[Mapping[str, Any]], label: str) -> Dict[str, Any]:
        neg = [r for r in rows if _num(r, "interaction") < 0]
        pos = [r for r in rows if _num(r, "interaction") > 0]
        zero = [r for r in rows if _num(r, "interaction") == 0]
        neg_over = [r for r in rows if _num(r, "interaction") < -tau_kl]
        pos_over = [r for r in rows if _num(r, "interaction") > tau_kl]
        insuff_inter = [
            r for r in rows if abs(_num(r, "interaction")) <= tau_kl
        ]
        if not (len(neg) + len(pos) + len(zero) == len(rows)):
            raise RuntimeError(f"H2 {label} 交互方向分类不守恒")
        kl_improved = [r for r in rows if _num(r, "kv_restore_delta") > tau_kl]
        kl_worsened = [r for r in rows if _num(r, "kv_restore_delta") < -tau_kl]
        kl_flat = [
            r for r in rows if abs(_num(r, "kv_restore_delta")) <= tau_kl
        ]
        if not (len(kl_improved) + len(kl_worsened) + len(kl_flat) == len(rows)):
            raise RuntimeError(f"H2 {label} D→C KL 分类不守恒")

        def _flips(selection: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            r2w, w2r, uc, uw = [], [], [], []
            for r in selection:
                cd = _flag(r, "correct_D")
                cc = _flag(r, "correct_C")
                if cd is None or cc is None:
                    continue
                if cd and not cc:
                    r2w.append(r)
                elif cc and not cd:
                    w2r.append(r)
                elif cd and cc:
                    uc.append(r)
                else:
                    uw.append(r)
            return {
                "n": len(selection),
                "right_to_wrong": len(r2w),
                "wrong_to_right": len(w2r),
                "unchanged_correct": len(uc),
                "unchanged_wrong": len(uw),
                "right_to_wrong_case_ids": _ids(r2w),
                "wrong_to_right_case_ids": _ids(w2r),
                "unchanged_correct_case_ids": _ids(uc),
                "unchanged_wrong_case_ids": _ids(uw),
            }

        aok_rows = [r for r in rows if _flag(r, "correct_A") is True]
        flips_all = _flips(rows)
        flips_aok = _flips(aok_rows)

        # 旧值命中：原始率、额外残留率及分母
        has_stale = bool(rows) and all(_flag(r, "stale_hit_A") is not None for r in rows)
        if has_stale:
            n_stale = len(rows)
            hits = {
                g: [r for r in rows if _flag(r, f"stale_hit_{g}") is True] for g in ("A", "B", "C", "D")
            }
            stale_rates = {g: len(hits[g]) / n_stale for g in ("A", "B", "C", "D")}
            stale_block: Dict[str, Any] = {
                "denominator": n_stale,
                "case_ids": _ids(rows),
                "hits": {g: len(hits[g]) for g in ("A", "B", "C", "D")},
                "hit_case_ids": {g: _ids(hits[g]) for g in ("A", "B", "C", "D")},
                "rates": stale_rates,
                "extra_residue": {},
            }
            for g in ("B", "C", "D"):
                stale_block["extra_residue"][g] = {
                    "denominator": n_stale,
                    "diff_rate": stale_rates[g] - stale_rates["A"],
                    "diff_percentage_points": 100.0 * (stale_rates[g] - stale_rates["A"]),
                }
            # D→C 旧值命中变化
            def _stale_flips(selection: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
                h2m, m2h, uh, um = [], [], [], []
                for r in selection:
                    sd, sc = _flag(r, "stale_hit_D"), _flag(r, "stale_hit_C")
                    if sd is None or sc is None:
                        continue
                    if sd and not sc:
                        h2m.append(r)
                    elif sc and not sd:
                        m2h.append(r)
                    elif sd and sc:
                        uh.append(r)
                    else:
                        um.append(r)
                return {
                    "hit_to_miss": len(h2m),
                    "miss_to_hit": len(m2h),
                    "unchanged_hit": len(uh),
                    "unchanged_miss": len(um),
                    "hit_to_miss_case_ids": _ids(h2m),
                    "miss_to_hit_case_ids": _ids(m2h),
                    "unchanged_hit_case_ids": _ids(uh),
                    "unchanged_miss_case_ids": _ids(um),
                }

            stale_block["d2c_transitions_all"] = _stale_flips(rows)
            stale_block["d2c_transitions_aok"] = _stale_flips(aok_rows)
        else:
            stale_block = {
                "denominator": 0,
                "case_ids": [],
                "hits": {g: S.NA for g in ("A", "B", "C", "D")},
                "rates": {g: S.NA for g in ("A", "B", "C", "D")},
                "extra_residue": {g: {"denominator": 0, "diff_rate": S.NA, "diff_percentage_points": S.NA} for g in ("B", "C", "D")},
                "d2c_transitions_all": {"hit_to_miss": S.NA, "miss_to_hit": S.NA, "unchanged_hit": S.NA, "unchanged_miss": S.NA, "hit_to_miss_case_ids": [], "miss_to_hit_case_ids": [], "unchanged_hit_case_ids": [], "unchanged_miss_case_ids": []},
                "d2c_transitions_aok": {"hit_to_miss": S.NA, "miss_to_hit": S.NA, "unchanged_hit": S.NA, "unchanged_miss": S.NA, "hit_to_miss_case_ids": [], "miss_to_hit_case_ids": [], "unchanged_hit_case_ids": [], "unchanged_miss_case_ids": []},
            }
        metrics_brief = _brief(rows, f"h2_{label}", f"h2={label}")
        return {
            "label": label,
            "n_cases": len(rows),
            "n_tasks": _tasks(rows),
            "interaction": {
                "raw_negative": len(neg),
                "raw_positive": len(pos),
                "raw_zero": len(zero),
                "negative_case_ids": _ids(neg),
                "positive_case_ids": _ids(pos),
                "zero_case_ids": _ids(zero),
                "negative_over_tau": len(neg_over),
                "positive_over_tau": len(pos_over),
                "within_tau": len(insuff_inter),
                "negative_over_tau_case_ids": _ids(neg_over),
                "positive_over_tau_case_ids": _ids(pos_over),
                "within_tau_case_ids": _ids(insuff_inter),
                "note": "负交互只表示联合增量小于单通道增量之和，不能直接解释为模型内部因果抵消。",
            },
            "d2c_kl": {
                "improved": len(kl_improved),
                "worsened": len(kl_worsened),
                "not_exceeded": len(kl_flat),
                "improved_case_ids": _ids(kl_improved),
                "worsened_case_ids": _ids(kl_worsened),
                "not_exceeded_case_ids": _ids(kl_flat),
                "mean": metrics_brief["kv_restore_delta_mean"],
                "median": metrics_brief["kv_restore_delta_median"],
                "rule": "E_D−E_C > τKL 改善；< −τKL 恶化；其余未超参考",
            },
            "d2c_answer_flips_all": flips_all,
            "d2c_answer_flips_a_correct": flips_aok,
            "stale": stale_block,
            "metrics": metrics_brief,
        }

    h2_retract = _h2(retract, "RETRACT") if retract else {"label": "RETRACT", "n_cases": 0, "n_tasks": 0}
    h2_clean = _h2(clean, "RETRACT_clean") if clean else {"label": "RETRACT_clean", "n_cases": 0, "n_tasks": 0}
    h2_coupled = _h2(coupled, "RETRACT_coupled") if coupled else {"label": "RETRACT_coupled", "n_cases": 0, "n_tasks": 0}
    h2_evict = _h2(evict, "EVICT") if evict else {"label": "EVICT", "n_cases": 0, "n_tasks": 0}
    h2_block = {
        "hypothesis": "RETRACT 中负交互更常见；D→C 换回精确 KV 可能 KL 增大、完整答案由对变错或改答旧值",
        "retract": h2_retract,
        "clean": h2_clean,
        "coupled": h2_coupled,
        "evict_comparison": {
            "n_cases": h2_evict.get("n_cases", 0),
            "negative_interaction": h2_evict.get("interaction", {}).get("negative_over_tau", S.NA),
            "negative_interaction_raw": h2_evict.get("interaction", {}).get("raw_negative", S.NA),
            "positive_interaction_raw": h2_evict.get("interaction", {}).get("raw_positive", S.NA),
            "positive_interaction_over_tau": h2_evict.get("interaction", {}).get("positive_over_tau", S.NA),
            "d2c_kl_improved": h2_evict.get("d2c_kl", {}).get("improved", S.NA),
            "d2c_kl_worsened": h2_evict.get("d2c_kl", {}).get("worsened", S.NA),
            "d2c_kl_not_exceeded": h2_evict.get("d2c_kl", {}).get("not_exceeded", S.NA),
        },
        # 兼容旧字段
        "negative_interaction_case_ids": h2_retract.get("interaction", {}).get("negative_case_ids", []),
        "negative_interaction_over_tau_case_ids": h2_retract.get("interaction", {}).get("negative_over_tau_case_ids", []),
        "d2c_kl_increased_case_ids": h2_retract.get("d2c_kl", {}).get("worsened_case_ids", []),
        "d2c_kl_decreased_case_ids": h2_retract.get("d2c_kl", {}).get("improved_case_ids", []),
        "d2c_kl_within_tau_case_ids": h2_retract.get("d2c_kl", {}).get("not_exceeded_case_ids", []),
        "d2c_right_to_wrong_case_ids": h2_retract.get("d2c_answer_flips_all", {}).get("right_to_wrong_case_ids", []),
        "d2c_wrong_to_right_case_ids": h2_retract.get("d2c_answer_flips_all", {}).get("wrong_to_right_case_ids", []),
        "d2c_stale_hit_to_miss_case_ids": h2_retract.get("stale", {}).get("d2c_transitions_all", {}).get("hit_to_miss_case_ids", []),
        "d2c_stale_miss_to_hit_case_ids": h2_retract.get("stale", {}).get("d2c_transitions_all", {}).get("miss_to_hit_case_ids", []),
    }

    # ---------------- H3 ----------------
    def _gold_mode(row: Mapping[str, Any]) -> str:
        raw = _get(row, "gold_tokens")
        if raw is None:
            return "unknown"
        try:
            n = int(float(raw))
        except (TypeError, ValueError):
            return "unknown"
        return "single" if n == 1 else ("multi" if n > 1 else "unknown")

    def _value_key(value: Any) -> str:
        if value is None or value == "" or value == "null":
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float) and value.is_integer():
            return "true" if int(value) == 1 else ("false" if int(value) == 0 else str(int(value)))
        text = str(value).strip().lower()
        if text in ("true", "false"):
            return text
        if text in ("0", "1") and field_name == "shared_first_token":
            return "false" if text == "0" else "true"
        return str(value)

    field_name = ""

    def _h3_field(field: str, rows: Sequence[Mapping[str, Any]], fixed_buckets: Sequence[str] = ()) -> Dict[str, Any]:
        nonlocal field_name
        field_name = field
        buckets: Dict[str, List[Mapping[str, Any]]] = {}
        for r in rows:
            if field == "gold_token_mode":
                key = _gold_mode(r)
            else:
                key = _value_key(_get(r, field))
            buckets.setdefault(key, []).append(r)
        keys = sorted(set(list(fixed_buckets) + list(buckets.keys())))
        out: Dict[str, Any] = {}
        for key in keys:
            sub = buckets.get(key, [])
            if not sub:
                out[key] = {"n_cases": 0, "n_tasks": 0, "insufficient": True}
                continue
            m = _brief(sub, f"h3_{field}", f"{field}={key}")
            m["insufficient"] = bool(m["n_cases"] < 3 or m["a_correct"] < 2)
            m["case_ids"] = _ids(sub)
            out[key] = m
        return out

    h3_block = {
        "hypothesis": "多 Token / 自然叙述答案相对单 Token / 结构化键值可能有更大偏差或更低保持率（探索性分层）",
        "fields": {
            "gold_token_mode": _h3_field("gold_token_mode", paired_rows, ("single", "multi")),
            "shared_first_token": _h3_field("shared_first_token", paired_rows, ("false", "true")),
            "answer_type": _h3_field("answer_type", paired_rows, ("integer", "literal")),
            "evidence_form": _h3_field("evidence_form", paired_rows),
            "family": _h3_field("family", paired_rows),
        },
        "note": "样本不足（n<3 或 A 正确数<2）的层标记 insufficient=true，禁止将其差异当作有效分层效应。",
    }

    # ---------------- 共同分层 ----------------
    combos: Dict[tuple, Dict[str, List[Mapping[str, Any]]]] = {}
    for r in paired_rows:
        key = (
            str(r.get("delta_bucket")),
            str(r.get("d_bucket")),
            str(r.get("position_bucket")),
        )
        combos.setdefault(key, {}).setdefault(str(r.get("kind")), []).append(r)
    common_strata = []
    for key in sorted(combos):
        kinds = sorted(combos[key].keys())
        has_both = len(kinds) == 2
        entry: Dict[str, Any] = {
            "delta_bucket": key[0],
            "d_bucket": key[1],
            "position_bucket": key[2],
            "kinds_present": kinds,
            "has_both_semantics": bool(has_both),
            "allow_semantic_attribution": False,
            "allow_descriptive_comparison": bool(has_both),
            "note": "两语义共同覆盖，可做分层描述性对照，不足以支持语义因果归因" if has_both else "仅单一语义覆盖，只能描述，禁止语义归因",
            "groups": {},
        }
        for kind in kinds:
            rows_k = combos[key][kind]
            m = _brief(rows_k, "common_stratum", f"kind={kind}|delta_bucket={key[0]}|d_bucket={key[1]}|position_bucket={key[2]}")
            m["case_ids"] = _ids(rows_k)
            entry["groups"][kind] = m
        common_strata.append(entry)

    return {
        "h1_evict": h1_block,
        "h2_retract": h2_block,
        "h3_strata": h3_block,
        "common_strata": common_strata,
        "common_strata_note": "共同分层按 (delta_bucket, d_bucket, position_bucket) 分语义列出；仅单语义覆盖的组合不得做语义效果归因。",
    }


def _write_c_report(
    run: Path,
    *,
    status: Mapping[str, Any],
    metric_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
    hyp: Mapping[str, Any],
) -> None:
    def fmt(v):
        if isinstance(v, str):
            return v
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    by_key = {(row["scope"], row["subset"]): row for row in metric_rows}
    lines = [
        "## C · R0-C 真实轨迹验证（程序自动汇总）",
        f"- run_id: `{status['run_id']}`；split: `{status['split']}`；状态: **{status['status']}**",
        f"- 计数: explore_cases={status['counts']['explore_cases']}，groups={status['counts']['group_records']}，"
        f"paired={status['counts']['paired_rows']}，holdout_cases={status['counts']['holdout_cases']}，"
        f"holdout_predictions={status['counts']['holdout_predictions']}",
        f"- 冻结规模校验: {json.dumps(status.get('frozen_scale_validation', {}), ensure_ascii=False)}",
        f"- 冻结 τKL 参考: {status['tau_kl_frozen']}（仅作旧 KL 描述性参考，不是加性指标显著性阈值；"
        f"两项加性 KL 不参与 D0 门禁）",
        f"- 固定生成上限 max_new_tokens={status.get('max_new_tokens')}；诊断数值修正记录数="
        f"{len(status.get('diagnostic_corrections', []))}",
        f"- 冻结假设: `c/hypotheses.md`（sha256={status['hypotheses_sha256'][:16]}…）",
        "",
        "### 全体与子集指标（对照 c/metrics.csv）",
        "",
        "| scope | subset | n_tasks | n_cases | A 答对 | 覆盖率 | 保持率 B/C/D | 格式失败 A/B/C/D | 旧值分母 | 额外残留 B/C/D (pp) | KL 均值 B/C/D | KL 中位 B/C/D |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    wanted = [
        ("all", "all"),
        ("kind", "kind=EVICT"),
        ("kind", "kind=RETRACT"),
        ("subtype", "subtype=clean"),
        ("subtype", "subtype=coupled"),
        ("cell", "kind=RETRACT,subtype=clean"),
        ("cell", "kind=RETRACT,subtype=coupled"),
    ]
    for scope, subset in wanted:
        row = by_key.get((scope, subset))
        if not row:
            continue
        keep = "/".join(fmt(row[f"keep_{g}"]) for g in ("B", "C", "D"))
        fmtf = "/".join(str(row[f"format_fail_{g}"]) for g in ("A", "B", "C", "D"))
        extra = "/".join(fmt(row[f"extra_stale_{g}_pp"]) for g in ("B", "C", "D"))
        means = "/".join(fmt(row[f"kl_{g}_mean"]) for g in ("B", "C", "D"))
        meds = "/".join(fmt(row[f"kl_{g}_median"]) for g in ("B", "C", "D"))
        lines.append(
            f"| {scope} | {subset} | {row['n_tasks']} | {row['n_cases']} | {row['a_correct']} | "
            f"{fmt(row['coverage'])} | {keep} | {fmtf} | {row['stale_n']} | {extra} | {means} | {meds} |"
        )

    lines += [
        "",
        "### 加性诊断与 D→C 配对变化",
        "",
        "| 子集 | kl_D_to_add 中位/均值 | kl_A_to_add 中位/均值 | E_D−E_C 中位/均值 | 改善/恶化/未超参考 | D→C 对转错/错转对/不变对/不变错 | D→C 旧值 hit→miss / miss→hit |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for scope, subset in wanted[:5]:
        row = by_key.get((scope, subset))
        if not row:
            continue
        flips = (
            f"{row['d2c_right_to_wrong']}/{row['d2c_wrong_to_right']}/"
            f"{row['d2c_unchanged_correct']}/{row['d2c_unchanged_wrong']}"
        )
        stale_flips = f"{fmt(row['d2c_stale_hit_to_miss'])}/{fmt(row['d2c_stale_miss_to_hit'])}"
        lines.append(
            f"| {subset} | {fmt(row['kl_D_to_add_median'])} / {fmt(row['kl_D_to_add_mean'])} | "
            f"{fmt(row['kl_A_to_add_median'])} / {fmt(row['kl_A_to_add_mean'])} | "
            f"{fmt(row['kv_restore_delta_median'])} / {fmt(row['kv_restore_delta_mean'])} | "
            f"{row['restore_improved']}/{row['restore_worsened']}/{row['restore_not_exceeded']} | "
            f"{flips} | {stale_flips} |"
        )

    h1 = hyp["h1_evict"]
    h2 = hyp["h2_retract"]
    lines += [
        "",
        "### H1 · EVICT 误差方向（原始方向与 ±τKL 三类分开）",
        "",
        f"- 假设: {h1['hypothesis']}；n_cases={h1['n_cases']}，n_tasks={h1['n_tasks']}",
        f"- 原始方向: B>C={h1['raw']['b_gt_c']}，C>B={h1['raw']['c_gt_b']}，B=C={h1['raw']['b_eq_c']}",
        f"- 至少一个单通道 > τKL 子集: n_cases={h1['single_channel_over_tau_subset']['n_cases']}，"
        f"n_tasks={h1['single_channel_over_tau_subset']['n_tasks']}，"
        f"B>C={h1['single_channel_over_tau_subset']['b_gt_c']}，"
        f"C>B={h1['single_channel_over_tau_subset']['c_gt_b']}，"
        f"B=C={h1['single_channel_over_tau_subset']['b_eq_c']}",
        f"- 按 ±τKL 的三类（互斥完整）: 支持(B−C>τKL)={h1['by_tau']['support']['n']}，"
        f"反转(B−C<−τKL)={h1['by_tau']['reverse']['n']}，"
        f"证据不足={h1['by_tau']['insufficient']['n']}",
        f"  - 支持 case_id: {', '.join(h1['by_tau']['support']['case_ids']) or '无'}",
        f"  - 反转 case_id: {', '.join(h1['by_tau']['reverse']['case_ids']) or '无'}",
        f"  - 证据不足 case_id: {', '.join(h1['by_tau']['insufficient']['case_ids']) or '无'}",
        "",
        "### H2 · RETRACT 负交互、D→C 变化与旧值残留",
        "",
        "| 子集 | n_cases | 交互负/正/零 | 负交互超τKL/正交互超τKL | D→C KL 改善/恶化/未超参考 | 对转错/错转对/不变对/不变错（全体） | 对转错/错转对/不变对/不变错（A正确） | 旧值命中分母 | 旧值率 A/B/C/D | 额外残留 pp B/C/D | D→C 旧值 hit→miss / miss→hit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, sub in (
        ("retract", h2["retract"]),
        ("clean", h2["clean"]),
        ("coupled", h2["coupled"]),
    ):
        inter = sub.get("interaction", {})
        kl = sub.get("d2c_kl", {})
        fa = sub.get("d2c_answer_flips_all", {})
        faok = sub.get("d2c_answer_flips_a_correct", {})
        stale = sub.get("stale", {})
        tr = stale.get("d2c_transitions_all", {})
        rates = stale.get("rates", {})
        extra = stale.get("extra_residue", {})
        lines.append(
            f"| {key} | {sub.get('n_cases', 0)} | "
            f"{inter.get('raw_negative', S.NA)}/{inter.get('raw_positive', S.NA)}/{inter.get('raw_zero', S.NA)} | "
            f"{inter.get('negative_over_tau', S.NA)}/{inter.get('positive_over_tau', S.NA)} | "
            f"{kl.get('improved', S.NA)}/{kl.get('worsened', S.NA)}/{kl.get('not_exceeded', S.NA)} | "
            f"{fa.get('right_to_wrong', S.NA)}/{fa.get('wrong_to_right', S.NA)}/"
            f"{fa.get('unchanged_correct', S.NA)}/{fa.get('unchanged_wrong', S.NA)} | "
            f"{faok.get('right_to_wrong', S.NA)}/{faok.get('wrong_to_right', S.NA)}/"
            f"{faok.get('unchanged_correct', S.NA)}/{faok.get('unchanged_wrong', S.NA)} | "
            f"{stale.get('denominator', 0)} | "
            f"{'/'.join(fmt(rates.get(g, S.NA)) for g in ('A','B','C','D'))} | "
            f"{'/'.join(fmt(extra.get(g, {}).get('diff_percentage_points', S.NA)) for g in ('B','C','D'))} | "
            f"{tr.get('hit_to_miss', S.NA)}/{tr.get('miss_to_hit', S.NA)} |"
        )
    ev = h2["evict_comparison"]
    lines += [
        "",
        f"- EVICT 方向对照: n_cases={ev['n_cases']}，负交互超τKL={ev['negative_interaction']}，"
        f"原始负/正交互={ev['negative_interaction_raw']}/{ev['positive_interaction_raw']}，"
        f"D→C KL 改善/恶化/未超参考={ev['d2c_kl_improved']}/{ev['d2c_kl_worsened']}/{ev['d2c_kl_not_exceeded']}",
        "- 负交互口径说明: 负交互仅表示联合增量小于单通道增量之和，不能直接解释为模型内部发生因果抵消。",
        f"  - RETRACT 负交互 case_id: {', '.join(h2['retract'].get('interaction', {}).get('negative_case_ids', [])) or '无'}",
        f"  - RETRACT D→C KL 恶化 case_id: {', '.join(h2['retract'].get('d2c_kl', {}).get('worsened_case_ids', [])) or '无'}",
        f"  - RETRACT D→C 对转错 case_id: {', '.join(h2['retract'].get('d2c_answer_flips_all', {}).get('right_to_wrong_case_ids', [])) or '无'}",
        "",
        "### H3 · 答案/证据分层（探索性）",
        "",
        "| 字段 | 分组 | n_tasks | n_cases | A 答对 | 覆盖率 | 保持率 B/C/D | KL 中位 B/C/D | 额外残留 pp B/C/D | 样本不足 | case_id |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for field, buckets in hyp["h3_strata"]["fields"].items():
        for key in sorted(buckets):
            m = buckets[key]
            if m.get("n_cases", 0) == 0:
                lines.append(f"| {field} | {key} | 0 | 0 | 0 | NA | NA/NA/NA | NA/NA/NA | NA/NA/NA | true |  |")
                continue
            keep = "/".join(fmt(m[f"keep_{g}"]) for g in ("B", "C", "D"))
            meds = "/".join(fmt(m[f"kl_{g}_median"]) for g in ("B", "C", "D"))
            extra = "/".join(fmt(m[f"extra_stale_{g}_pp"]) for g in ("B", "C", "D"))
            lines.append(
                f"| {field} | {key} | {m['n_tasks']} | {m['n_cases']} | {m['a_correct']} | {fmt(m['coverage'])} | "
                f"{keep} | {meds} | {extra} | {str(bool(m.get('insufficient'))).lower()} | "
                f"{', '.join(m.get('case_ids', []))} |"
            )
    lines += [
        "",
        "### 共同分层覆盖（(delta_bucket, d_bucket, position_bucket)）",
        "",
        "| delta | d | position | 覆盖语义 | 共同覆盖 | 可做分层描述性对照 | 明细 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in hyp.get("common_strata", []):
        detail = []
        for kind in entry["kinds_present"]:
            gm = entry["groups"][kind]
            detail.append(
                f"{kind}: n_cases={gm.get('n_cases')}, n_tasks={gm.get('n_tasks')}, "
                f"a_correct={gm.get('a_correct')}, kl_D_median={fmt(gm.get('kl_D_median'))}, "
                f"case_ids={','.join(gm.get('case_ids', []))}"
            )
        lines.append(
            f"| {entry['delta_bucket']} | {entry['d_bucket']} | {entry['position_bucket']} | "
            f"{'/'.join(entry['kinds_present'])} | {str(entry['has_both_semantics']).lower()} | "
            f"{str(entry.get('allow_descriptive_comparison', entry['has_both_semantics'])).lower()} | {'; '.join(detail)} |"
        )
    if not hyp.get("common_strata"):
        lines.append("| - | - | - | - | false | false | 无样本 |")
    lines += [
        "",
        "- 说明: 本节目录由 evaluate 命令自动写出，计数与 c/metrics.csv 一致；共同覆盖仅表示可做分层描述性对照，不足以支持语义因果归因；缺少共同覆盖的组合只描述。"
        "两项加性 KL 不参与 D0 门禁；C 阶段最终结论以独立复核为准，不将本准备批次视作正式实验通过。",
    ]
    U.update_report_section(run, "C", "\n".join(lines))


def _recompute_metrics_from_csv(
    paired_csv: Path, tau_kl: float
) -> List[Dict[str, Any]]:
    rows = Bm._read_csv_dicts(paired_csv)
    # CSV 字符串转回数值/标记字段，保持与内存行一致
    for row in rows:
        for key in list(row):
            if key in (
                "task_id",
                "case_id",
                "kind",
                "subtype",
                "family",
                "evidence_form",
                "answer_type",
                "delta_bucket",
                "d_bucket",
                "position_bucket",
                "stop_reason_A",
                "stop_reason_B",
                "stop_reason_C",
                "stop_reason_D",
                "normalized_A",
                "normalized_B",
                "normalized_C",
                "normalized_D",
                "shared_first_token",
                "gold",
                "stale",
                "evidence",
                "position",
                "common_coverage",
            ):
                continue
            value = row[key]
            if value in ("", None):
                continue
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return S.build_metrics_rows(rows, tau_kl)


def _metrics_match(
    lhs: Sequence[Mapping[str, Any]], rhs: Sequence[Mapping[str, Any]]
) -> List[str]:
    mismatches = []
    if len(lhs) != len(rhs):
        return [f"行数不一致：{len(lhs)} != {len(rhs)}"]
    for a, b in zip(lhs, rhs):
        if a.get("scope") != b.get("scope") or a.get("subset") != b.get("subset"):
            mismatches.append(f"键不一致：{a.get('scope')}/{a.get('subset')} != {b.get('scope')}/{b.get('subset')}")
            continue
        for key in S.METRIC_COLUMNS:
            va, vb = a.get(key), b.get(key)
            if va == S.NA or vb == S.NA:
                if str(va) != str(vb):
                    mismatches.append(f"{a['subset']}.{key}: {va} != {vb}")
                continue
            try:
                fa, fb = float(va), float(vb)
            except (TypeError, ValueError):
                if str(va) != str(vb):
                    mismatches.append(f"{a['subset']}.{key}: {va} != {vb}")
                continue
            if abs(fa - fb) > 1e-9:
                mismatches.append(f"{a['subset']}.{key}: {fa} != {fb}")
    return mismatches


def _validate_frozen_structure(
    explore: Sequence[Mapping[str, Any]],
    holdout: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    precheck: Mapping[str, Any],
    tau_kl: float,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """独立核对冻结规模、类别、确定性划分与预检配置，不信任 manifest 自报 expected。"""
    # 配置一致性
    if max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
        raise TracesInvalidError(
            f"invalid: 正式评估固定最多生成 {DEFAULT_MAX_NEW_TOKENS} 个新 Token，"
            f"拒绝 max_new_tokens={max_new_tokens}"
        )
    seed = manifest.get("seed")
    if seed != precheck.get("seed"):
        raise TracesInvalidError(
            f"invalid: manifest seed={seed} 与 precheck seed={precheck.get('seed')} 不一致"
        )
    suffix = manifest.get("template", {}).get("prompt_suffix")
    if suffix != precheck.get("format_calibration", {}).get("frozen_suffix"):
        raise TracesInvalidError("invalid: manifest 提示后缀与 precheck 不一致")
    if suffix not in (PROMPT_SUFFIX_V1, PROMPT_SUFFIX_V2):
        raise TracesInvalidError(f"invalid: 未识别的冻结提示后缀：{suffix!r}")
    fc = manifest.get("frozen_config") or {}
    lb = precheck.get("length_budget") or {}
    try:
        fc_ok = (
            int(fc.get("max_new_tokens")) == DEFAULT_MAX_NEW_TOKENS
            and int(fc.get("cap_total")) == CAP_TOTAL
            and int(fc.get("cap_total")) == int(lb.get("cap_total"))
            and int(fc.get("question_margin")) == QUESTION_MARGIN
            and int(fc.get("generation_reserve")) == GENERATION_RESERVE
            and int(fc.get("candidate_margin")) == CANDIDATE_MARGIN
            and fc.get("prompt_suffix") == suffix
            and abs(float(fc.get("tau_kl_reference")) - tau_kl) <= 1e-15
        )
    except (TypeError, ValueError):
        fc_ok = False
    if not fc_ok:
        raise TracesInvalidError(f"invalid: manifest frozen_config 与预检/实现不一致：{fc}")
    if abs(float(manifest.get("tau_kl_reference", -1)) - tau_kl) > 1e-15:
        raise TracesInvalidError("invalid: 冻结的 τKL 参考与同轮 B1 noise.json 不一致")

    # 样本唯一性与防泄漏
    e_ids = [c["task_id"] for c in explore]
    h_ids = [c["task_id"] for c in holdout]
    e_cids = [c["case_id"] for c in explore]
    h_cids = [c["case_id"] for c in holdout]
    if len(set(e_cids)) != len(e_cids) or len(set(h_cids)) != len(h_cids):
        raise TracesInvalidError("invalid: 冻结文件存在重复 case_id")
    if set(e_cids) & set(h_cids):
        raise TracesInvalidError("invalid: explore 与 holdout case_id 交叉")
    if set(e_ids) & set(h_ids):
        raise TracesInvalidError(f"invalid: explore 与 holdout 任务交叉：{sorted(set(e_ids) & set(h_ids))}")
    if len(set(e_ids)) != len(e_ids) or len(set(h_ids)) != len(h_ids):
        raise TracesInvalidError("invalid: 冻结文件存在重复 task_id")
    if any(c.get("split") != "explore" for c in explore):
        raise TracesInvalidError("invalid: explore.jsonl 中存在 split 不为 explore 的样本")
    if any(c.get("split") != "holdout" for c in holdout):
        raise TracesInvalidError("invalid: holdout.jsonl 中存在 split 不为 holdout 的样本")
    all_cases = list(explore) + list(holdout)
    n_total = len(all_cases)
    if n_total < MIN_VALID_TASKS:
        raise TracesInvalidError(f"invalid: 冻结有效任务数 {n_total} < {MIN_VALID_TASKS}")
    if n_total > MAX_VALID_TASKS:
        raise TracesInvalidError(f"invalid: 冻结有效任务数 {n_total} > {MAX_VALID_TASKS}")
    quads = set()
    for c in all_cases:
        quad = _token_quad_key(c)
        if quad in quads:
            raise TracesInvalidError(f"invalid: 冻结文件存在重复 Token 四元组：{c['case_id']}")
        quads.add(quad)
    by_class: Dict[str, List[Dict[str, Any]]] = {cls: [] for cls in CLASS_KEYS}
    for c in all_cases:
        cls = f"{c.get('kind')}/{c.get('subtype')}"
        if cls not in by_class:
            raise TracesInvalidError(f"invalid: 未知样本类别 {cls}: {c.get('case_id')}")
        by_class[cls].append(c)
    missing = [cls for cls in CLASS_KEYS if not by_class[cls]]
    if missing:
        raise TracesInvalidError(f"invalid: 冻结样本缺少类别 {missing}")
    for cls in CLASS_KEYS:
        if len(by_class[cls]) < 2:
            raise TracesInvalidError(f"invalid: 类别 {cls} 样本不足以划分探索/留出")
    counts = {cls: len(by_class[cls]) for cls in CLASS_KEYS}
    is_default = n_total == DEFAULT_TOTAL_TASKS and all(
        counts[cls] == DEFAULT_TASKS_PER_CLASS for cls in CLASS_KEYS
    )
    if n_total == DEFAULT_TOTAL_TASKS and not is_default:
        raise TracesInvalidError(f"invalid: 默认 30 条冻结规模必须为 10/10/10，实际 {counts}")
    actual_explore_by = {cls: 0 for cls in CLASS_KEYS}
    actual_holdout_by = {cls: 0 for cls in CLASS_KEYS}
    for c in explore:
        actual_explore_by[f"{c.get('kind')}/{c.get('subtype')}"] += 1
    for c in holdout:
        actual_holdout_by[f"{c.get('kind')}/{c.get('subtype')}"] += 1
    # 按冻结 seed 的哈希顺序重算各类型拆分，核对实际集合与确定性规则一致
    for cls in CLASS_KEYS:
        n = counts[cls]
        n_holdout = 2 if is_default else max(
            1, min(n - 1, int(math.ceil(n * HOLDOUT_FRACTION_NUM / HOLDOUT_FRACTION_DEN)))
        )
        if actual_holdout_by[cls] != n_holdout or actual_explore_by[cls] != n - n_holdout:
            raise TracesInvalidError(
                f"invalid: 类别 {cls} 划分数量不符：n={n}, holdout={actual_holdout_by[cls]}, "
                f"期望 holdout={n_holdout}"
            )
        ordered = sorted(
            by_class[cls],
            key=lambda c: (hash_order_key(int(seed), c["task_id"]), c["case_id"]),
        )
        expected_holdout = {c["case_id"] for c in ordered[n - n_holdout :]}
        expected_explore = {c["case_id"] for c in ordered[: n - n_holdout]}
        if {c["case_id"] for c in holdout if f"{c.get('kind')}/{c.get('subtype')}" == cls} != expected_holdout:
            raise TracesInvalidError(f"invalid: 类别 {cls} 的 holdout 集合不符合确定性哈希划分")
        if {c["case_id"] for c in explore if f"{c.get('kind')}/{c.get('subtype')}" == cls} != expected_explore:
            raise TracesInvalidError(f"invalid: 类别 {cls} 的 explore 集合不符合确定性哈希划分")
    # manifest 计数/expected 必须与实际重算一致（不能仅信 manifest 自报值）
    mcounts = manifest.get("counts", {})
    if (
        int(mcounts.get("valid", -1)) != n_total
        or int(mcounts.get("explore", -1)) != len(explore)
        or int(mcounts.get("holdout", -1)) != len(holdout)
    ):
        raise TracesInvalidError("invalid: manifest counts 与实际冻结样本数不一致")
    for cls in CLASS_KEYS:
        rec = (mcounts.get("by_class") or {}).get(cls, {})
        if (
            int(rec.get("n", -1)) != counts[cls]
            or int(rec.get("explore", -1)) != actual_explore_by[cls]
            or int(rec.get("holdout", -1)) != actual_holdout_by[cls]
        ):
            raise TracesInvalidError(f"invalid: manifest by_class 计数与冻结样本不一致：{cls}")
    expected = manifest.get("expected", {})
    if (
        int(expected.get("explore_cases", -1)) != len(explore)
        or int(expected.get("explore_group_records", -1)) != 4 * len(explore)
        or int(expected.get("explore_paired_rows", -1)) != len(explore)
        or int(expected.get("holdout_predictions", -1)) != 0
    ):
        raise TracesInvalidError("invalid: manifest expected 与实际冻结划分不一致")
    if set(manifest.get("case_ids", {}).get("explore", [])) != set(e_cids):
        raise TracesInvalidError("invalid: explore case_id 集合与 manifest 不一致")
    if set(manifest.get("case_ids", {}).get("holdout", [])) != set(h_cids):
        raise TracesInvalidError("invalid: holdout case_id 集合与 manifest 不一致")
    if set(manifest.get("task_ids", {}).get("explore", [])) != set(e_ids):
        raise TracesInvalidError("invalid: explore task_id 集合与 manifest 不一致")
    if set(manifest.get("task_ids", {}).get("holdout", [])) != set(h_ids):
        raise TracesInvalidError("invalid: holdout task_id 集合与 manifest 不一致")
    mscale = manifest.get("scale", {})
    if bool(mscale.get("default")) != is_default or bool(mscale.get("non_default", not is_default)) == is_default:
        raise TracesInvalidError("invalid: manifest scale 标记与重算规模不一致")
    if int(mscale.get("total_valid", -1)) != n_total:
        raise TracesInvalidError("invalid: manifest scale.total_valid 与重算不一致")
    return {
        "n_total": n_total,
        "explore": len(explore),
        "holdout": len(holdout),
        "by_class": counts,
        "explore_by_class": actual_explore_by,
        "holdout_by_class": actual_holdout_by,
        "default": bool(is_default),
        "max_new_tokens": max_new_tokens,
    }


def run_evaluate(
    run_dir: str,
    research_root: str,
    *,
    split: str = "explore",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    runner=None,
    preflight: Optional[Mapping[str, Any]] = None,
) -> int:
    """在 explore 上执行四组完整答案生成与评分，输出 groups/paired/metrics/status。"""
    if split != "explore":
        raise TracesInvalidError(
            f"invalid: 只允许在 explore 上运行与选型；拒绝预测 split={split!r}（holdout 随清单交给 R1）"
        )
    if max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
        raise TracesInvalidError(
            f"invalid: 正式评估固定最多生成 {DEFAULT_MAX_NEW_TOKENS} 个新 Token，"
            f"拒绝 max_new_tokens={max_new_tokens}"
        )
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    c_dir = run / "c"
    for name in ("precheck.json", "hypotheses.md", "labels.jsonl", "explore.jsonl", "holdout.jsonl", "manifest.json"):
        if not (c_dir / name).exists():
            raise TracesError(f"缺少冻结前置文件：c/{name}")
    _refuse_existing(c_dir, ["groups.jsonl", "paired.csv", "metrics.csv", "status.json"])

    if preflight is None:
        pre, noise = load_preflight(run, root, require_b_all=True)
        tok = None
    else:
        pre = preflight["pre"]
        noise = preflight["noise"]
        tok = preflight.get("tokenizer")
    tau_kl = float(noise["tau_kl"])

    manifest = U.read_json(c_dir / "manifest.json")
    if manifest.get("run_id") != run.name:
        raise TracesInvalidError("invalid: c/manifest.json 的 run_id 与当前运行不一致")
    precheck = U.read_json(c_dir / "precheck.json")
    # 输入与脚本哈希校验（后续任何不符均拒绝执行）
    for key, rel in (
        ("precheck", "precheck.json"),
        ("hypotheses", "hypotheses.md"),
        ("labels", "labels.jsonl"),
        ("explore", "explore.jsonl"),
        ("holdout", "holdout.jsonl"),
    ):
        rec = manifest.get("hashes", {}).get(key, {})
        expected = rec.get("sha256")
        if not expected:
            raise TracesInvalidError(f"invalid: manifest 缺少 {key} 哈希")
        actual = file_sha(c_dir / rel)
        if actual != expected:
            raise TracesInvalidError(
                f"invalid: c/{rel} 与冻结哈希不一致：当前 {actual} != 记录 {expected}"
            )
    hyp_text_now = (c_dir / "hypotheses.md").read_text(encoding="utf-8")
    if manifest.get("hashes", {}).get("hypotheses_text_sha256") != sha256_text(hyp_text_now):
        raise TracesInvalidError("invalid: c/hypotheses.md 文本哈希与冻结记录不一致")
    check_script_hashes(root, manifest.get("source_sha256", {}), "evaluate")
    dataset = manifest.get("dataset", {})
    ds_path = dataset.get("resolved_path") or dataset.get("path")
    if not ds_path or not Path(ds_path).exists():
        raise TracesInvalidError(f"invalid: 冻结数据集不存在：{ds_path}")
    if file_sha(ds_path) != dataset.get("sha256"):
        raise TracesInvalidError("invalid: 冻结数据集哈希已变化")
    if dataset.get("sha256") != DATASET_SHA256:
        raise TracesInvalidError("invalid: 冻结数据集不是指定固定版本")

    # 独立重算冻结规模、类别、确定性划分与配置一致性
    explore = _read_case_rows(c_dir / "explore.jsonl")
    holdout = _read_case_rows(c_dir / "holdout.jsonl")
    frozen_scale = _validate_frozen_structure(
        explore, holdout, manifest, precheck, tau_kl, max_new_tokens
    )
    e_cids = [c["case_id"] for c in explore]
    h_cids = [c["case_id"] for c in holdout]

    # 模型执行
    tokenizer = tok
    if runner is None:
        model, tokenizer = R.load(pre["config_path"])
        cfg = pre["config"]
        info = R.describe(model, tokenizer, cfg)
        rope = R.rope_spec(model)

        def default_runner(case_row):
            return G.generate_case(
                model,
                tokenizer,
                case_row,
                rope,
                info,
                max_new_tokens=max_new_tokens,
                want_state_stats=False,
            )

        runner = default_runner
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(pre["config"].hf_id)

    t_start = time.perf_counter()
    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    diagnostic_corrections: List[Dict[str, Any]] = []
    for case in explore:
        outcome = runner(case)
        _validate_outcome(case, outcome)
        corrections = outcome.get("diagnostic_corrections") or []
        if corrections:
            if not isinstance(corrections, list):
                raise TracesInvalidError(f"invalid: {case['case_id']} diagnostic_corrections 不是列表")
            for rec in corrections:
                if not isinstance(rec, dict) or not math.isfinite(float(rec.get("final", float("nan")))):
                    raise TracesInvalidError(f"invalid: {case['case_id']} 诊断修正记录不合法")
            diagnostic_corrections.append(
                {"case_id": case["case_id"], "corrections": list(corrections)}
            )
        grows, prow = _manifest_case_row(case, outcome, tau_kl)
        group_rows.extend(grows)
        paired_rows.append(prow)
    wall_seconds = time.perf_counter() - t_start

    # 计数与防泄漏校验
    e_cid_set, h_cid_set = set(e_cids), set(h_cids)
    gkeys = [(r["case_id"], r["group"]) for r in group_rows]
    if len(group_rows) != 4 * len(explore) or len(set(gkeys)) != len(group_rows):
        raise TracesError("groups 记录数或 (case_id,group) 唯一性异常")
    if {r["case_id"] for r in group_rows} != e_cid_set:
        raise TracesError("groups 的 case_id 集合与 explore 不一致")
    if any(r["case_id"] in h_cid_set for r in group_rows):
        raise TracesError("检测到 holdout 样本预测（groups）")
    pids = [r["case_id"] for r in paired_rows]
    if len(paired_rows) != len(explore) or len(set(pids)) != len(pids):
        raise TracesError("paired 行数或 case_id 唯一性异常")
    if set(pids) != e_cid_set:
        raise TracesError("paired 的 case_id 集合与 explore 不一致")
    if any(r["case_id"] in h_cid_set for r in paired_rows):
        raise TracesError("检测到 holdout 样本预测（paired）")

    # 评分算例与指标复算
    worked = S.verify_scoring_example()
    metrics_rows = S.build_metrics_rows(paired_rows, tau_kl)

    groups_path = c_dir / "groups.jsonl"
    paired_path = c_dir / "paired.csv"
    metrics_path = c_dir / "metrics.csv"
    U.write_jsonl(groups_path, group_rows)
    U.write_csv(paired_path, paired_rows, C_PAIRED_COLUMNS)
    S.write_metrics_csv(metrics_path, metrics_rows)
    # 实际读回验证列存在且指标可独立复算
    header = Bm._read_csv_dicts(paired_path)[0].keys() if paired_rows else []
    missing_cols = [c for c in Diag.DIAGNOSTIC_COLUMNS if c not in header]
    if missing_cols:
        raise TracesError(f"paired.csv 丢失加性诊断列：{missing_cols}")
    recomputed = _recompute_metrics_from_csv(paired_path, tau_kl)
    metric_mismatches = _metrics_match(metrics_rows, recomputed)
    if metric_mismatches:
        raise TracesError(f"汇总无法从逐例记录独立复算：{metric_mismatches[:3]}")

    hyp = hypothesis_summary(paired_rows, tau_kl)
    failures = []
    if not worked["pass"]:
        failures.extend(worked["mismatches"])
    if metric_mismatches:
        failures.extend(metric_mismatches)
    status_name = "pass" if not failures else "invalid"
    status = {
        "status": status_name,
        "run_id": run.name,
        "split": split,
        "created_utc": _utc_now(),
        "tau_kl_frozen": tau_kl,
        "tau_kl_note": "旧 τKL 仅作旧 KL 指标描述性参考，不用于加性诊断显著性判定，也不参与 D0 票数。",
        "max_new_tokens": max_new_tokens,
        "frozen_scale_validation": frozen_scale,
        "diagnostic_corrections": diagnostic_corrections,
        "counts": {
            "explore_cases": len(explore),
            "group_records": len(group_rows),
            "paired_rows": len(paired_rows),
            "holdout_cases": len(holdout),
            "holdout_predictions": 0,
        },
        "hypotheses_sha256": manifest["hashes"]["hypotheses"]["sha256"],
        "hashes": {
            "manifest": file_sha(c_dir / "manifest.json"),
            "explore": file_sha(c_dir / "explore.jsonl"),
            "holdout": file_sha(c_dir / "holdout.jsonl"),
            "groups": file_sha(groups_path),
            "paired": file_sha(paired_path),
            "metrics": file_sha(metrics_path),
        },
        "source_sha256": source_hashes(root),
        "scoring_worked_example": worked,
        "metric_recomputation": {"pass": not metric_mismatches, "mismatches": metric_mismatches},
        "checks": {
            "source_traceability": True,
            "split_no_leakage": True,
            "counts_and_pairing": True,
            "holdout_predictions": 0,
            "diagnostic_columns_present": True,
        },
        "hypotheses_comparison": hyp,
        "failures": failures,
        "wall_seconds": wall_seconds,
    }
    U.write_json(c_dir / "status.json", status)
    _write_c_report(
        run, status=status, metric_rows=metrics_rows, paired_rows=paired_rows, hyp=hyp
    )
    print(
        f"EVALUATE: status={status_name} explore_cases={len(explore)} "
        f"groups={len(group_rows)} paired={len(paired_rows)} failures={len(failures)} "
        f"wall_s={wall_seconds:.1f}"
    )
    return 0 if status_name == "pass" else 1
