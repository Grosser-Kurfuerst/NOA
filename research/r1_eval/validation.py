"""Strict read-only input validation for R1-1B offline evaluation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import scoring
from .constants import (
    ALLOWED_SOURCE_RELS,
    BATCH_SPECS,
    EXPECTED_BEHAVIOR_CASES,
    EXPECTED_C_CASES,
    EXPECTED_CASE_IDS,
    EXPECTED_COUNTS,
    EXPECTED_KV_FORMAT,
    EXPECTED_KIND_COUNTS,
    EXPECTED_MAX_NEW_TOKENS,
    EXPECTED_MODEL_SHA256,
    EXPECTED_SEED,
    EXPECTED_TOTAL_BUDGET_SECONDS,
    EXPECTED_YUUKA_COMMIT,
    GDN_HEADS_PER_CASE,
    GDN_HEADS_PER_LAYER,
    PLAN_SHA256_FILE,
    RECURRENT_LAYERS,
    SELFCHECK_STATUS_REL,
    SOURCE_MANIFEST_FILE,
    THRESHOLDS_REL,
    VERIFY_RECOMPUTED_ATOL,
    VERIFY_RECOMPUTED_FIELDS,
)
from .errors import EvalBlockedError, EvalInvalidError

CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GROUPS = ("A", "B", "C", "D")


def _sha256_text_reject_constant(value: str) -> Any:
    raise EvalInvalidError(f"JSON 含非标准数值常量：{value}")


def strict_json_loads(text: str, what: str) -> Any:
    try:
        return json.loads(text, parse_constant=_sha256_text_reject_constant)
    except EvalInvalidError:
        raise
    except Exception as exc:
        raise EvalInvalidError(f"{what}: JSON 解析失败：{exc}") from exc


def read_json(path: Path, what: Optional[str] = None) -> Any:
    what = what or str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EvalBlockedError(f"{what}: 文件不存在：{path}") from exc
    except OSError as exc:
        raise EvalInvalidError(f"{what}: 读取失败：{exc}") from exc
    return strict_json_loads(text, what)


def read_jsonl(path: Path, what: Optional[str] = None) -> List[Any]:
    what = what or str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EvalBlockedError(f"{what}: 文件不存在：{path}") from exc
    except OSError as exc:
        raise EvalInvalidError(f"{what}: 读取失败：{exc}") from exc
    rows: List[Any] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise EvalInvalidError(f"{what}: 第 {idx} 行为空")
        rows.append(strict_json_loads(line, f"{what}:{idx}"))
    return rows


def read_text_lines(path: Path, what: Optional[str] = None) -> List[str]:
    what = what or str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EvalBlockedError(f"{what}: 文件不存在：{path}") from exc
    except OSError as exc:
        raise EvalInvalidError(f"{what}: 读取失败：{exc}") from exc
    lines = text.splitlines()
    if not lines:
        raise EvalInvalidError(f"{what}: 文件为空")
    if any(not line.strip() for line in lines):
        raise EvalInvalidError(f"{what}: 存在空行")
    return lines


def read_csv_rows(path: Path, what: Optional[str] = None) -> Tuple[List[str], List[Dict[str, str]]]:
    what = what or str(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise EvalBlockedError(f"{what}: 文件不存在：{path}") from exc
    except OSError as exc:
        raise EvalInvalidError(f"{what}: 读取失败：{exc}") from exc
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise EvalInvalidError(f"{what}: CSV 缺少表头")
    rows = list(reader)
    for idx, row in enumerate(rows, start=2):
        if None in row:
            raise EvalInvalidError(f"{what}: 第 {idx} 行列数多于表头")
        if any(v is None for v in row.values()):
            raise EvalInvalidError(f"{what}: 第 {idx} 行列数少于表头")
    return list(reader.fieldnames), rows


def sha256_file(path: Path, what: Optional[str] = None) -> str:
    what = what or str(path)
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except FileNotFoundError as exc:
        raise EvalBlockedError(f"{what}: 文件不存在：{path}") from exc
    except OSError as exc:
        raise EvalInvalidError(f"{what}: 读取失败：{exc}") from exc
    return h.hexdigest()


def reject_holdout_path(path: Path | str, what: str) -> None:
    """Reject a path lexically before any filesystem access."""
    text = str(path)
    parts = Path(text).parts
    if any("holdout" in part.lower() for part in parts):
        raise EvalInvalidError(f"{what}: 禁止接触留出集路径：{text}")


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise EvalInvalidError(message)


def _resolve_contained_file(root: Path, rel: str, what: str) -> Path:
    reject_holdout_path(rel, what)
    reject_holdout_path(root, what)
    rel_path = Path(rel)
    _require(not rel_path.is_absolute(), f"{what}: 路径必须为相对路径：{rel}")
    _require(".." not in rel_path.parts, f"{what}: 路径不得包含 ..：{rel}")
    path = root / rel_path
    reject_holdout_path(path, what)
    if not path.exists():
        raise EvalBlockedError(f"{what}: 文件不存在：{path}")
    _require(path.is_file(), f"{what}: 不是常规文件：{path}")
    root_real = Path(os.path.realpath(root))
    path_real = Path(os.path.realpath(path))
    reject_holdout_path(path_real, what)
    _require(path_real == root_real / rel_path, f"{what}: 符号链接/真实路径越界：{path}")
    return path


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise EvalInvalidError(f"{what}: 不是数值：{value!r}")
    if isinstance(value, str):
        try:
            out = float(value)
        except ValueError as exc:
            raise EvalInvalidError(f"{what}: 不是数值：{value!r}") from exc
    elif isinstance(value, (int, float)):
        out = float(value)
    else:
        raise EvalInvalidError(f"{what}: 不是数值：{value!r}")
    if not math.isfinite(out):
        raise EvalInvalidError(f"{what}: 非有限值：{value!r}")
    return out


def raw_family(raw: Mapping[str, Any]) -> str:
    value = raw.get("family")
    if value:
        return str(value)
    source = raw.get("source") or {}
    if isinstance(source, Mapping) and source.get("family"):
        return str(source["family"])
    return ""


def raw_direction(raw: Mapping[str, Any]) -> str:
    value = raw.get("direction")
    if value:
        return str(value)
    source = raw.get("source") or {}
    if isinstance(source, Mapping) and source.get("direction"):
        return str(source["direction"])
    return ""


def expected_mode(raw: Mapping[str, Any]) -> str:
    cid = str(raw.get("case_id", ""))
    if raw.get("kind") == "BEHAVIOR" or cid.startswith("c-"):
        return "generate"
    return "probe"


def _validate_plan_sha_file(run_root: Path, plan_path: Path) -> None:
    sha_path = run_root / PLAN_SHA256_FILE
    if not sha_path.exists():
        return
    _require(sha_path.is_file(), f"{PLAN_SHA256_FILE} 不是常规文件")
    lines = read_text_lines(sha_path, PLAN_SHA256_FILE)
    _require(len(lines) == 1, f"{PLAN_SHA256_FILE} 必须为单行")
    parts = lines[0].split()
    _require(bool(parts) and bool(SHA256_RE.fullmatch(parts[0])),
             f"{PLAN_SHA256_FILE} 格式非法")
    actual = sha256_file(plan_path, "frozen plan")
    _require(parts[0] == actual, f"{PLAN_SHA256_FILE} 与 frozen plan 实际 SHA-256 不一致")


def load_frozen_plan(run_root: Path) -> Dict[str, Any]:
    run_root = Path(run_root)
    reject_holdout_path(run_root, "run_root")
    if not run_root.exists():
        raise EvalBlockedError(f"run_root 不存在：{run_root}")
    _require(run_root.is_dir(), f"run_root 不是目录：{run_root}")
    plan_path = run_root / "r1-1b-frozen-plan.json"
    reject_holdout_path(plan_path, "frozen_plan")
    plan = read_json(plan_path, "r1-1b-frozen-plan.json")
    _require(isinstance(plan, dict), "frozen plan 必须是 JSON 对象")
    _validate_plan_sha_file(run_root, plan_path)
    _require(plan.get("run_id") == run_root.name, "frozen plan run_id 与目录名不一致")
    source_sha = plan.get("source_sha256")
    _require(isinstance(source_sha, str) and bool(SHA256_RE.fullmatch(source_sha)),
             "frozen plan source_sha256 非法")
    _require(plan.get("yuuka_commit") == EXPECTED_YUUKA_COMMIT, "frozen plan yuuka_commit 不符")
    _require(plan.get("kv_format") == EXPECTED_KV_FORMAT, "frozen plan kv_format 不是 f16")
    _require(plan.get("share_prefix") is False, "frozen plan share_prefix 必须为 false")
    _require(plan.get("seed") == EXPECTED_SEED, "frozen plan seed 必须为 42")
    _require(plan.get("max_new_tokens") == EXPECTED_MAX_NEW_TOKENS,
             "frozen plan max_new_tokens 必须为 32")
    _require(plan.get("total_budget_seconds") == EXPECTED_TOTAL_BUDGET_SECONDS,
             "frozen plan total_budget_seconds 必须为 36000")
    if "mode" in plan:
        _require(plan.get("mode") == "auto", "frozen plan mode 必须为 auto")
    if "state_stats" in plan:
        _require(plan.get("state_stats") is True, "frozen plan state_stats 必须为 true")
    batches = plan.get("batches")
    _require(isinstance(batches, list) and len(batches) == len(BATCH_SPECS),
             "frozen plan batches 数量不符")
    for got, want in zip(batches, BATCH_SPECS):
        _require(isinstance(got, dict), "frozen plan batch 必须是对象")
        _require(got.get("name") == want["name"], f"batch name 不符：{got.get('name')}")
        _require(got.get("source") == want["source"], f"{want['name']}: source 不符")
        _require(got.get("mode") == want["mode"], f"{want['name']}: mode 不符")
        _require(list(got.get("case_ids") or []) == list(want["case_ids"]),
                 f"{want['name']}: case_ids 顺序/集合不符")
    _require(list(plan.get("case_ids") or []) == list(EXPECTED_CASE_IDS),
             "frozen plan case_ids 顺序/集合不符")
    sources = plan.get("sources")
    _require(isinstance(sources, list) and len(sources) == len(ALLOWED_SOURCE_RELS),
             "frozen plan sources 数量不符")
    seen: Dict[str, str] = {}
    for item in sources:
        _require(isinstance(item, dict), "frozen plan source 项必须是对象")
        rel = item.get("path")
        digest = item.get("sha256")
        _require(rel in ALLOWED_SOURCE_RELS, f"frozen plan 含未允许来源：{rel!r}")
        _require(isinstance(digest, str) and bool(SHA256_RE.fullmatch(digest)),
                 f"{rel}: source sha256 非法")
        _require(rel not in seen, f"frozen plan source 重复：{rel}")
        seen[str(rel)] = digest
    _require(set(seen) == set(ALLOWED_SOURCE_RELS), "frozen plan sources 未覆盖五个允许文件")
    model = plan.get("model")
    _require(isinstance(model, dict), "frozen plan model 缺失")
    _require(model.get("sha256") == EXPECTED_MODEL_SHA256,
             "frozen plan model.sha256 与冻结 4B 权重 SHA-256 不一致")
    source_manifest_path = _resolve_contained_file(
        run_root, SOURCE_MANIFEST_FILE, SOURCE_MANIFEST_FILE
    )
    source_manifest_sha = sha256_file(source_manifest_path, SOURCE_MANIFEST_FILE)
    _require(source_manifest_sha == source_sha,
             "frozen plan source_sha256 与 source-sha256.txt SHA-256 不一致")
    plan["_source_sha_map"] = seen
    return plan


def load_raw_cases(r0_root: Path, plan: Mapping[str, Any]) -> Dict[str, Any]:
    r0_root = Path(r0_root)
    reject_holdout_path(r0_root, "r0_run_root")
    if not r0_root.exists():
        raise EvalBlockedError(f"r0_run_root 不存在：{r0_root}")
    _require(r0_root.is_dir(), f"r0_run_root 不是目录：{r0_root}")
    plan_hashes = plan.get("_source_sha_map")
    _require(isinstance(plan_hashes, dict), "plan 缺少来源哈希")
    raw_rows: Dict[str, Dict[str, Any]] = {}
    raw_lines: Dict[str, str] = {}
    source_hashes: Dict[str, str] = {}
    source_rows_seen: Dict[str, int] = {}
    for batch in BATCH_SPECS:
        rel = str(batch["source"])
        path = _resolve_contained_file(r0_root, rel, f"raw source {rel}")
        digest = sha256_file(path, rel)
        _require(digest == plan_hashes.get(rel), f"{rel}: 源文件 SHA-256 与冻结计划不一致")
        source_hashes[rel] = digest
        lines = read_text_lines(path, rel)
        source_rows_seen[rel] = len(lines)
        by_id: Dict[str, Tuple[Dict[str, Any], str]] = {}
        for idx, line in enumerate(lines, start=1):
            obj = strict_json_loads(line, f"{rel}:{idx}")
            _require(isinstance(obj, dict), f"{rel}:{idx}: 行不是 JSON 对象")
            cid = obj.get("case_id")
            _require(isinstance(cid, str) and bool(CASE_ID_RE.fullmatch(cid)),
                     f"{rel}:{idx}: case_id 非法")
            _require(cid not in by_id, f"{rel}: 源文件存在重复 case_id：{cid}")
            _require(obj.get("split") == "explore", f"{rel}:{idx}: split 不是 explore")
            _require(isinstance(obj.get("task_id"), str) and obj["task_id"],
                     f"{rel}:{idx}: task_id 为空")
            by_id[cid] = (obj, line)
        for cid in batch["case_ids"]:
            _require(cid in by_id, f"{rel}: 缺少冻结 case_id：{cid}")
            if cid in raw_rows:
                raise EvalInvalidError(f"跨来源重复 case_id：{cid}")
            obj, line = by_id[str(cid)]
            raw_rows[cid] = obj
            raw_lines[cid] = line
    _require(list(raw_rows) == list(EXPECTED_CASE_IDS), "冻结 17 例顺序或集合不符")
    kind_counts: Dict[str, int] = {}
    for row in raw_rows.values():
        kind = str(row.get("kind", ""))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    _require(kind_counts == EXPECTED_KIND_COUNTS,
             f"冻结样本文本语义计数不符：{kind_counts}")
    return {
        "rows": raw_rows,
        "raw_lines": raw_lines,
        "source_hashes": source_hashes,
        "source_rows_seen": source_rows_seen,
    }


def validate_batch_gate(status_obj: Any, verify_obj: Any, batch_name: str) -> Dict[str, Any]:
    _require(isinstance(status_obj, dict), f"{batch_name}: status.json 不是对象")
    _require(status_obj.get("status") == "pass",
             f"{batch_name}: status={status_obj.get('status')!r}，拒绝评分")
    _require(status_obj.get("failures") == [],
             f"{batch_name}: status.failures 非空，拒绝评分")
    _require(isinstance(verify_obj, dict), f"{batch_name}: verify 结果不是对象")
    _require(verify_obj.get("status") == "pass",
             f"{batch_name}: verify status={verify_obj.get('status')!r}，拒绝评分")
    mismatches = verify_obj.get("mismatches")
    _require(mismatches == [], f"{batch_name}: verify mismatches 非空，拒绝评分")
    checks = verify_obj.get("checks")
    _require(isinstance(checks, dict) and bool(checks), f"{batch_name}: verify checks 缺失")
    false_checks = sorted(k for k, v in checks.items() if v is not True)
    _require(not false_checks, f"{batch_name}: verify checks 未全通过：{false_checks}")
    return {
        "status": status_obj.get("status"),
        "verify_status": verify_obj.get("status"),
        "verify_check_count": len(checks),
        "verify_mismatch_count": len(mismatches),
    }


def validate_manifest(manifest: Any, plan: Mapping[str, Any], batch: Mapping[str, Any]) -> None:
    name = str(batch["name"])
    _require(isinstance(manifest, dict), f"{name}: manifest 不是对象")
    _require(manifest.get("run_id") == plan["run_id"], f"{name}: manifest.run_id 不符")
    _require(manifest.get("stage") == "run", f"{name}: manifest.stage 不是 run")
    _require(manifest.get("kv_format") == EXPECTED_KV_FORMAT, f"{name}: kv_format 不符")
    _require(manifest.get("seed") == EXPECTED_SEED, f"{name}: seed 不符")
    _require(manifest.get("max_new_tokens") == EXPECTED_MAX_NEW_TOKENS,
             f"{name}: max_new_tokens 不符")
    _require(manifest.get("share_prefix") is False, f"{name}: share_prefix 不是 false")
    _require(manifest.get("state_stats") is True, f"{name}: state_stats 不是 true")
    if "mode" in manifest:
        _require(manifest.get("mode") == "auto", f"{name}: manifest.mode 不是 auto")
    _require(manifest.get("noa_source_sha256") == plan["source_sha256"],
             f"{name}: manifest.noa_source_sha256 不符")
    _require(manifest.get("yuuka_commit") == EXPECTED_YUUKA_COMMIT,
             f"{name}: manifest.yuuka_commit 不符")
    cases = manifest.get("cases")
    _require(isinstance(cases, dict), f"{name}: manifest.cases 缺失")
    _require(list(cases.get("case_ids") or []) == list(batch["case_ids"]),
             f"{name}: manifest.cases.case_ids 不符")
    _require(cases.get("count") == len(batch["case_ids"]), f"{name}: manifest.cases.count 不符")
    rel = str(batch["source"])
    _require(cases.get("sha256") == plan["_source_sha_map"].get(rel),
             f"{name}: manifest.cases.sha256 与冻结计划不符")
    reject_holdout_path(str(cases.get("path", "")), f"{name}: manifest.cases.path")
    _require(manifest.get("thresholds") is not None, f"{name}: manifest.thresholds 缺失")
    tokenizer = manifest.get("tokenizer")
    _require(isinstance(tokenizer, dict), f"{name}: manifest.tokenizer 缺失")
    eos = tokenizer.get("eos")
    _require(_is_int(eos) and eos >= 0, f"{name}: manifest tokenizer.eos 非法")
    model = manifest.get("model")
    _require(isinstance(model, dict), f"{name}: manifest.model 缺失")
    _require(isinstance(model.get("sha256"), str) and bool(SHA256_RE.fullmatch(model["sha256"])),
             f"{name}: manifest model.sha256 非法")
    _require(model.get("sha256") == EXPECTED_MODEL_SHA256,
             f"{name}: manifest model.sha256 与冻结 4B 权重 SHA-256 不一致")


def _validate_thresholds_binding(
    run_root: Path,
    manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
    batch_name: str,
) -> None:
    thresholds = manifest.get("thresholds")
    _require(isinstance(thresholds, dict), f"{batch_name}: manifest.thresholds 不是对象")
    raw_path = thresholds.get("path")
    got_sha = thresholds.get("sha256")
    _require(isinstance(raw_path, str) and raw_path,
             f"{batch_name}: manifest.thresholds.path 非法")
    _require(isinstance(got_sha, str) and bool(SHA256_RE.fullmatch(got_sha)),
             f"{batch_name}: manifest.thresholds.sha256 非法")
    run_real = Path(os.path.realpath(run_root))
    expected_real = Path(os.path.realpath(run_root / THRESHOLDS_REL))
    raw_path_obj = Path(raw_path)
    candidate = raw_path_obj if raw_path_obj.is_absolute() else (run_root / raw_path_obj)
    candidate_real = Path(os.path.realpath(candidate))
    _require(
        candidate_real == expected_real and run_real in expected_real.parents,
        f"{batch_name}: manifest.thresholds.path 必须指向本轮 RUN_ROOT/{THRESHOLDS_REL}",
    )
    th_path = _resolve_contained_file(run_root, THRESHOLDS_REL, "thresholds")
    _require(sha256_file(th_path, "thresholds") == got_sha,
             f"{batch_name}: thresholds sha256 与实际文件不一致")
    th_obj = read_json(th_path, "thresholds")
    _require(isinstance(th_obj, dict), "thresholds 不是对象")
    _require(th_obj.get("noa_source_sha256") == plan["source_sha256"],
             "thresholds.noa_source_sha256 与 frozen plan 不一致")
    _require(th_obj.get("model_sha256") == EXPECTED_MODEL_SHA256,
             "thresholds.model_sha256 与冻结 4B 权重 SHA-256 不一致")
    sc_path = _resolve_contained_file(run_root, SELFCHECK_STATUS_REL, "selfcheck status")
    sc_obj = read_json(sc_path, "selfcheck status")
    _require(isinstance(sc_obj, dict), "selfcheck status 不是对象")
    _require(sc_obj.get("status") == "pass" and sc_obj.get("failures") == [],
             f"selfcheck-f16 未通过或 failures 非空：status={sc_obj.get('status')!r}")


def _validate_batch_hash_chain(
    batch_dir: Path,
    manifest: Mapping[str, Any],
    status_obj: Mapping[str, Any],
    batch_name: str,
) -> None:
    actual: Dict[str, str] = {}
    for p in sorted(batch_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(batch_dir).as_posix()
        if rel in ("manifest.json", "status.json"):
            continue
        reject_holdout_path(rel, f"{batch_name}: artifact")
        actual[rel] = sha256_file(p, f"{batch_name}:{rel}")
    declared = manifest.get("artifact_sha256")
    _require(isinstance(declared, dict), f"{batch_name}: manifest.artifact_sha256 缺失")
    _require(set(declared) == set(actual),
             f"{batch_name}: manifest.artifact_sha256 文件集合与实际不一致")
    for rel, digest in actual.items():
        _require(declared.get(rel) == digest,
                 f"{batch_name}: manifest.artifact_sha256 不匹配：{rel}")
    status_art = status_obj.get("artifacts")
    _require(isinstance(status_art, dict), f"{batch_name}: status.artifacts 缺失")
    expected_status = dict(actual)
    expected_status["manifest.json"] = sha256_file(
        batch_dir / "manifest.json", f"{batch_name}:manifest.json"
    )
    _require(set(status_art) == set(expected_status),
             f"{batch_name}: status.artifacts 文件集合与实际不一致")
    for rel, digest in expected_status.items():
        _require(status_art.get(rel) == digest,
                 f"{batch_name}: status.artifacts 不匹配：{rel}")


def validate_verify_recomputed(
    verify_obj: Mapping[str, Any],
    paired_rows: Sequence[Mapping[str, Any]],
    case_ids: Sequence[str],
    batch_name: str,
    *,
    require_replay_consistency: bool = True,
) -> None:
    recomputed = verify_obj.get("recomputed")
    _require(isinstance(recomputed, dict) and bool(recomputed),
             f"{batch_name}: verify.recomputed 缺失或为空")
    _require(set(recomputed) == set(case_ids),
             f"{batch_name}: verify.recomputed case_id 集合与当前批次不一致")
    by_id = {str(r["case_id"]): r for r in paired_rows}
    for cid in case_ids:
        entry = recomputed.get(cid)
        _require(isinstance(entry, dict),
                 f"{batch_name}: verify.recomputed[{cid}] 不是对象")
        row = by_id.get(str(cid))
        _require(isinstance(row, dict), f"{batch_name}: verify 未知 case_id：{cid}")
        for field in VERIFY_RECOMPUTED_FIELDS:
            _require(field in entry and field in row,
                     f"{batch_name}: verify.recomputed[{cid}] 缺少 {field}")
            got = _finite_number(entry[field], f"{batch_name}:{cid}.{field}")
            want = _finite_number(row[field], f"{batch_name}:paired.{cid}.{field}")
            _require(abs(got - want) <= VERIFY_RECOMPUTED_ATOL,
                     f"{batch_name}: verify.recomputed[{cid}].{field} 与 paired.csv 不一致")
        neg = entry.get("negative_clamps")
        _require(_is_int(neg) and neg == row["negative_clamps"],
                 f"{batch_name}: verify.recomputed[{cid}].negative_clamps 不一致")
    if require_replay_consistency and batch_name == "run-distance":
        checks = verify_obj.get("checks") or {}
        _require(checks.get("replay_consistency") is True,
                 f"{batch_name}: verify.checks.replay_consistency 未通过")


def _validate_cases_output(
    lines: Sequence[str],
    raw_info: Mapping[str, Any],
    batch: Mapping[str, Any],
) -> None:
    name = str(batch["name"])
    expected_ids = list(batch["case_ids"])
    _require(len(lines) == len(expected_ids),
             f"{name}: cases.jsonl 行数 {len(lines)} != {len(expected_ids)}")
    got_ids: List[str] = []
    for idx, (line, expected_cid) in enumerate(zip(lines, expected_ids), start=1):
        obj = strict_json_loads(line, f"{name}:cases.jsonl:{idx}")
        _require(isinstance(obj, dict), f"{name}:cases.jsonl:{idx}: 不是对象")
        cid = obj.get("case_id")
        got_ids.append(str(cid))
        _require(cid == expected_cid,
                 f"{name}:cases.jsonl:{idx}: 顺序/ID 不符：{cid!r} != {expected_cid!r}")
        raw_obj = raw_info["rows"].get(expected_cid)
        raw_line = raw_info["raw_lines"].get(expected_cid)
        _require(obj == raw_obj, f"{name}: cases.jsonl 内容与冻结原始行不一致：{expected_cid}")
        _require(line == raw_line, f"{name}: cases.jsonl 原始行字节不一致：{expected_cid}")
    _require(got_ids == expected_ids, f"{name}: cases.jsonl 顺序不符")


def validate_groups(
    rows: Sequence[Mapping[str, Any]],
    raw_rows: Mapping[str, Mapping[str, Any]],
    case_ids: Sequence[str],
    manifest: Mapping[str, Any],
) -> Dict[str, Any]:
    expected_by_case: Dict[str, Tuple[str, str]] = {}
    for cid in case_ids:
        raw = raw_rows[cid]
        expected_by_case[cid] = (str(raw["task_id"]), expected_mode(raw))
    _require(len(rows) == 4 * len(case_ids),
             f"groups 行数 {len(rows)} != {4 * len(case_ids)}")
    seen: set = set()
    generated_rows = 0
    for idx, row in enumerate(rows):
        _require(isinstance(row, dict), f"groups[{idx}] 不是对象")
        cid = row.get("case_id")
        _require(cid in expected_by_case, f"groups[{idx}] 未知 case_id：{cid!r}")
        group = row.get("group")
        _require(group in GROUPS, f"groups[{idx}] 未知组别：{group!r}")
        key = (str(cid), str(group))
        _require(key not in seen, f"groups 重复键：{key}")
        seen.add(key)
        task_id, mode = expected_by_case[str(cid)]
        _require(row.get("task_id") == task_id, f"groups{key}: task_id 不符")
        _require(row.get("kind") == raw_rows[str(cid)].get("kind"), f"groups{key}: kind 不符")
        _require(row.get("mode") == mode, f"groups{key}: mode={row.get('mode')!r} 期望 {mode}")
        _require(row.get("error") == "", f"groups{key}: error 非空：{row.get('error')!r}")
        generated = row.get("generated")
        _require(isinstance(generated, bool), f"groups{key}: generated 必须是布尔值")
        _require(generated == (mode == "generate"),
                 f"groups{key}: generated={generated} 与 mode={mode} 不符")
        kl = _finite_number(row.get("kl"), f"groups{key}.kl")
        kl_same = _finite_number(row.get("kl_A_to_g"), f"groups{key}.kl_A_to_g")
        _require(kl >= -1e-12, f"groups{key}: kl 为负：{kl}")
        _require(abs(kl - kl_same) <= 1e-12, f"groups{key}: kl 与 kl_A_to_g 不一致")
        if group == "A":
            _require(kl == 0.0, f"groups{key}: A 组 kl 必须为 0")
            _require(row.get("top1_mismatch") == 0, f"groups{key}: A 组 top1_mismatch 必须为 0")
        _require(row.get("top1_mismatch") in (0, 1), f"groups{key}: top1_mismatch 非 0/1")
        first = row.get("first_token_id")
        _require(_is_int(first) and first >= 0, f"groups{key}: first_token_id 非法")
        _require(_is_int(row.get("preferred_token_A")) and row["preferred_token_A"] >= 0,
                 f"groups{key}: preferred_token_A 非法")
        for tkey in ("question_start_position", "kv_len_after_probe", "state_pos_after",
                     "probe_s", "restore_s", "generate_s"):
            _finite_number(row.get(tkey), f"groups{key}.{tkey}")
        _require(row.get("question_start_position") >= 0, f"groups{key}: question_start_position 为负")
        gen_ids = row.get("generated_ids")
        ans_ids = row.get("answer_ids")
        _require(isinstance(gen_ids, list), f"groups{key}: generated_ids 不是数组")
        _require(isinstance(ans_ids, list), f"groups{key}: answer_ids 不是数组")
        _require(all(_is_int(x) for x in gen_ids), f"groups{key}: generated_ids 含非整数")
        _require(all(_is_int(x) for x in ans_ids), f"groups{key}: answer_ids 含非整数")
        text = row.get("text")
        _require(isinstance(text, str), f"groups{key}: text 不是字符串")
        if mode == "probe":
            _require(gen_ids == [] and ans_ids == [], f"groups{key}: probe 不得含生成 IDs")
            _require(row.get("generated_tokens") == 0, f"groups{key}: probe generated_tokens 非 0")
            _require(row.get("answer_tokens") == 0, f"groups{key}: probe answer_tokens 非 0")
            _require(row.get("eos_hit") is False, f"groups{key}: probe eos_hit 非 false")
            _require(row.get("stop_reason") == "", f"groups{key}: probe stop_reason 非空")
            _require(text == "", f"groups{key}: probe text 非空")
        else:
            scoring.validate_generation_fields(row, f"groups{key}")
            generated_rows += 1
            _require(row["generated_tokens"] == len(gen_ids),
                     f"groups{key}: generated_tokens 与 generated_ids 不一致")
            _require(row["answer_tokens"] == len(ans_ids),
                     f"groups{key}: answer_tokens 与 answer_ids 不一致")
            expected_ans = gen_ids[:-1] if row["eos_hit"] else list(gen_ids)
            _require(ans_ids == expected_ans, f"groups{key}: answer_ids 与 EOS 语义不一致")
            _require(first == gen_ids[0], f"groups{key}: first_token_id 与首生成 Token 不一致")
            eos = int(manifest["tokenizer"]["eos"])
            if row["eos_hit"]:
                _require(gen_ids[-1] == eos, f"groups{key}: eos_hit 但末 Token 不是 EOS={eos}")
    expected_keys = {(cid, g) for cid in case_ids for g in GROUPS}
    _require(seen == expected_keys, "groups 用例×四组集合不完整或有多余")
    _require(generated_rows == 4 * sum(1 for cid in case_ids if expected_by_case[cid][1] == "generate"),
             "groups 生成组记录数不符")
    return {"group_rows": len(rows), "generated_group_rows": generated_rows}


def validate_paired(
    rows: Sequence[Mapping[str, Any]],
    raw_rows: Mapping[str, Mapping[str, Any]],
    case_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    _require(len(rows) == len(case_ids), f"paired 行数 {len(rows)} != {len(case_ids)}")
    required = (
        "task_id", "case_id", "kind", "delta", "d", "position", "family", "direction",
        "split", "kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B", "top1_C", "top1_D",
        "preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D",
        "kv_increment", "rec_increment", "joint_increment", "M_KV", "M_S", "interaction",
        "G", "kv_restore_delta", "kl_D_to_add", "kl_A_to_add", "negative_clamps",
        "question_start_position", "error",
    )
    numeric_cols = (
        "kl_A", "kl_B", "kl_C", "kl_D", "kv_increment", "rec_increment",
        "joint_increment", "M_KV", "M_S", "interaction", "G", "kv_restore_delta",
        "kl_D_to_add", "kl_A_to_add",
    )
    seen: set = set()
    parsed: List[Dict[str, Any]] = []
    for idx, src_row in enumerate(rows):
        _require(isinstance(src_row, dict), f"paired[{idx}] 不是对象")
        for col in required:
            _require(col in src_row, f"paired[{idx}] 缺少列 {col}")
        cid = str(src_row["case_id"])
        _require(cid in raw_rows, f"paired[{idx}] 未知 case_id：{cid}")
        _require(cid not in seen, f"paired 重复 case_id：{cid}")
        seen.add(cid)
        raw = raw_rows[cid]
        _require(str(src_row["task_id"]) == str(raw["task_id"]), f"paired[{cid}]: task_id 不符")
        _require(str(src_row["kind"]) == str(raw["kind"]), f"paired[{cid}]: kind 不符")
        _require(int(src_row["delta"]) == int(raw["delta"]), f"paired[{cid}]: delta 不符")
        _require(int(src_row["d"]) == int(raw["d"]), f"paired[{cid}]: d 不符")
        _require(str(src_row["position"]) == str(raw["position"]), f"paired[{cid}]: position 不符")
        _require(str(src_row["family"]) == raw_family(raw), f"paired[{cid}]: family 不符")
        _require(str(src_row["direction"]) == raw_direction(raw), f"paired[{cid}]: direction 不符")
        _require(src_row["split"] == "explore", f"paired[{cid}]: split 不是 explore")
        _require(src_row["error"] == "", f"paired[{cid}]: error 非空")
        for col in numeric_cols:
            _finite_number(src_row[col], f"paired[{cid}].{col}")
        _require(float(src_row["kl_A"]) == 0.0, f"paired[{cid}]: kl_A 非零")
        for g in GROUPS:
            _require(src_row[f"top1_{g}"] in (0, 1, "0", "1"),
                     f"paired[{cid}]: top1_{g} 非 0/1")
            pref = int(src_row[f"preferred_token_{g}"])
            _require(pref >= 0, f"paired[{cid}]: preferred_token_{g} 为负")
        neg = src_row["negative_clamps"]
        _require(str(neg).isdigit(), f"paired[{cid}]: negative_clamps 非法：{neg!r}")
        kl = {g: float(src_row[f"kl_{g}"]) for g in GROUPS}
        gval = float(src_row["G"])
        _require(abs(gval - (kl["D"] - kl["C"])) <= 1e-9,
                 f"paired[{cid}]: G 不等于 kl_D-kl_C")
        _require(abs(gval - float(src_row["kv_restore_delta"])) <= 1e-9,
                 f"paired[{cid}]: G 与 kv_restore_delta 不一致")
        for inc, name in (
            (kl["B"] - kl["A"], "kv_increment"),
            (kl["C"] - kl["A"], "rec_increment"),
            (kl["D"] - kl["A"], "joint_increment"),
            (kl["D"] - kl["B"] - kl["C"] + kl["A"], "interaction"),
            (((kl["B"] - kl["A"]) + (kl["D"] - kl["C"])) / 2.0, "M_KV"),
            (((kl["C"] - kl["A"]) + (kl["D"] - kl["B"])) / 2.0, "M_S"),
        ):
            _require(abs(float(src_row[name]) - inc) <= 1e-9,
                     f"paired[{cid}]: {name} 与 KL 不一致")
        for col in ("kl_D_to_add", "kl_A_to_add"):
            _require(float(src_row[col]) >= -1e-12, f"paired[{cid}]: {col} 为负")
        row = {k: v for k, v in src_row.items()}
        for col in numeric_cols:
            row[col] = float(src_row[col])
        for g in GROUPS:
            row[f"top1_{g}"] = int(src_row[f"top1_{g}"])
            row[f"preferred_token_{g}"] = int(src_row[f"preferred_token_{g}"])
        row["delta"] = int(src_row["delta"])
        row["d"] = int(src_row["d"])
        row["negative_clamps"] = int(neg)
        row["question_start_position"] = int(src_row["question_start_position"])
        parsed.append(row)
    _require(seen == set(case_ids), "paired case_id 集合不完整或有多余")
    return parsed


def validate_states(
    rows: Sequence[Mapping[str, Any]],
    raw_rows: Mapping[str, Mapping[str, Any]],
    case_ids: Sequence[str],
    manifest: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    expected_total = len(case_ids) * EXPECTED_COUNTS["state_rows_per_case"]
    _require(len(rows) == expected_total,
             f"states 行数 {len(rows)} != {expected_total}")
    required = ("case_id", "task_id", "kind", "distance", "model", "kv_format",
                "channel", "layer", "head", "num", "den", "rel")
    seen: set = set()
    by_case: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in case_ids}
    layer_sets: Dict[str, set] = {}
    parsed: List[Dict[str, Any]] = []
    model_name = Path(str((manifest.get("model") or {}).get("path", ""))).name
    for idx, src in enumerate(rows):
        _require(isinstance(src, dict), f"states[{idx}] 不是对象")
        for col in required:
            _require(col in src, f"states[{idx}] 缺少列 {col}")
        cid = str(src["case_id"])
        _require(cid in raw_rows, f"states[{idx}] 未知 case_id：{cid}")
        raw = raw_rows[cid]
        _require(str(src["task_id"]) == str(raw["task_id"]), f"states[{idx}] task_id 不符")
        _require(str(src["kind"]) == str(raw["kind"]), f"states[{idx}] kind 不符")
        dist = int(src["distance"])
        _require(dist == int(raw["d"]), f"states[{idx}] distance 与样本 d 不符")
        _require(str(src["kv_format"]) == EXPECTED_KV_FORMAT, f"states[{idx}] kv_format 不符")
        if model_name:
            _require(str(src["model"]) == model_name, f"states[{idx}] model 名不符")
        channel = src["channel"]
        _require(channel in ("gdn", "conv"), f"states[{idx}] channel 非法")
        layer = int(src["layer"])
        head = int(src["head"])
        _require(layer >= 0, f"states[{idx}] layer 为负")
        key = (cid, channel, layer, head)
        _require(key not in seen, f"states 重复主键：{key}")
        seen.add(key)
        num = _finite_number(src["num"], f"states[{idx}].num")
        den = _finite_number(src["den"], f"states[{idx}].den")
        rel = _finite_number(src["rel"], f"states[{idx}].rel")
        _require(num >= 0.0 and den >= 0.0 and rel >= 0.0, f"states[{idx}] 存在负值")
        expected_rel = num / max(den, 1e-8)
        _require(abs(rel - expected_rel) <= 1e-6 * max(1.0, abs(expected_rel)),
                 f"states[{idx}] rel 与 num/den 不一致")
        if channel == "gdn":
            _require(0 <= head < GDN_HEADS_PER_LAYER, f"states[{idx}] GDN head 越界")
        else:
            _require(head == -1, f"states[{idx}] Conv head 必须为 -1")
        row = {
            "case_id": cid,
            "task_id": str(src["task_id"]),
            "kind": str(src["kind"]),
            "distance": dist,
            "channel": str(channel),
            "layer": layer,
            "head": head,
            "num": num,
            "den": den,
            "rel": rel,
        }
        parsed.append(row)
        by_case[cid].append(row)
    for cid in case_ids:
        items = by_case[cid]
        _require(len(items) == EXPECTED_COUNTS["state_rows_per_case"],
                 f"{cid}: 状态记录数 {len(items)} != 792")
        gdn = [r for r in items if r["channel"] == "gdn"]
        conv = [r for r in items if r["channel"] == "conv"]
        _require(len(gdn) == GDN_HEADS_PER_CASE, f"{cid}: GDN 状态数 {len(gdn)} != 768")
        _require(len(conv) == RECURRENT_LAYERS, f"{cid}: Conv 状态数 {len(conv)} != 24")
        gdn_layers = {r["layer"] for r in gdn}
        conv_layers = {r["layer"] for r in conv}
        _require(len(gdn_layers) == RECURRENT_LAYERS,
                 f"{cid}: GDN 循环层数 {len(gdn_layers)} != 24")
        _require(gdn_layers == conv_layers, f"{cid}: GDN/Conv 层集合不一致")
        per_layer = {}
        for r in gdn:
            per_layer.setdefault(r["layer"], set()).add(r["head"])
        _require(all(heads == set(range(GDN_HEADS_PER_LAYER)) for heads in per_layer.values()),
                 f"{cid}: GDN 每层头集合不完整")
        layer_sets[cid] = gdn_layers
    first_layers = layer_sets[case_ids[0]]
    _require(all(s == first_layers for s in layer_sets.values()), "各例循环层集合不一致")
    return parsed


def validate_logits(
    index_obj: Any,
    batch_dir: Path,
    case_ids: Sequence[str],
    manifest: Mapping[str, Any],
    batch_name: str,
) -> List[Dict[str, Any]]:
    _require(isinstance(index_obj, list), f"{batch_name}: logits_index 不是数组")
    expected_n = 4 * len(case_ids)
    _require(len(index_obj) == expected_n,
             f"{batch_name}: logits_index 项数 {len(index_obj)} != {expected_n}")
    vocab = int(manifest["tokenizer"]["vocab"])
    _require(vocab > 0, f"{batch_name}: manifest tokenizer.vocab 非法")
    entries: List[Dict[str, Any]] = []
    seen: set = set()
    files_seen: set = set()
    for idx, item in enumerate(index_obj):
        _require(isinstance(item, dict), f"{batch_name}: logits_index[{idx}] 不是对象")
        cid = item.get("case_id")
        group = item.get("group")
        _require(cid in case_ids, f"{batch_name}: logits_index[{idx}] 未知 case_id")
        _require(group in GROUPS, f"{batch_name}: logits_index[{idx}] 未知 group")
        key = (str(cid), str(group))
        _require(key not in seen, f"{batch_name}: logits 重复项 {key}")
        seen.add(key)
        _require(item.get("dtype") == "float32-le", f"{batch_name}: logits dtype 不符")
        _require(item.get("vocab") == vocab, f"{batch_name}: logits vocab 不符")
        nbytes = item.get("bytes")
        _require(_is_int(nbytes) and nbytes == vocab * 4,
                 f"{batch_name}: logits bytes 不符")
        rel_path = item.get("path")
        _require(isinstance(rel_path, str) and rel_path, f"{batch_name}: logits.path 非法")
        reject_holdout_path(rel_path, f"{batch_name}: logits.path")
        rel = Path(rel_path)
        _require(not rel.is_absolute() and ".." not in rel.parts,
                 f"{batch_name}: logits 路径不安全：{rel_path}")
        path = batch_dir / rel
        _require(path.is_file(), f"{batch_name}: logits 文件缺失：{rel_path}")
        _require(path.stat().st_size == nbytes,
                 f"{batch_name}: logits 文件大小不符：{rel_path}")
        digest = item.get("sha256")
        _require(isinstance(digest, str) and bool(SHA256_RE.fullmatch(digest)),
                 f"{batch_name}: logits sha256 格式非法")
        _require(sha256_file(path, f"{batch_name}:{rel_path}") == digest,
                 f"{batch_name}: logits sha256 不符：{rel_path}")
        files_seen.add(rel_path)
        entries.append(dict(item))
    expected_keys = {(cid, g) for cid in case_ids for g in GROUPS}
    _require(seen == expected_keys, f"{batch_name}: logits 四组集合不完整或有多余")
    actual_files = {
        str(p.relative_to(batch_dir))
        for p in (batch_dir / "logits").rglob("*.f32")
    }
    _require(actual_files == files_seen,
             f"{batch_name}: logits 目录文件集合与索引不一致")
    return entries


def validate_batch_status_counts(
    status_obj: Mapping[str, Any],
    case_ids: Sequence[str],
    state_rows_count: int,
    logit_entries: Sequence[Any],
    group_rows_count: int,
    paired_rows_count: int,
) -> None:
    counts = status_obj.get("counts")
    _require(isinstance(counts, dict), "status.counts 缺失")
    expected = {
        "cases": len(case_ids),
        "groups": group_rows_count,
        "paired_rows": paired_rows_count,
        "state_rows": state_rows_count,
        "expected_state_rows": len(case_ids) * EXPECTED_COUNTS["state_rows_per_case"],
        "logit_files": len(logit_entries),
    }
    for key, want in expected.items():
        _require(counts.get(key) == want,
                 f"status.counts.{key}={counts.get(key)!r} != {want}")
    _require(counts.get("cases") == len(case_ids), "status.counts.cases 不符")


def load_batch_status_verify(
    run_root: Path, batch: Mapping[str, Any], plan: Mapping[str, Any]
) -> Dict[str, Any]:
    name = str(batch["name"])
    batch_dir = Path(run_root) / name
    reject_holdout_path(batch_dir, f"{name}: out dir")
    if not batch_dir.is_dir():
        raise EvalBlockedError(f"{name}: 运行目录不存在：{batch_dir}")
    status_obj = read_json(batch_dir / "status.json", f"{name}:status.json")
    verify_path = Path(run_root) / f"verify-{name}.json"
    reject_holdout_path(verify_path, f"{name}: verify path")
    verify_obj = read_json(verify_path, f"{name}:verify")
    gate = validate_batch_gate(status_obj, verify_obj, name)
    manifest = read_json(batch_dir / "manifest.json", f"{name}:manifest.json")
    validate_manifest(manifest, plan, batch)
    _validate_thresholds_binding(Path(run_root), manifest, plan, name)
    _validate_batch_hash_chain(batch_dir, manifest, status_obj, name)
    return {
        "batch_dir": batch_dir,
        "status": status_obj,
        "verify": verify_obj,
        "manifest": manifest,
        "gate": gate,
        "verify_path": verify_path,
    }


def load_batch_artifacts(
    run_root: Path,
    plan: Mapping[str, Any],
    batch: Mapping[str, Any],
    raw_info: Mapping[str, Any],
) -> Dict[str, Any]:
    name = str(batch["name"])
    loaded = load_batch_status_verify(run_root, batch, plan)
    batch_dir: Path = loaded["batch_dir"]
    manifest = loaded["manifest"]
    status_obj = loaded["status"]
    case_ids = list(batch["case_ids"])
    case_lines = read_text_lines(batch_dir / "cases.jsonl", f"{name}:cases.jsonl")
    _validate_cases_output(case_lines, raw_info, batch)
    group_rows = read_jsonl(batch_dir / "groups.jsonl", f"{name}:groups.jsonl")
    group_summary = validate_groups(group_rows, raw_info["rows"], case_ids, manifest)
    paired_cols, paired_raw = read_csv_rows(batch_dir / "paired.csv", f"{name}:paired.csv")
    paired_parsed = validate_paired(paired_raw, raw_info["rows"], case_ids)
    validate_verify_recomputed(
        loaded["verify"], paired_parsed, case_ids, name
    )
    for row in paired_parsed:
        row["_source_batch"] = name
        row["_paired_columns"] = paired_cols
    state_cols, state_raw = read_csv_rows(batch_dir / "states.csv", f"{name}:states.csv")
    state_parsed = validate_states(state_raw, raw_info["rows"], case_ids, manifest)
    for row in state_parsed:
        row["_source_batch"] = name
    index_obj = read_json(batch_dir / "logits_index.json", f"{name}:logits_index.json")
    logits = validate_logits(index_obj, batch_dir, case_ids, manifest, name)
    validate_batch_status_counts(
        status_obj, case_ids, len(state_parsed), logits, len(group_rows), len(paired_parsed)
    )
    for row in group_rows:
        row["_source_batch"] = name
    return {
        "name": name,
        "batch": batch,
        "batch_dir": batch_dir,
        "manifest": manifest,
        "status": status_obj,
        "verify": loaded["verify"],
        "verify_path": loaded["verify_path"],
        "gate": loaded["gate"],
        "case_ids": case_ids,
        "case_lines": case_lines,
        "groups": group_rows,
        "groups_summary": group_summary,
        "paired": paired_parsed,
        "paired_columns": paired_cols,
        "states": state_parsed,
        "states_columns": state_cols,
        "logits": logits,
        "case_sha256": sha256_file(batch_dir / "cases.jsonl", f"{name}:cases.jsonl"),
        "groups_sha256": sha256_file(batch_dir / "groups.jsonl", f"{name}:groups.jsonl"),
        "paired_sha256": sha256_file(batch_dir / "paired.csv", f"{name}:paired.csv"),
        "states_sha256": sha256_file(batch_dir / "states.csv", f"{name}:states.csv"),
        "logits_index_sha256": sha256_file(
            batch_dir / "logits_index.json", f"{name}:logits_index.json"
        ),
        "manifest_sha256": sha256_file(batch_dir / "manifest.json", f"{name}:manifest.json"),
        "status_sha256": sha256_file(batch_dir / "status.json", f"{name}:status.json"),
        "verify_sha256": sha256_file(loaded["verify_path"], f"{name}:verify"),
    }


def validate_union_counts(
    raw_rows: Mapping[str, Mapping[str, Any]],
    groups: Sequence[Mapping[str, Any]],
    paired: Sequence[Mapping[str, Any]],
    states: Sequence[Mapping[str, Any]],
    logits: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    _require(len(raw_rows) == EXPECTED_COUNTS["cases"],
             f"并集样本数 {len(raw_rows)} != 17")
    _require(set(raw_rows) == set(EXPECTED_CASE_IDS), "并集 case_id 集合不符")
    tasks = {str(row.get("task_id")) for row in raw_rows.values()}
    _require(len(tasks) == EXPECTED_COUNTS["tasks"],
             f"独立任务数 {len(tasks)} != 8")
    kinds: Dict[str, int] = {}
    for row in raw_rows.values():
        kind = str(row.get("kind"))
        kinds[kind] = kinds.get(kind, 0) + 1
    _require(kinds == EXPECTED_KIND_COUNTS, f"语义计数不符：{kinds}")
    probe_cases = [cid for cid, row in raw_rows.items() if expected_mode(row) == "probe"]
    generate_cases = [cid for cid, row in raw_rows.items() if expected_mode(row) == "generate"]
    _require(len(probe_cases) == EXPECTED_COUNTS["probe_cases"],
             f"probe 样本数 {len(probe_cases)} != 9")
    _require(len(generate_cases) == EXPECTED_COUNTS["generate_cases"],
             f"generate 样本数 {len(generate_cases)} != 8")

    _require(len(groups) == EXPECTED_COUNTS["group_rows"],
             f"groups 行数 {len(groups)} != 68")
    seen_groups: set = set()
    generated_group_rows = 0
    for row in groups:
        cid = str(row.get("case_id"))
        group = str(row.get("group"))
        _require(cid in raw_rows, f"groups 出现未知 case_id：{cid}")
        _require(group in GROUPS, f"groups 出现未知组别：{group}")
        key = (cid, group)
        _require(key not in seen_groups, f"groups 重复记录：{key}")
        seen_groups.add(key)
        mode = expected_mode(raw_rows[cid])
        _require(row.get("mode") == mode, f"groups{key}: mode 不符")
        _require(row.get("generated") is (mode == "generate"),
                 f"groups{key}: generated 不符")
        if mode == "generate":
            generated_group_rows += 1
    _require(seen_groups == {(cid, g) for cid in raw_rows for g in GROUPS},
             "groups 用例×四组集合不完整或有多余")
    _require(generated_group_rows == EXPECTED_COUNTS["generated_group_rows"],
             f"生成组记录数 {generated_group_rows} != 32")

    _require(len(paired) == EXPECTED_COUNTS["paired_rows"],
             f"paired 行数 {len(paired)} != 17")
    paired_ids = [str(r.get("case_id")) for r in paired]
    _require(len(set(paired_ids)) == len(paired_ids), "paired 存在重复 case_id")
    _require(set(paired_ids) == set(raw_rows), "paired case_id 集合不完整或有多余")

    _require(len(states) == EXPECTED_COUNTS["state_rows"],
             f"states 行数 {len(states)} != 13464")
    state_counts: Dict[str, int] = {}
    for row in states:
        cid = str(row.get("case_id"))
        _require(cid in raw_rows, f"states 出现未知 case_id：{cid}")
        state_counts[cid] = state_counts.get(cid, 0) + 1
    _require(set(state_counts) == set(raw_rows), "states 缺少部分 case_id")
    _require(all(v == EXPECTED_COUNTS["state_rows_per_case"] for v in state_counts.values()),
             "states 每例行数不是 792")

    _require(len(logits) == EXPECTED_COUNTS["logit_files"],
             f"logits 项数 {len(logits)} != 68")
    seen_logits: set = set()
    for item in logits:
        cid = str(item.get("case_id"))
        group = str(item.get("group"))
        _require(cid in raw_rows, f"logits 出现未知 case_id：{cid}")
        _require(group in GROUPS, f"logits 出现未知组别：{group}")
        key = (cid, group)
        _require(key not in seen_logits, f"logits 重复项：{key}")
        seen_logits.add(key)
    _require(seen_logits == {(cid, g) for cid in raw_rows for g in GROUPS},
             "logits 用例×四组集合不完整或有多余")

    return {
        "tasks": len(tasks),
        "cases": len(raw_rows),
        "group_rows": len(groups),
        "paired_rows": len(paired),
        "state_rows": len(states),
        "logit_files": len(logits),
        "probe_cases": len(probe_cases),
        "generate_cases": len(generate_cases),
        "generated_group_rows": generated_group_rows,
        "kind_counts": dict(sorted(kinds.items())),
        "task_ids": sorted(tasks),
    }


def load_and_validate_run(run_root: Path, r0_root: Path) -> Dict[str, Any]:
    run_root = Path(run_root)
    r0_root = Path(r0_root)
    plan = load_frozen_plan(run_root)
    _require((run_root / PLAN_SHA256_FILE).is_file(),
             f"正式运行缺少 {PLAN_SHA256_FILE}")
    raw_info = load_raw_cases(r0_root, plan)
    batches: List[Dict[str, Any]] = []
    for batch in BATCH_SPECS:
        batches.append(load_batch_artifacts(run_root, plan, batch, raw_info))
    all_groups = [row for b in batches for row in b["groups"]]
    all_paired = [row for b in batches for row in b["paired"]]
    all_states = [row for b in batches for row in b["states"]]
    all_logits = [row for b in batches for row in b["logits"]]
    union = validate_union_counts(
        raw_info["rows"], all_groups, all_paired, all_states, all_logits
    )
    return {
        "run_root": run_root,
        "r0_root": r0_root,
        "plan": plan,
        "raw_info": raw_info,
        "batches": batches,
        "raw_rows": raw_info["rows"],
        "groups": all_groups,
        "paired": all_paired,
        "states": all_states,
        "logits": all_logits,
        "union": union,
    }
