"""Read-only R0 BF16 baseline loader for selected R1-1B cases."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from . import validation
from .constants import (
    EXPECTED_BEHAVIOR_CASES,
    EXPECTED_C_CASES,
    EXPECTED_CASE_IDS,
    R0_BASELINE_GROUPS,
    R0_BASELINE_PAIRED,
)
from .errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")


def _num(row: Mapping[str, Any], key: str, what: str) -> float:
    value = row.get(key)
    if value is None or str(value).strip() == "":
        raise EvalInvalidError(f"{what}: 缺少数值列 {key}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise EvalInvalidError(f"{what}: {key} 不是数值：{value!r}") from exc
    if not math.isfinite(out):
        raise EvalInvalidError(f"{what}: {key} 非有限：{value!r}")
    return out


def _opt_num(row: Mapping[str, Any], key: str, what: str):
    value = row.get(key)
    if value is None or str(value).strip() == "":
        return None
    return _num(row, key, what)


def _opt_int(row: Mapping[str, Any], key: str, what: str):
    value = row.get(key)
    if value is None or str(value).strip() == "" or str(value).strip().upper() == "NA":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError) as exc:
        raise EvalInvalidError(f"{what}: {key} 不是整数：{value!r}") from exc


def _opt_bool(row: Mapping[str, Any], key: str, what: str):
    value = _opt_int(row, key, what)
    if value is None:
        return None
    if value not in (0, 1):
        raise EvalInvalidError(f"{what}: {key} 不是 0/1：{value!r}")
    return bool(value)


def _load_paired(r0_root: Path, selected: Sequence[str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    out: Dict[str, Dict[str, Any]] = {}
    hashes: Dict[str, str] = {}
    for rel in sorted(R0_BASELINE_PAIRED):
        path = validation._resolve_contained_file(r0_root, rel, f"r0 baseline {rel}")
        hashes[rel] = validation.sha256_file(path, rel)
        _cols, rows = validation.read_csv_rows(path, f"r0 baseline {rel}")
        for row in rows:
            cid = str(row.get("case_id", ""))
            if cid not in selected:
                continue
            if cid in out:
                raise EvalInvalidError(f"R0 paired 重复选中 case_id：{cid}")
            what = f"r0 paired {cid}"
            kl = {g: _num(row, f"kl_{g}", what) for g in GROUPS}
            gval = kl["D"] - kl["C"]
            m_kv = ((kl["B"] - kl["A"]) + (kl["D"] - kl["C"])) / 2.0
            m_s = ((kl["C"] - kl["A"]) + (kl["D"] - kl["B"])) / 2.0
            rec: Dict[str, Any] = {
                "task_id": str(row.get("task_id", "")),
                "kind": str(row.get("kind", "")),
                "delta": _opt_int(row, "delta", what),
                "d": _opt_int(row, "d", what),
                "position": str(row.get("position", "")),
                "family": str(row.get("family", "")),
                "direction": str(row.get("direction", "")),
                "kl_A": kl["A"],
                "kl_B": kl["B"],
                "kl_C": kl["C"],
                "kl_D": kl["D"],
                "G": gval,
                "interaction": _num(row, "interaction", what),
                "M_KV": m_kv,
                "M_S": m_s,
                "kv_restore_delta": _opt_num(row, "kv_restore_delta", what),
                "kl_D_to_add": _opt_num(row, "kl_D_to_add", what),
                "kl_A_to_add": _opt_num(row, "kl_A_to_add", what),
                "top1_A": _opt_int(row, "top1_A", what),
                "top1_B": _opt_int(row, "top1_B", what),
                "top1_C": _opt_int(row, "top1_C", what),
                "top1_D": _opt_int(row, "top1_D", what),
            }
            for g in GROUPS:
                rec[f"classification_{g}"] = row.get(f"classification_{g}") or None
                rec[f"correct_{g}"] = _opt_bool(row, f"correct_{g}", what)
                rec[f"old_rule_hit_{g}"] = _opt_bool(row, f"old_rule_hit_{g}", what)
                rec[f"stale_hit_{g}"] = _opt_bool(row, f"stale_hit_{g}", what)
                rec[f"format_fail_{g}"] = _opt_bool(row, f"format_fail_{g}", what)
                rec[f"failure_reason_{g}"] = row.get(f"failure_reason_{g}") or None
                rec[f"stop_reason_{g}"] = row.get(f"stop_reason_{g}") or None
            out[cid] = rec
    missing = [cid for cid in selected if cid not in out]
    if missing:
        raise EvalInvalidError(f"R0 paired 缺少选中样本：{missing}")
    return out, hashes


def _load_groups(r0_root: Path, selected: Sequence[str]) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], Dict[str, str]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    hashes: Dict[str, str] = {}
    for rel in sorted(R0_BASELINE_GROUPS):
        path = validation._resolve_contained_file(r0_root, rel, f"r0 baseline {rel}")
        hashes[rel] = validation.sha256_file(path, rel)
        rows = validation.read_jsonl(path, f"r0 baseline {rel}")
        for row in rows:
            cid = str(row.get("case_id", ""))
            if cid not in selected:
                continue
            group = str(row.get("group", ""))
            if group not in GROUPS:
                raise EvalInvalidError(f"R0 groups {cid}: group 非法 {group!r}")
            if group in out.setdefault(cid, {}):
                raise EvalInvalidError(f"R0 groups 重复：{cid}/{group}")
            out[cid][group] = {
                "raw_text": row.get("raw_text"),
                "text": row.get("raw_text"),
                "classification": row.get("classification"),
                "correct": row.get("correct"),
                "old_rule_hit": row.get("old_rule_hit"),
                "stale_hit": row.get("stale_hit"),
                "format_failure": row.get("format_failure"),
                "format_reason": row.get("format_reason"),
                "failure_reason": row.get("failure_reason"),
                "stop_reason": row.get("stop_reason"),
                "generated_tokens": row.get("generated_tokens"),
                "answer_tokens": row.get("answer_tokens"),
                "eos_hit": row.get("eos_hit"),
                "normalized_answer": row.get("normalized_answer"),
            }
    missing = []
    for cid in selected:
        if set(out.get(cid, {})) != set(GROUPS):
            missing.append(cid)
    if missing:
        raise EvalInvalidError(f"R0 groups 缺少选中样本四组：{missing}")
    return out, hashes


def load_r0_baseline(r0_root: Path, selected: Sequence[str] = EXPECTED_CASE_IDS) -> Dict[str, Any]:
    r0_root = Path(r0_root)
    validation.reject_holdout_path(r0_root, "r0_root")
    selected = list(selected)
    paired, paired_hashes = _load_paired(r0_root, selected)
    groups, group_hashes = _load_groups(r0_root, selected)
    cases = {}
    for cid in selected:
        cases[cid] = {
            "paired": paired[cid],
            "groups": groups[cid],
        }
    return {
        "cases": cases,
        "hashes": {**paired_hashes, **group_hashes},
        "n_cases": len(cases),
    }
