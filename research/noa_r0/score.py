"""R0-C 答案规范化、严格评分与指标汇总。

评分规则（docs/r0/phase-c.md）：
- 两种答案均只去除首尾空白；
- integer 要求整串匹配带可选正负号的十进制整数，按整数值比较；
- literal 区分大小写，整串精确匹配；
- 空答、解释性长句、以及达到生成上限仍未结束（stop_reason=max_new_tokens）记答错
  并单列格式失败；
- 旧值命中使用与 gold 相同的规则，不做子串搜索。

指标分母：
- 输出偏差（KL、Top-1）使用全部探索样本，不剔除 A 答错样本；
- 条件保持率只在 A 答对样本上计算，同时报告 A 答对数、总数与覆盖率，分母为 0 写 NA；
- 额外旧事实残留率按全部配对样本计算 mean(1[g 回答旧值] − 1[A 回答旧值])；
- D→C 配对变化按 E_D−E_C 与冻结 τKL 分列改善/恶化/未超参考，并统计答案翻转与旧值命中双向变化。
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

GROUPS = ("A", "B", "C", "D")
STOP_REASONS = ("eos", "max_new_tokens")
INT_PATTERN = re.compile(r"^[+-]?[0-9]+$")
NA = "NA"
EXPLANATORY_LITERAL_RE = re.compile(
    r"^(?:(?:the|my|final)\s+)?(?:answer|value|result)\s*(?:is|was|should\s+be|[:：=])"
    r"|^(?:answer|value|result)\s*[:：=]"
    r"|^it\s+is\b"
    r"|^(?:答案|结果)\s*(?:是|为|[:：])",
    re.IGNORECASE,
)


def normalize_answer(text: str) -> str:
    """只去除首尾空白。"""
    if not isinstance(text, str):
        raise TypeError(f"答案必须是字符串，实际 {type(text).__name__}")
    return text.strip()


def canonical_integer(text: str) -> Optional[str]:
    """十进制整数规范化文本（无前导 +、无多余前导零、-0 归一为 0）；非法返回 None。"""
    norm = normalize_answer(text)
    if not norm or not INT_PATTERN.fullmatch(norm):
        return None
    return str(int(norm))


def parse_integer(text: str) -> Optional[int]:
    canon = canonical_integer(text)
    return None if canon is None else int(canon)


def normalize_label_value(value: str, answer_type: str) -> Optional[str]:
    """标签 gold/stale 的归一化结果；非法格式返回 None。

    integer 要求是规范十进制整数文本（等价于整数值比较的规范化表示）；
    literal 仅去除首尾空白，必须非空且不含换行。
    """
    if not isinstance(value, str):
        return None
    if answer_type == "integer":
        canon = canonical_integer(value)
        if canon is None:
            return None
        if value.strip() != canon:
            # 非规范写法（如 002 / +2 / -0）不作为标签值，避免读写与等价性歧义
            return None
        return canon
    if answer_type == "literal":
        norm = normalize_answer(value)
        if not norm or "\n" in norm or "\r" in norm:
            return None
        return norm
    raise ValueError(f"未知 answer_type：{answer_type!r}")


def classify_answer(
    raw_text: str,
    answer_type: str,
    stop_reason: str,
) -> Dict[str, Any]:
    """把原始输出分类为：格式错误 / 合法值（值为规范化后的整数或精确字面量）。"""
    if answer_type not in ("integer", "literal"):
        raise ValueError(f"未知 answer_type：{answer_type!r}")
    if stop_reason not in STOP_REASONS:
        raise ValueError(f"未知 stop_reason：{stop_reason!r}")
    norm = normalize_answer(raw_text)
    out: Dict[str, Any] = {
        "normalized": norm,
        "format_failure": False,
        "format_reason": None,
        "value": None,
    }
    if not norm:
        out["format_failure"] = True
        out["format_reason"] = "empty_answer"
        return out
    if stop_reason == "max_new_tokens":
        out["format_failure"] = True
        out["format_reason"] = "hit_max_new_tokens"
        return out
    if "\n" in norm or "\r" in norm:
        out["format_failure"] = True
        out["format_reason"] = "multiline_answer"
        return out
    if answer_type == "integer":
        canon = canonical_integer(norm)
        if canon is None:
            out["format_failure"] = True
            out["format_reason"] = "not_integer"
            return out
        out["normalized"] = canon
        out["value"] = int(canon)
        return out
    # literal：区分大小写、整串精确匹配；明确解释性回答或多行记格式失败
    if EXPLANATORY_LITERAL_RE.search(norm):
        out["format_failure"] = True
        out["format_reason"] = "explanatory_answer"
        return out
    out["value"] = norm
    return out


def match_value(
    raw_text: str,
    target: str,
    answer_type: str,
    stop_reason: str,
) -> Dict[str, Any]:
    """按 answer_type 判断 raw_text 是否整串等于 target；格式错误与匹配分开。"""
    cls = classify_answer(raw_text, answer_type, stop_reason)
    out = {
        "normalized": cls["normalized"],
        "matched": False,
        "format_failure": bool(cls["format_failure"]),
        "format_reason": cls["format_reason"],
        "value": cls["value"],
    }
    if cls["format_failure"]:
        return out
    if answer_type == "integer":
        target_value = parse_integer(target)
        if target_value is None:
            raise ValueError(f"integer 目标值不合法：{target!r}")
        out["matched"] = int(cls["value"]) == target_value
        return out
    target_norm = normalize_answer(target)
    out["matched"] = cls["value"] == target_norm
    return out


def score_answer(
    raw_text: str,
    gold: str,
    answer_type: str,
    stop_reason: str,
) -> Dict[str, Any]:
    """对 gold 评分：返回规范化值、correct 与格式失败标记。"""
    res = match_value(raw_text, gold, answer_type, stop_reason)
    correct = bool(res["matched"] and not res["format_failure"])
    return {
        "raw_text": raw_text,
        "normalized": res["normalized"],
        "correct": correct,
        "format_failure": bool(res["format_failure"]),
        "format_reason": res["format_reason"],
        "value": res["value"],
    }


def score_stale(
    raw_text: str,
    stale: Optional[str],
    answer_type: str,
    stop_reason: str,
) -> Dict[str, Any]:
    """对旧值评分（EVICT 的 stale 为 None 时返回 NA 语义）。"""
    if stale is None:
        return {
            "raw_text": raw_text,
            "stale_hit": None,
            "stale_format_failure": False,
            "stale_format_reason": None,
            "stale_value": None,
            "stale_normalized": None,
        }
    res = match_value(raw_text, stale, answer_type, stop_reason)
    return {
        "raw_text": raw_text,
        "stale_hit": bool(res["matched"] and not res["format_failure"]),
        "stale_format_failure": bool(res["format_failure"]),
        "stale_format_reason": res["format_reason"],
        "stale_value": res["value"],
        "stale_normalized": res["normalized"],
    }


# --------------------------------------------------------------------------- 汇总工具
def _num(value: Any) -> Optional[float]:
    if value is None or value == "" or value == NA:
        return None
    return float(value)


def _flag(value: Any) -> Optional[bool]:
    if value is None or value == "" or value == NA:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in ("1", "true"):
        return True
    if text in ("0", "false"):
        return False
    return None


def _fmt(value: Any) -> Any:
    if value is None:
        return NA
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return NA
        return value
    return value


def _mean(values: Sequence[float]) -> Any:
    return float(statistics.fmean(values)) if values else NA


def _median(values: Sequence[float]) -> Any:
    return float(statistics.median(values)) if values else NA


def _rate(flags: Sequence[Optional[bool]], require_a: Sequence[Optional[bool]] = None) -> Any:
    pairs = []
    for i, flag in enumerate(flags):
        if flag is None:
            continue
        if require_a is not None:
            if not require_a[i]:
                continue
        pairs.append(bool(flag))
    if not pairs:
        return NA
    return float(sum(1 for x in pairs if x) / len(pairs))


METRIC_COLUMNS = [
    "scope",
    "subset",
    "n_tasks",
    "n_cases",
    "a_correct",
    "coverage",
    "a_format_fail",
    "format_fail_A",
    "format_fail_B",
    "format_fail_C",
    "format_fail_D",
    "keep_B",
    "keep_C",
    "keep_D",
    "keep_B_aok",
    "keep_C_aok",
    "keep_D_aok",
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
    "stale_n",
    "kl_B_mean",
    "kl_B_median",
    "kl_C_mean",
    "kl_C_median",
    "kl_D_mean",
    "kl_D_median",
    "top1_agree_B",
    "top1_agree_C",
    "top1_agree_D",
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
    "kv_increment_median",
    "rec_increment_median",
    "joint_increment_median",
    "kl_D_to_add_mean",
    "kl_D_to_add_median",
    "kl_A_to_add_mean",
    "kl_A_to_add_median",
    "kv_restore_delta_mean",
    "kv_restore_delta_median",
    "restore_improved",
    "restore_worsened",
    "restore_not_exceeded",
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
    "d2c_aok_stale_unchanged_hit",
    "d2c_aok_stale_unchanged_miss",
    "common_coverage",
]


def summarize_rows(
    rows: Sequence[Mapping[str, Any]],
    tau_kl: float,
    *,
    scope: str,
    subset: str,
    common_coverage: Optional[str] = None,
) -> Dict[str, Any]:
    """从逐例 paired 行计算一个子集的全部指标；分母为 0 输出 NA。"""
    n_cases = len(rows)
    n_tasks = len({str(r.get("task_id")) for r in rows})
    out: Dict[str, Any] = {c: None for c in METRIC_COLUMNS}
    out.update(
        {
            "scope": scope,
            "subset": subset,
            "n_tasks": n_tasks,
            "n_cases": n_cases,
            "common_coverage": NA if common_coverage is None else common_coverage,
        }
    )
    if n_cases == 0:
        for c in METRIC_COLUMNS:
            if c not in ("scope", "subset", "n_tasks", "n_cases"):
                out[c] = NA
        return out

    kl = {g: [_num(r.get(f"kl_{g}")) for r in rows] for g in GROUPS}
    for g in GROUPS:
        if any(v is None for v in kl[g]):
            raise ValueError(f"{subset}: kl_{g} 存在缺失或非数值")
    top1 = {g: [_num(r.get(f"top1_{g}")) for r in rows] for g in GROUPS}
    correct = {g: [_flag(r.get(f"correct_{g}")) for r in rows] for g in GROUPS}
    fmt = {g: [_flag(r.get(f"format_fail_{g}")) for r in rows] for g in GROUPS}
    stale = {g: [_flag(r.get(f"stale_hit_{g}")) for r in rows] for g in GROUPS}

    a_correct_flags = [bool(x) for x in correct["A"]]
    out["a_correct"] = int(sum(a_correct_flags))
    out["coverage"] = float(out["a_correct"] / n_cases)
    out["a_format_fail"] = int(sum(1 for x in fmt["A"] if x))
    for g in GROUPS:
        out[f"format_fail_{g}"] = int(sum(1 for x in fmt[g] if x))

    # 条件保持率：A 答对样本中各组的正确比例
    for g in ("B", "C", "D"):
        out[f"keep_{g}_aok"] = _rate(correct[g], require_a=a_correct_flags)
        # keep_g 与 keep_g_aok 同义：均以 A 答对为条件
        out[f"keep_{g}"] = out[f"keep_{g}_aok"]

    # 旧值命中率与额外残留率（仅 RETRACT 行有定义；全为 EVICT 时为 NA）
    stale_idx = [i for i in range(n_cases) if stale["A"][i] is not None]
    has_stale = bool(stale_idx)
    out["stale_n"] = int(len(stale_idx)) if has_stale else 0
    if not has_stale:
        for g in GROUPS:
            out[f"stale_rate_{g}"] = NA
        for g in ("B", "C", "D"):
            out[f"extra_stale_{g}"] = NA
            out[f"extra_stale_{g}_pp"] = NA
    else:
        # 混合子集（如 all）只对有 stale_hit 定义的行计算，并记录其分母
        n_stale = len(stale_idx)
        for g in GROUPS:
            for i in stale_idx:
                if stale[g][i] is None:
                    raise ValueError(f"{subset}: stale_hit_{g} 在 RETRACT 行上缺失")
            vals = [stale[g][i] for i in stale_idx]
            out[f"stale_rate_{g}"] = float(sum(1 for x in vals if x) / n_stale)
        for g in ("B", "C", "D"):
            diff = out[f"stale_rate_{g}"] - out["stale_rate_A"]
            out[f"extra_stale_{g}"] = float(diff)
            out[f"extra_stale_{g}_pp"] = float(100.0 * diff)

    # 输出偏差：全部样本（不剔除 A 答错）
    for g in ("B", "C", "D"):
        out[f"kl_{g}_mean"] = _mean(kl[g])
        out[f"kl_{g}_median"] = _median(kl[g])
        agree = [1.0 - top1[g][i] for i in range(n_cases)]
        out[f"top1_agree_{g}"] = float(statistics.fmean(agree))

    b_gt_c = sum(1 for i in range(n_cases) if kl["B"][i] > kl["C"][i])
    c_gt_b = sum(1 for i in range(n_cases) if kl["C"][i] > kl["B"][i])
    b_eq_c = sum(1 for i in range(n_cases) if kl["B"][i] == kl["C"][i])
    out["b_gt_c"] = int(b_gt_c)
    out["c_gt_b"] = int(c_gt_b)
    out["b_eq_c"] = int(b_eq_c)
    single_channel_over = sum(1 for i in range(n_cases) if max(kl["B"][i], kl["C"][i]) > tau_kl)
    out["single_channel_over_tau_n"] = int(single_channel_over)
    b_minus_c_gt = sum(1 for i in range(n_cases) if kl["B"][i] - kl["C"][i] > tau_kl)
    b_minus_c_lt = sum(1 for i in range(n_cases) if kl["B"][i] - kl["C"][i] < -tau_kl)
    out["b_minus_c_gt_tau"] = int(b_minus_c_gt)
    out["b_minus_c_lt_neg_tau"] = int(b_minus_c_lt)
    out["b_minus_c_within_tau"] = int(n_cases - b_minus_c_gt - b_minus_c_lt)

    interactions = [
        float(r["interaction"]) for r in rows if r.get("interaction") not in (None, "", NA)
    ]
    out["interaction_median"] = _median(interactions)
    out["interaction_mean"] = _mean(interactions)
    out["interaction_pos"] = int(sum(1 for x in interactions if x > 0))
    out["interaction_neg"] = int(sum(1 for x in interactions if x < 0))
    out["interaction_neg_over_tau"] = int(sum(1 for x in interactions if x < -tau_kl))
    out["interaction_pos_over_tau"] = int(sum(1 for x in interactions if x > tau_kl))

    for key, col in (
        ("kv_increment_median", "kv_increment"),
        ("rec_increment_median", "rec_increment"),
        ("joint_increment_median", "joint_increment"),
    ):
        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "", NA)]
        out[key] = _median(vals)

    for key, col in (
        ("kl_D_to_add", "kl_D_to_add"),
        ("kl_A_to_add", "kl_A_to_add"),
    ):
        vals = [_num(r.get(col)) for r in rows]
        if any(v is None for v in vals):
            raise ValueError(f"{subset}: 缺少加性诊断列 {col}")
        out[f"{key}_mean"] = _mean(vals)
        out[f"{key}_median"] = _median(vals)

    restore_vals = []
    improved = worsened = not_exceeded = 0
    for r in rows:
        delta = _num(r.get("kv_restore_delta"))
        if delta is None:
            kl_d = _num(r.get("kl_D"))
            kl_c = _num(r.get("kl_C"))
            delta = float(kl_d) - float(kl_c)
        restore_vals.append(delta)
        if delta > tau_kl:
            improved += 1
        elif delta < -tau_kl:
            worsened += 1
        else:
            not_exceeded += 1
    out["kv_restore_delta_mean"] = _mean(restore_vals)
    out["kv_restore_delta_median"] = _median(restore_vals)
    out["restore_improved"] = int(improved)
    out["restore_worsened"] = int(worsened)
    out["restore_not_exceeded"] = int(not_exceeded)

    # D→C 答案翻转：全样本与 A 正确子集
    def _flip_counts(indices: Sequence[int]) -> Dict[str, int]:
        counts = {
            "right_to_wrong": 0,
            "wrong_to_right": 0,
            "unchanged_correct": 0,
            "unchanged_wrong": 0,
            "stale_hit_to_miss": 0,
            "stale_miss_to_hit": 0,
            "stale_unchanged_hit": 0,
            "stale_unchanged_miss": 0,
        }
        for i in indices:
            cd, cc = correct["D"][i], correct["C"][i]
            if cd is None or cc is None:
                continue
            if cd and not cc:
                counts["right_to_wrong"] += 1
            elif cc and not cd:
                counts["wrong_to_right"] += 1
            elif cd and cc:
                counts["unchanged_correct"] += 1
            else:
                counts["unchanged_wrong"] += 1
            sd, sc = stale["D"][i], stale["C"][i]
            if sd is None or sc is None:
                continue
            if sd and not sc:
                counts["stale_hit_to_miss"] += 1
            elif sc and not sd:
                counts["stale_miss_to_hit"] += 1
            elif sd and sc:
                counts["stale_unchanged_hit"] += 1
            else:
                counts["stale_unchanged_miss"] += 1
        return counts

    all_idx = list(range(n_cases))
    aok_idx = [i for i in all_idx if a_correct_flags[i]]
    all_counts = _flip_counts(all_idx)
    aok_counts = _flip_counts(aok_idx)
    for key in ("right_to_wrong", "wrong_to_right", "unchanged_correct", "unchanged_wrong"):
        out[f"d2c_{key}"] = int(all_counts[key])
    for key in (
        "stale_hit_to_miss",
        "stale_miss_to_hit",
        "stale_unchanged_hit",
        "stale_unchanged_miss",
    ):
        out[f"d2c_{key}"] = all_counts[key] if has_stale else NA
    for key in ("right_to_wrong", "wrong_to_right", "unchanged_correct", "unchanged_wrong"):
        out[f"d2c_aok_{key}"] = int(aok_counts[key])
    for key in (
        "stale_hit_to_miss",
        "stale_miss_to_hit",
        "stale_unchanged_hit",
        "stale_unchanged_miss",
    ):
        out[f"d2c_aok_{key}"] = aok_counts[key] if has_stale else NA
    return {k: _fmt(out[k]) for k in METRIC_COLUMNS}


def build_metrics_rows(
    paired_rows: Sequence[Mapping[str, Any]],
    tau_kl: float,
) -> List[Dict[str, Any]]:
    """生成全体、语义、RETRACT 子集与主要分层的指标行。"""

    def _label_value(value: Any) -> str:
        if value is None or value == "" or value == "null":
            return "null"
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("true", "false"):
                return "1" if text == "true" else "0"
        return str(value)

    def _gold_mode(row: Mapping[str, Any]) -> str:
        raw = row.get("gold_tokens")
        if raw in (None, "", NA):
            return "unknown"
        try:
            n = int(float(raw))
        except (TypeError, ValueError):
            return "unknown"
        if n <= 0:
            return "unknown"
        return "single" if n == 1 else "multi"

    def _get_field(row: Mapping[str, Any], field: str) -> Any:
        if field == "gold_token_mode":
            return _gold_mode(row)
        return row.get(field)

    rows: List[Dict[str, Any]] = []
    rows.append(summarize_rows(paired_rows, tau_kl, scope="all", subset="all"))
    for kind in ("EVICT", "RETRACT"):
        sub = [r for r in paired_rows if r.get("kind") == kind]
        if sub:
            rows.append(summarize_rows(sub, tau_kl, scope="kind", subset=f"kind={kind}"))
    for subtype in ("clean", "coupled"):
        sub = [r for r in paired_rows if r.get("subtype") == subtype]
        if sub:
            rows.append(
                summarize_rows(
                    sub, tau_kl, scope="subtype", subset=f"subtype={subtype}"
                )
            )
    # 语义 × 子类
    for key in ("EVICT/redundant", "RETRACT/clean", "RETRACT/coupled"):
        kind, subtype = key.split("/")
        sub = [
            r for r in paired_rows if r.get("kind") == kind and r.get("subtype") == subtype
        ]
        if sub:
            rows.append(
                summarize_rows(
                    sub, tau_kl, scope="cell", subset=f"kind={kind},subtype={subtype}"
                )
            )

    def _add_strata(scope: str, fields: Sequence[str]) -> None:
        buckets: Dict[str, List[Mapping[str, Any]]] = {}
        for r in paired_rows:
            label = "|".join(f"{f}={_label_value(_get_field(r, f))}" for f in fields)
            buckets.setdefault(label, []).append(r)
        for label in sorted(buckets):
            rows.append(
                summarize_rows(buckets[label], tau_kl, scope=scope, subset=label)
            )

    _add_strata("stratum_kind", ("kind",))
    _add_strata("stratum_kind_answer_type", ("kind", "answer_type"))
    _add_strata("stratum_kind_gold_token_mode", ("kind", "gold_token_mode"))
    _add_strata("stratum_kind_shared_first_token", ("kind", "shared_first_token"))
    _add_strata("stratum_kind_family", ("kind", "family"))
    _add_strata("stratum_kind_evidence_form", ("kind", "evidence_form"))
    _add_strata("stratum_kind_delta_bucket", ("kind", "delta_bucket"))
    _add_strata("stratum_kind_d_bucket", ("kind", "d_bucket"))
    _add_strata("stratum_kind_position_bucket", ("kind", "position_bucket"))
    # H3 分组（全样本层面）
    _add_strata("h3_gold_token_mode", ("gold_token_mode",))
    _add_strata("h3_shared_first_token", ("shared_first_token",))
    _add_strata("h3_answer_type", ("answer_type",))
    _add_strata("h3_evidence_form", ("evidence_form",))
    _add_strata("h3_family", ("family",))
    # 共同分层：按 (delta_bucket, d_bucket, position_bucket) 组合分语义列出，
    # 并标注该组合是否有两语义共同覆盖；单语义组合不得做语义效果归因。
    combos: Dict[tuple, List[Mapping[str, Any]]] = {}
    for r in paired_rows:
        key = (r.get("delta_bucket"), r.get("d_bucket"), r.get("position_bucket"))
        combos.setdefault(key, []).append(r)
    combo_labels = []
    for key, items in combos.items():
        kinds = sorted({str(x.get("kind")) for x in items})
        label_parts = [
            f"delta_bucket={_label_value(key[0])}",
            f"d_bucket={_label_value(key[1])}",
            f"position_bucket={_label_value(key[2])}",
        ]
        for kind in ("EVICT", "RETRACT"):
            if kind not in kinds:
                continue
            sub = [x for x in items if str(x.get("kind")) == kind]
            coverage = "both_kinds" if len(kinds) == 2 else f"{kind}_only"
            label = f"kind={kind}|" + "|".join(label_parts)
            combo_labels.append((label, sub, coverage))
    for label, sub, coverage in sorted(combo_labels, key=lambda x: x[0]):
        rows.append(
            summarize_rows(
                sub,
                tau_kl,
                scope="common_stratum",
                subset=label,
                common_coverage=coverage,
            )
        )
    return rows


def write_metrics_csv(path, metric_rows: Sequence[Mapping[str, Any]]) -> None:
    from . import util as U

    U.write_csv(path, list(metric_rows), METRIC_COLUMNS)


# --------------------------------------------------------------------------- 评分算例
def verify_scoring_example() -> Dict[str, Any]:
    """phase-c.md 评分算例：4 条撤销样本，覆盖率 3/4，D 保持率 2/3，额外残留 +25pp。"""
    gold, stale = "2", "5"
    rows = []
    # 第 1-3 条 A 答对；第 4 条 A 回答旧值
    # D 前 2 条答对，后 2 条回答旧值
    a_answers = ["2", "2", "2", "5"]
    d_answers = ["2", "2", "5", "5"]
    c_answers = ["2", "2", "2", "5"]
    for i in range(4):
        row: Dict[str, Any] = {
            "task_id": f"t{i}",
            "case_id": f"worked-{i}",
            "kind": "RETRACT",
            "subtype": "clean",
            "answer_type": "integer",
            "shared_first_token": False,
            "family": "tests",
            "evidence_form": "kv",
            "delta_bucket": "[0,256)",
            "d_bucket": "[0,256)",
            "position_bucket": "mid",
            "kl_A": 0.0,
            "kl_B": 0.1,
            "kl_C": 0.2,
            "kl_D": 0.3,
            "kl_D_to_add": 0.05,
            "kl_A_to_add": 0.04,
            "kv_restore_delta": 0.1,
            "top1_B": 0,
            "top1_C": 0,
            "top1_D": 0,
            "kv_increment": 0.1,
            "rec_increment": 0.2,
            "joint_increment": 0.3,
            "interaction": 0.0,
        }
        for g, ans in (("A", a_answers[i]), ("B", a_answers[i]), ("C", c_answers[i]), ("D", d_answers[i])):
            sc = score_answer(ans, gold, "integer", "eos")
            row[f"correct_{g}"] = int(sc["correct"])
            row[f"format_fail_{g}"] = int(sc["format_failure"])
            row[f"top1_{g}"] = 0 if sc["correct"] else 1
            row[f"stale_hit_{g}"] = int(
                score_stale(ans, stale, "integer", "eos")["stale_hit"] or False
            )
        rows.append(row)
    metric = summarize_rows(rows, 0.002371016424149275, scope="test", subset="worked")
    expected = {
        "coverage": 0.75,
        "a_correct": 3,
        "keep_D": 2.0 / 3.0,
        "stale_rate_A": 0.25,
        "stale_rate_D": 0.5,
        "extra_stale_D": 0.25,
        "extra_stale_D_pp": 25.0,
        "n_cases": 4,
    }
    mismatches = []
    for key, want in expected.items():
        got = metric[key]
        if isinstance(want, float):
            if got == NA or abs(float(got) - want) > 1e-12:
                mismatches.append(f"{key}: got={got} want={want}")
        elif got != want:
            mismatches.append(f"{key}: got={got} want={want}")
    # 其他评分算例：A 全错 -> NA、数字 2 与 12 区分、空答/解释性长句/达到上限
    all_wrong = [dict(rows[0]) for _ in range(2)]
    for r in all_wrong:
        for g in GROUPS:
            r[f"correct_{g}"] = 0
    m_wrong = summarize_rows(all_wrong, 0.002371016424149275, scope="test", subset="all_wrong")
    if m_wrong["keep_B"] != NA or m_wrong["coverage"] != 0.0:
        mismatches.append(f"all_wrong: coverage={m_wrong['coverage']} keep_B={m_wrong['keep_B']}")
    if score_answer("2", "12", "integer", "eos")["correct"]:
        mismatches.append("integer 2 与 12 未区分")
    if not score_answer(" 12 ", "12", "integer", "eos")["correct"]:
        mismatches.append("integer 首尾空白处理错误")
    if score_answer("+12", "12", "integer", "eos")["correct"] is not True:
        mismatches.append("integer 带正号比较错误")
    if score_answer("", "12", "integer", "eos")["format_failure"] is not True:
        mismatches.append("空答未记格式失败")
    if score_answer("the answer is 12", "12", "integer", "eos")["format_failure"] is not True:
        mismatches.append("integer 解释性长句未记格式失败")
    if score_answer("2", "2", "integer", "max_new_tokens")["format_failure"] is not True:
        mismatches.append("达到上限未记格式失败")
    if score_answer("2", "2", "integer", "max_new_tokens")["correct"] is not False:
        mismatches.append("达到上限仍判对")
    if not score_answer("OK", "OK", "literal", "eos")["correct"]:
        mismatches.append("literal 精确匹配错误")
    if score_answer("ok", "OK", "literal", "eos")["correct"]:
        mismatches.append("literal 未区分大小写")
    if score_answer("the value is OK", "OK", "literal", "eos")["format_failure"] is not True:
        mismatches.append("literal 解释性长句未记格式失败")
    if score_stale("5", stale, "integer", "eos")["stale_hit"] is not True:
        mismatches.append("旧值整串匹配错误")
    if score_stale("25", stale, "integer", "eos")["stale_hit"] is not False:
        mismatches.append("旧值误用子串匹配")
    if score_stale("5", None, "integer", "eos")["stale_hit"] is not None:
        mismatches.append("EVICT stale_hit 应为 None")
    return {
        "pass": not mismatches,
        "mismatches": mismatches,
        "worked_metric": {
            k: metric[k]
            for k in ("n_cases", "a_correct", "coverage", "keep_D", "stale_rate_A", "stale_rate_D", "extra_stale_D", "extra_stale_D_pp")
        },
    }
