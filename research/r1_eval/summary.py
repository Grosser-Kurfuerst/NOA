"""Stratified metrics, task-cluster bootstrap, state-head persistence and R0 head comparison."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import validation
from .constants import (
    GDN_HEAD_GROUPS,
    GDN_HEAD_RANK,
    GDN_HEADS_PER_CASE,
    GDN_HEADS_PER_LAYER,
    HIGH_PERSISTENCE_MIN_CONDITIONS,
    R0_COMPARISON_FILES,
    R0_DISTANCE_GUARD_CASE_ID,
    R0_HEAD_DOC_12_6,
    R0_HEAD_DOC_24_1,
    RECURRENT_LAYERS,
    TOP_HEADS,
)
from .errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")
CONTINUOUS_METRICS = (
    "kl_A",
    "kl_B",
    "kl_C",
    "kl_D",
    "kv_increment",
    "rec_increment",
    "joint_increment",
    "M_KV",
    "M_S",
    "interaction",
    "G",
    "kl_D_to_add",
    "kl_A_to_add",
)
BOOTSTRAP_METRICS = CONTINUOUS_METRICS
NA = "NA"
HEAD_MAPPING_DEN_CORR_MIN = 0.99
ERROR_EFFECT_METRICS = (
    "kv_increment",
    "rec_increment",
    "joint_increment",
    "M_KV",
    "M_S",
    "interaction",
    "G",
)


def _finite(value: Any, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise EvalInvalidError(f"{what}: 不是数值：{value!r}") from exc
    if not math.isfinite(out):
        raise EvalInvalidError(f"{what}: 非有限值：{value!r}")
    return out


def _validate_head_mapping_args(groups: int, rank: int) -> int:
    if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
        raise EvalInvalidError(f"GDN head 映射 groups 非法：{groups!r}")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise EvalInvalidError(f"GDN head 映射 rank 非法：{rank!r}")
    if rank % groups != 0:
        raise EvalInvalidError(
            f"GDN head 映射 rank={rank} 不能被 groups={groups} 整除"
        )
    return rank // groups


def _validate_head_index(head: int, rank: int, name: str) -> int:
    if not isinstance(head, int) or isinstance(head, bool):
        raise EvalInvalidError(f"{name} 必须为整数：{head!r}")
    if not 0 <= head < rank:
        raise EvalInvalidError(f"{name}={head} 超出 [0, {rank})")
    return head


def hf_to_yuuka_head(
    h_hf: int,
    groups: int = GDN_HEAD_GROUPS,
    rank: int = GDN_HEAD_RANK,
) -> int:
    """Map Hugging Face GDN head index to yuuka head index (4B: repeat=2)."""
    repeat = _validate_head_mapping_args(groups, rank)
    h_hf = _validate_head_index(h_hf, rank, "h_hf")
    return (h_hf % repeat) * groups + (h_hf // repeat)


def yuuka_to_hf_head(
    h_yuuka: int,
    groups: int = GDN_HEAD_GROUPS,
    rank: int = GDN_HEAD_RANK,
) -> int:
    """Map yuuka GDN head index back to Hugging Face head index."""
    repeat = _validate_head_mapping_args(groups, rank)
    h_yuuka = _validate_head_index(h_yuuka, rank, "h_yuuka")
    return (h_yuuka % groups) * repeat + (h_yuuka // groups)


def head_mapping_metadata(
    groups: int = GDN_HEAD_GROUPS,
    rank: int = GDN_HEAD_RANK,
) -> Dict[str, Any]:
    repeat = _validate_head_mapping_args(groups, rank)
    return {
        "formula": {
            "hf_to_yuuka": "(h_hf % repeat) * groups + (h_hf // repeat)",
            "yuuka_to_hf": "(h_yuuka % groups) * repeat + (h_yuuka // groups)",
        },
        "groups": groups,
        "rank": rank,
        "repeat": repeat,
        "source": (
            "Qwen3.5-4B manifest.model.config: SSMGroupCount=16, "
            "SSMTimeStepRank=32; yuuka backend/cpu/gdn.go:72 kh := h % groups; "
            "HF Transformers repeat_interleave(repeat)"
        ),
    }


def validate_gdn_head_config(
    config: Any,
    what: str = "model.config",
    groups: int = GDN_HEAD_GROUPS,
    rank: int = GDN_HEAD_RANK,
) -> Dict[str, Any]:
    """Require loaded model config to match the frozen 4B GDN head layout."""
    _validate_head_mapping_args(groups, rank)
    if not isinstance(config, Mapping):
        raise EvalInvalidError(f"{what}: 缺少模型 config，无法核对 GDN 头布局")
    expected = {"SSMGroupCount": groups, "SSMTimeStepRank": rank}
    for key, want in expected.items():
        got = config.get(key)
        if not isinstance(got, int) or isinstance(got, bool) or got != want:
            raise EvalInvalidError(
                f"{what}: {key}={got!r} 与 GDN 头布局要求 {want} 不符"
            )
    return head_mapping_metadata(groups, rank)


def _pearson(xs: Sequence[float], ys: Sequence[float], what: str) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise EvalInvalidError(f"{what}: Pearson 样本长度非法：{len(xs)} vs {len(ys)}")
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(math.fsum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(math.fsum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        raise EvalInvalidError(f"{what}: Pearson 相关系数分母为 0")
    out = num / (dx * dy)
    if not math.isfinite(out):
        raise EvalInvalidError(f"{what}: Pearson 相关系数非有限：{out!r}")
    return float(out)


def compute_head_mapping_guard(
    r1_states: Sequence[Mapping[str, Any]],
    r0_distance_states: Mapping[Tuple[int, int], Mapping[str, float]],
    *,
    case_id: str = R0_DISTANCE_GUARD_CASE_ID,
    groups: int = GDN_HEAD_GROUPS,
    rank: int = GDN_HEAD_RANK,
) -> Dict[str, Any]:
    """Verify yuuka->HF head permutation against R0 distance states (768 heads)."""
    _validate_head_mapping_args(groups, rank)
    if len(r0_distance_states) != GDN_HEADS_PER_CASE:
        raise EvalInvalidError(
            f"R0 distance 守卫头数 {len(r0_distance_states)} != {GDN_HEADS_PER_CASE}"
        )
    r1: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for row in r1_states:
        if str(row.get("case_id")) != case_id or row.get("channel") != "gdn":
            continue
        layer, head = int(row["layer"]), int(row["head"])
        _validate_head_index(head, rank, "states.head")
        if (layer, head) in r1:
            raise EvalInvalidError(f"R1 distance 守卫存在重复头：({layer}, {head})")
        den = _finite(row["den"], f"R1 distance den ({layer},{head})")
        rel = _finite(row["rel"], f"R1 distance rel ({layer},{head})")
        r1[(layer, head)] = (den, rel)
    if len(r1) != GDN_HEADS_PER_CASE:
        raise EvalInvalidError(
            f"R1 distance 守卫头数 {len(r1)} != {GDN_HEADS_PER_CASE}"
        )
    r0: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for key, value in r0_distance_states.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise EvalInvalidError(f"R0 distance 守卫键非法：{key!r}")
        layer, head = int(key[0]), int(key[1])
        _validate_head_index(head, rank, "R0 distance head")
        r0[(layer, head)] = (
            _finite(value["den"], f"R0 distance den ({layer},{head})"),
            _finite(value["rel"], f"R0 distance rel ({layer},{head})"),
        )
    if len(r0) != GDN_HEADS_PER_CASE:
        raise EvalInvalidError(
            f"R0 distance 守卫头数 {len(r0)} != {GDN_HEADS_PER_CASE}"
        )
    for layer, head in r1:
        mapped_head = yuuka_to_hf_head(head, groups, rank)
        if (layer, head) not in r0 or (layer, mapped_head) not in r0:
            raise EvalInvalidError(
                f"R0 distance 守卫缺少头：layer={layer}, head={head}"
            )
    keys = sorted(r1)
    corr_den_raw = _pearson(
        [r1[k][0] for k in keys], [r0[k][0] for k in keys], "corr_den_raw"
    )
    corr_rel_raw = _pearson(
        [r1[k][1] for k in keys], [r0[k][1] for k in keys], "corr_rel_raw"
    )
    corr_den_mapped = _pearson(
        [r1[k][0] for k in keys],
        [r0[(k[0], yuuka_to_hf_head(k[1], groups, rank))][0] for k in keys],
        "corr_den_mapped",
    )
    corr_rel_mapped = _pearson(
        [r1[k][1] for k in keys],
        [r0[(k[0], yuuka_to_hf_head(k[1], groups, rank))][1] for k in keys],
        "corr_rel_mapped",
    )
    if corr_den_mapped <= HEAD_MAPPING_DEN_CORR_MIN:
        raise EvalInvalidError(
            f"头号映射守卫失败：corr_den_mapped={corr_den_mapped:.6f} "
            f"<= {HEAD_MAPPING_DEN_CORR_MIN}"
        )
    if corr_den_mapped <= corr_den_raw:
        raise EvalInvalidError(
            f"头号映射守卫失败：corr_den_mapped={corr_den_mapped:.6f} "
            f"<= corr_den_raw={corr_den_raw:.6f}"
        )
    return {
        "case_id": case_id,
        "n_heads": len(keys),
        "corr_den": corr_den_mapped,
        "corr_rel": corr_rel_mapped,
        "corr_den_raw": corr_den_raw,
        "corr_den_mapped": corr_den_mapped,
        "corr_rel_raw": corr_rel_raw,
        "corr_rel_mapped": corr_rel_mapped,
        "threshold_den": HEAD_MAPPING_DEN_CORR_MIN,
        "mapped_corr_den_gt_threshold": True,
        "mapped_corr_den_gt_raw": True,
        "passed": True,
    }


def _mean(values: Sequence[float]) -> Optional[float]:
    return float(statistics.fmean(values)) if values else None


def _median(values: Sequence[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def _metric_summary(values: Sequence[float]) -> Dict[str, Any]:
    return {
        "n": len(values),
        "sum": float(sum(values)),
        "mean": _mean(values),
        "median": _median(values),
    }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise EvalInvalidError("百分位计算收到空序列")
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def task_cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
    seed: int = 42,
    reps: int = 10000,
) -> Dict[str, Any]:
    """Cluster bootstrap by task_id with deterministic sorted task order."""
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        raise EvalInvalidError(f"bootstrap reps 必须为正整数：{reps!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvalInvalidError(f"bootstrap seed 必须为整数：{seed!r}")
    by_task: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task_id"]), []).append(row)
    tasks = sorted(by_task)
    if len(tasks) < 2:
        return {
            "method": "task_id_cluster_percentile",
            "seed": seed,
            "reps": reps,
            "estimable": False,
            "status": "not_estimable_single_task",
            "reason": "单任务层无法估计任务聚类 bootstrap CI，仅列配对差",
            "metrics": {},
        }
    cluster_rows: Dict[str, List[Mapping[str, Any]]] = {
        task: sorted(by_task[task], key=lambda r: str(r.get("case_id", "")))
        for task in tasks
    }
    cluster_sums: Dict[str, Dict[str, float]] = {}
    cluster_counts: Dict[str, int] = {}
    for task in tasks:
        crows = cluster_rows[task]
        cluster_counts[task] = len(crows)
        sums: Dict[str, float] = {}
        for metric in metrics:
            vals = [_finite(r[metric], f"bootstrap {task}.{metric}") for r in crows]
            sums[metric] = float(sum(vals))
        cluster_sums[task] = sums
    rng = random.Random(seed)
    draws: Dict[str, List[float]] = {metric: [] for metric in metrics}
    n_tasks = len(tasks)
    for _ in range(reps):
        chosen = [tasks[rng.randrange(n_tasks)] for _ in range(n_tasks)]
        denom = sum(cluster_counts[t] for t in chosen)
        for metric in metrics:
            total = sum(cluster_sums[t][metric] for t in chosen)
            draws[metric].append(total / denom)
    out_metrics: Dict[str, Any] = {}
    for metric in metrics:
        vals = sorted(draws[metric])
        out_metrics[metric] = {
            "mean": float(statistics.fmean(vals)),
            "low": _percentile(vals, 0.025),
            "high": _percentile(vals, 0.975),
        }
    return {
        "method": "task_id_cluster_percentile",
        "seed": seed,
        "reps": reps,
        "estimable": True,
        "status": "ok",
        "interval": [0.025, 0.975],
        "metrics": out_metrics,
    }


def summarize_stratum(
    rows: Sequence[Mapping[str, Any]],
    scope: str,
    key: str,
    *,
    seed: int = 42,
    reps: int = 10000,
) -> Dict[str, Any]:
    if not rows:
        raise EvalInvalidError(f"{scope}/{key}: 空分层")
    task_ids = sorted({str(r["task_id"]) for r in rows})
    values: Dict[str, List[float]] = {}
    for metric in CONTINUOUS_METRICS:
        values[metric] = [
            _finite(r[metric], f"{scope}/{key}.{metric}") for r in rows
        ]
    metrics = {
        metric: _metric_summary(values[metric]) for metric in CONTINUOUS_METRICS
    }
    g_vals = values["G"]
    g_sign = {
        "positive": sum(1 for v in g_vals if v > 0.0),
        "negative": sum(1 for v in g_vals if v < 0.0),
        "zero": sum(1 for v in g_vals if v == 0.0),
        "denominator": len(g_vals),
    }
    top1 = {}
    for group in GROUPS:
        mismatch = sum(1 for r in rows if int(r[f"top1_{group}"]) == 1)
        top1[group] = {
            "mismatch_numerator": mismatch,
            "denominator": len(rows),
        }
    neg_vals = []
    for r in rows:
        v = r.get("negative_clamps")
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise EvalInvalidError(f"{scope}/{key}: negative_clamps 非法：{v!r}")
        neg_vals.append(v)
    negative_clamps = {
        "n": len(neg_vals),
        "sum": int(sum(neg_vals)),
        "mean": _mean([float(v) for v in neg_vals]),
        "median": _median([float(v) for v in neg_vals]),
    }
    scored_rows = [r for r in rows if r.get("scored") is True]
    answers: Dict[str, Any] = {
        "scored_cases": len(scored_rows),
        "a_correct_numerator": 0,
        "a_correct_denominator": len(scored_rows),
        "a_correct_rate": None,
        "a_error_rate": None,
        "correct_by_group": {},
        "error_rate_by_group": {},
        "error_rate_effects": None,
        "error_rate_bootstrap_ci": None,
        "keep_on_A_correct": {},
    }
    for group in GROUPS:
        flags = [r.get(f"correct_{group}") for r in scored_rows]
        if any(flag not in (0, 1) for flag in flags):
            raise EvalInvalidError(f"{scope}/{key}: scored 行缺少 correct_{group}")
        num = sum(int(flag) for flag in flags)
        answers["correct_by_group"][group] = {
            "numerator": num,
            "denominator": len(scored_rows),
            "rate": (num / len(scored_rows)) if scored_rows else None,
        }
    a_flags = [r.get("correct_A") for r in scored_rows]
    if any(flag not in (0, 1) for flag in a_flags):
        raise EvalInvalidError(f"{scope}/{key}: scored 行缺少 correct_A")
    a_num = sum(int(flag) for flag in a_flags)
    if scored_rows:
        answers["a_correct_numerator"] = a_num
        answers["a_correct_rate"] = a_num / len(scored_rows)
        answers["a_error_rate"] = (len(scored_rows) - a_num) / len(scored_rows)
        n_scored = len(scored_rows)
        for group in GROUPS:
            num = answers["correct_by_group"][group]["numerator"]
            wrong = n_scored - num
            answers["error_rate_by_group"][group] = {
                "numerator": wrong,
                "denominator": n_scored,
                "rate": wrong / n_scored,
            }
        err = {g: answers["error_rate_by_group"][g]["rate"] for g in GROUPS}
        answers["error_rate_effects"] = {
            "kv_increment": err["B"] - err["A"],
            "rec_increment": err["C"] - err["A"],
            "joint_increment": err["D"] - err["A"],
            "M_KV": ((err["B"] - err["A"]) + (err["D"] - err["C"])) / 2.0,
            "M_S": ((err["C"] - err["A"]) + (err["D"] - err["B"])) / 2.0,
            "interaction": err["D"] - err["B"] - err["C"] + err["A"],
            "G": err["D"] - err["C"],
        }
        boot_rows = []
        for r in scored_rows:
            e = {g: 1.0 - float(int(r[f"correct_{g}"])) for g in GROUPS}
            boot_rows.append({
                "task_id": r["task_id"],
                "case_id": r.get("case_id", ""),
                "kv_increment": e["B"] - e["A"],
                "rec_increment": e["C"] - e["A"],
                "joint_increment": e["D"] - e["A"],
                "M_KV": ((e["B"] - e["A"]) + (e["D"] - e["C"])) / 2.0,
                "M_S": ((e["C"] - e["A"]) + (e["D"] - e["B"])) / 2.0,
                "interaction": e["D"] - e["B"] - e["C"] + e["A"],
                "G": e["D"] - e["C"],
            })
        answers["error_rate_bootstrap_ci"] = task_cluster_bootstrap(
            boot_rows, metrics=ERROR_EFFECT_METRICS, seed=seed, reps=reps
        )
    aok_rows = [r for r in scored_rows if int(r.get("correct_A", 0)) == 1]
    for group in GROUPS:
        num = sum(1 for r in aok_rows if int(r.get(f"correct_{group}", 0)) == 1)
        answers["keep_on_A_correct"][group] = {
            "numerator": num,
            "denominator": len(aok_rows),
            "rate": (num / len(aok_rows)) if aok_rows else None,
        }
    behavior_rows = [r for r in scored_rows if r.get("scoring_kind") == "behavior"]
    behavior_old_rule_hits: Optional[Dict[str, Any]] = None
    if behavior_rows:
        behavior_old_rule_hits = {}
        rates: Dict[str, float] = {}
        for group in GROUPS:
            flags = [r.get(f"old_rule_hit_{group}") for r in behavior_rows]
            if any(flag not in (0, 1) for flag in flags):
                raise EvalInvalidError(f"{scope}/{key}: Behavior 行缺少 old_rule_hit_{group}")
            num = sum(int(flag) for flag in flags)
            den = len(behavior_rows)
            rates[group] = num / den
            behavior_old_rule_hits[group] = {
                "numerator": num,
                "denominator": den,
                "rate": rates[group],
            }
        for group in ("B", "C", "D"):
            behavior_old_rule_hits[group]["extra_old_rule"] = rates[group] - rates["A"]
    return {
        "scope": scope,
        "key": key,
        "n_cases": len(rows),
        "n_tasks": len(task_ids),
        "task_ids": task_ids,
        "metrics": metrics,
        "g_sign_counts": g_sign,
        "top1_mismatch": top1,
        "negative_clamps": negative_clamps,
        "answers": answers,
        "behavior_old_rule_hits": behavior_old_rule_hits,
        "bootstrap_ci": task_cluster_bootstrap(rows, seed=seed, reps=reps),
    }


STRATUM_SCOPES: Tuple[Tuple[str, Callable[[Mapping[str, Any]], str]], ...] = (
    ("source_batch", lambda r: str(r.get("source_batch", ""))),
    ("kind", lambda r: str(r.get("kind", ""))),
    ("delta", lambda r: str(r.get("delta", ""))),
    ("d", lambda r: str(r.get("d", ""))),
    ("position", lambda r: str(r.get("position", ""))),
    ("family", lambda r: str(r.get("family", "")) or "(none)"),
    ("direction", lambda r: str(r.get("direction", "")) or "(none)"),
)


def build_strata(
    scored_paired: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    reps: int = 10000,
) -> Dict[str, Any]:
    if not scored_paired:
        raise EvalInvalidError("scored_paired 为空")
    all_summary = summarize_stratum(scored_paired, "all", "all", seed=seed, reps=reps)
    scopes: Dict[str, List[Dict[str, Any]]] = {}
    for scope_name, getter in STRATUM_SCOPES:
        buckets: Dict[str, List[Mapping[str, Any]]] = {}
        for row in scored_paired:
            buckets.setdefault(getter(row), []).append(row)
        summaries = [
            summarize_stratum(buckets[key], scope_name, key, seed=seed, reps=reps)
            for key in sorted(buckets)
        ]
        scopes[scope_name] = summaries
    return {
        "classification_threshold": None,
        "classification_note": (
            "不设 ±tauKL 分类或显著性阈值；保留 G 连续值与正负计数，"
            "配对 95% CI 按 task_id 整簇重采样"
        ),
        "bootstrap": {
            "method": "task_id_cluster_percentile",
            "seed": seed,
            "reps": reps,
            "interval": [0.025, 0.975],
        },
        "all": all_summary,
        "scopes": scopes,
    }


def _r0_behavior_union(
    r0_root: Path,
) -> Tuple[set, Dict[str, str], Dict[str, Any]]:
    cases_path = validation._resolve_contained_file(
        r0_root, R0_COMPARISON_FILES["behavior_cases"], "r0 behavior cases"
    )
    states_path = validation._resolve_contained_file(
        r0_root, R0_COMPARISON_FILES["behavior_states"], "r0 behavior states"
    )
    cases = validation.read_jsonl(cases_path, "r0 behavior cases")
    meta: Dict[str, Mapping[str, Any]] = {}
    for row in cases:
        if not isinstance(row, dict) or row.get("split") != "explore":
            raise EvalInvalidError("R0 Behavior cases 含非 explore 行")
        meta[str(row["case_id"])] = row
    _cols, state_rows = validation.read_csv_rows(states_path, "r0 behavior states")
    by_cond: Dict[str, Dict[Tuple[int, int], List[float]]] = {}
    for row in state_rows:
        if row.get("channel") != "gdn":
            continue
        cid = str(row.get("case_id"))
        if cid not in meta:
            raise EvalInvalidError(f"R0 Behavior states 未知 case_id：{cid}")
        case = meta[cid]
        key = (
            f"{case.get('family')}|{case.get('direction')}|d={int(case.get('d'))}"
        )
        layer, head = int(row["layer"]), int(row["head"])
        rel = _finite(row["rel"], "r0 behavior rel")
        by_cond.setdefault(key, {}).setdefault((layer, head), []).append(rel)
    union: set = set()
    cond_count = 0
    for key in sorted(by_cond):
        cond_count += 1
        heads = by_cond[key]
        ranked = sorted(
            heads.items(),
            key=lambda kv: (-_median(kv[1]), kv[0][0], kv[0][1]),  # type: ignore[arg-type]
        )
        union.update(h for h, _ in ranked[:TOP_HEADS])
    hashes = {
        R0_COMPARISON_FILES["behavior_cases"]: validation.sha256_file(cases_path),
        R0_COMPARISON_FILES["behavior_states"]: validation.sha256_file(states_path),
    }
    stats = {
        "n_cases": len(meta),
        "n_conditions": cond_count,
        "union_size": len(union),
    }
    return union, hashes, stats


def _r0_d0_union(r0_root: Path) -> Dict[str, Any]:
    paths = {
        key: validation._resolve_contained_file(
            r0_root, R0_COMPARISON_FILES[key], f"r0 {key}"
        )
        for key in ("d0_heads", "d0_decision", "d0_status")
    }
    decision = validation.read_json(paths["d0_decision"], "r0 d0 decision")
    status_obj = validation.read_json(paths["d0_status"], "r0 d0 status")
    h_sha = validation.sha256_file(paths["d0_heads"], "r0 d0 heads")
    for label, obj in (("decision", decision), ("status", status_obj)):
        if not isinstance(obj, dict):
            raise EvalInvalidError(f"D0 {label} 不是 JSON 对象")
        artifacts = obj.get("artifacts")
        if not isinstance(artifacts, dict) or artifacts.get("h_heads.csv") != h_sha:
            raise EvalInvalidError(
                f"D0 {label}.artifacts 中 h_heads.csv 哈希与当前文件不一致"
            )
    h_info = decision.get("h")
    task_count = h_info.get("task_count") if isinstance(h_info, dict) else None
    if (
        not isinstance(task_count, int)
        or isinstance(task_count, bool)
        or task_count <= 0
    ):
        raise EvalInvalidError(f"D0 decision.h.task_count 非法：{task_count!r}")
    _cols, rows = validation.read_csv_rows(paths["d0_heads"], "r0 d0 heads")
    if not rows:
        raise EvalInvalidError("D0 h_heads.csv 为空")
    all_heads: set = set()
    strict_by_kind: Dict[str, set] = {"EVICT": set(), "RETRACT": set()}
    kinds: set = set()
    for idx, row in enumerate(rows, start=2):
        kind = str(row.get("kind", ""))
        if kind not in strict_by_kind:
            raise EvalInvalidError(f"D0 h_heads.csv 第{idx}行 kind 非法：{kind!r}")
        try:
            layer = int(row["layer"])
            head = int(row["head"])
            raw_count = int(row["raw_intersection_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise EvalInvalidError(
                f"D0 h_heads.csv 第{idx}行 layer/head/raw_intersection_count 非法"
            ) from exc
        if layer < 0 or head < 0 or raw_count < 0:
            raise EvalInvalidError(f"D0 h_heads.csv 第{idx}行存在负值")
        kinds.add(kind)
        all_heads.add((layer, head))
        if raw_count == task_count:
            key = (layer, head)
            if key in strict_by_kind[kind]:
                raise EvalInvalidError(f"D0 h_heads.csv 重复严格头：{kind} {key}")
            strict_by_kind[kind].add(key)
    for kind in ("EVICT", "RETRACT"):
        if not strict_by_kind[kind]:
            raise EvalInvalidError(
                f"D0 h_heads.csv 缺少 {kind} 的 {task_count}/{task_count} 严格高排名头"
            )
    strict_heads = set().union(*strict_by_kind.values())
    hashes = {
        R0_COMPARISON_FILES[key]: validation.sha256_file(paths[key], f"r0 {key}")
        for key in ("d0_heads", "d0_decision", "d0_status")
    }
    stats = {
        "n_rows": len(rows),
        "n_heads": len(all_heads),
        "kinds": sorted(kinds),
        "task_count": task_count,
        "union_all_size": len(all_heads),
        "strict_high_rank_size": len(strict_heads),
        "strict_counts": {k: len(v) for k, v in strict_by_kind.items()},
    }
    return {
        "all": all_heads,
        "strict": strict_heads,
        "hashes": hashes,
        "stats": stats,
    }


def _r0_distance_guard_states(
    r0_root: Path,
) -> Tuple[Dict[Tuple[int, int], Dict[str, float]], Dict[str, str], Dict[str, Any]]:
    path = validation._resolve_contained_file(
        r0_root, R0_COMPARISON_FILES["distance_states"], "r0 distance states"
    )
    _cols, rows = validation.read_csv_rows(path, "r0 distance states")
    heads: Dict[Tuple[int, int], Dict[str, float]] = {}
    for row in rows:
        if str(row.get("case_id")) != R0_DISTANCE_GUARD_CASE_ID:
            continue
        if row.get("channel") != "gdn":
            continue
        layer, head = int(row["layer"]), int(row["head"])
        _validate_head_index(head, GDN_HEAD_RANK, "R0 distance head")
        key = (layer, head)
        if key in heads:
            raise EvalInvalidError(f"R0 distance states 重复头：{key}")
        heads[key] = {
            "den": _finite(row.get("den"), f"r0 distance den {key}"),
            "rel": _finite(row.get("rel"), f"r0 distance rel {key}"),
        }
    if len(heads) != GDN_HEADS_PER_CASE:
        raise EvalInvalidError(
            f"R0 distance {R0_DISTANCE_GUARD_CASE_ID} GDN 头数 {len(heads)} "
            f"!= {GDN_HEADS_PER_CASE}"
        )
    hashes = {
        R0_COMPARISON_FILES["distance_states"]: validation.sha256_file(path),
    }
    stats = {
        "case_id": R0_DISTANCE_GUARD_CASE_ID,
        "n_heads": len(heads),
    }
    return heads, hashes, stats


def load_r0_head_sets(r0_root: Path) -> Dict[str, Any]:
    r0_root = Path(r0_root)
    validation.reject_holdout_path(r0_root, "r0_root")
    behavior_union, behavior_hashes, behavior_stats = _r0_behavior_union(r0_root)
    d0 = _r0_d0_union(r0_root)
    d0_union_all = d0["all"]
    d0_strict = d0["strict"]
    d0_strict_and_behavior = behavior_union & d0_strict
    d0_union_all_and_behavior = behavior_union & d0_union_all
    distance_states, distance_hashes, distance_stats = _r0_distance_guard_states(
        r0_root
    )
    d0_stats = dict(d0["stats"])
    d0_stats["strict_and_behavior_size"] = len(d0_strict_and_behavior)
    d0_stats["union_all_and_behavior_size"] = len(d0_union_all_and_behavior)
    return {
        "behavior_union": behavior_union,
        "d0_union": d0_union_all,
        "d0_union_all": d0_union_all,
        "d0_strict_high_rank": d0_strict,
        "d0_strict_and_behavior": d0_strict_and_behavior,
        "intersection": d0_union_all_and_behavior,
        "behavior_stats": behavior_stats,
        "d0_stats": d0_stats,
        "distance_states": distance_states,
        "distance_stats": distance_stats,
        "hashes": {**behavior_hashes, **d0["hashes"], **distance_hashes},
    }


def summarize_state_heads(
    states: Sequence[Mapping[str, Any]],
    scored_paired: Sequence[Mapping[str, Any]],
    r0_head_sets: Optional[Mapping[str, Any]] = None,
    *,
    head_groups: int = GDN_HEAD_GROUPS,
    head_rank: int = GDN_HEAD_RANK,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    head_mapping = head_mapping_metadata(head_groups, head_rank)

    def mapped_head(layer: int, head: int) -> Tuple[int, int]:
        return (layer, yuuka_to_hf_head(head, head_groups, head_rank))

    meta: Dict[str, Mapping[str, Any]] = {}
    for row in scored_paired:
        cid = str(row["case_id"])
        meta[cid] = {
            "source_batch": str(row.get("source_batch", "")),
            "kind": str(row.get("kind", "")),
            "family": str(row.get("family", "")) or "(none)",
            "direction": str(row.get("direction", "")) or "(none)",
            "d": int(row.get("d")),
            "task_id": str(row.get("task_id", "")),
        }
    # condition groups: kind/family/(direction or none)/d
    cond_cases: Dict[str, set] = {}
    cond_info: Dict[str, Dict[str, Any]] = {}
    for cid, m in meta.items():
        cid_key = (
            f"{m['kind']}|{m['family']}|{m['direction']}|d={m['d']}"
        )
        cond_cases.setdefault(cid_key, set()).add(cid)
        info = cond_info.setdefault(
            cid_key,
            {
                "condition_id": cid_key,
                "kind": m["kind"],
                "family": m["family"],
                "direction": m["direction"],
                "d": m["d"],
                "source_batches": set(),
            },
        )
        info["source_batches"].add(m["source_batch"])

    # states by case -> (layer,head) -> list rel
    state_by_case: Dict[str, Dict[Tuple[int, int], List[float]]] = {}
    for row in states:
        cid = str(row["case_id"])
        if cid not in meta:
            raise EvalInvalidError(f"states 未知 case_id：{cid}")
        if row.get("channel") != "gdn":
            continue
        layer, head = int(row["layer"]), int(row["head"])
        rel = _finite(row["rel"], f"states[{cid}] rel")
        state_by_case.setdefault(cid, {}).setdefault((layer, head), []).append(rel)

    layer_sets = {
        cid: {h[0] for h in heads}
        for cid, heads in state_by_case.items()
    }
    first_cid = sorted(meta)[0]
    recurrent_layers = sorted(layer_sets.get(first_cid, set()))
    if len(recurrent_layers) != RECURRENT_LAYERS:
        raise EvalInvalidError(
            f"循环层数 {len(recurrent_layers)} != {RECURRENT_LAYERS}"
        )
    if any(layers != set(recurrent_layers) for layers in layer_sets.values()):
        raise EvalInvalidError("各例 GDN 循环层集合不一致")
    all_heads = {
        (layer, head)
        for layer in recurrent_layers
        for head in range(GDN_HEADS_PER_LAYER)
    }
    conditions: List[Dict[str, Any]] = []
    selected_by_condition: Dict[str, set] = {}
    rank_by_condition: Dict[str, Dict[Tuple[int, int], int]] = {}
    for cid_key in sorted(cond_cases):
        case_ids = sorted(cond_cases[cid_key])
        tasks: Dict[str, List[str]] = {}
        for cid in case_ids:
            tasks.setdefault(meta[cid]["task_id"], []).append(cid)
        task_ids = sorted(tasks)
        # per head: median within task, then median across tasks
        cond_heads: Dict[Tuple[int, int], float] = {}
        for head_key in sorted(all_heads):
            task_medians: List[float] = []
            for task_id in task_ids:
                task_vals: List[float] = []
                for cid in tasks[task_id]:
                    vals = state_by_case.get(cid, {}).get(head_key)
                    if not vals:
                        raise EvalInvalidError(f"{cid}: 缺少 GDN 头 {head_key} 的状态")
                    if len(vals) != 1:
                        raise EvalInvalidError(f"{cid}: GDN 头 {head_key} 状态重复")
                    task_vals.extend(vals)
                task_medians.append(float(statistics.median(task_vals)))
            cond_heads[head_key] = float(statistics.median(task_medians))
        ranked = sorted(
            cond_heads.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
        if len(ranked) != GDN_HEADS_PER_CASE:
            raise EvalInvalidError(f"{cid_key}: GDN 头总数 {len(ranked)} != 768")
        top = {h for h, _ in ranked[:TOP_HEADS]}
        selected_by_condition[cid_key] = top
        rank_by_condition[cid_key] = {
            h: idx + 1 for idx, (h, _) in enumerate(ranked)
        }
        info = cond_info[cid_key]
        conditions.append({
            "condition_id": cid_key,
            "kind": info["kind"],
            "family": info["family"],
            "direction": info["direction"],
            "d": info["d"],
            "source_batches": sorted(info["source_batches"]),
            "n_cases": len(case_ids),
            "n_tasks": len(task_ids),
            "task_ids": task_ids,
            "case_ids": case_ids,
            "selected_top5_heads": [list(h) for h in sorted(top)],
            "condition_median_rel": {
                f"{h[0]}:{h[1]}": cond_heads[h] for h in sorted(cond_heads)
            },
        })

    selected_counts: Dict[Tuple[int, int], int] = {h: 0 for h in all_heads}
    selected_conditions: Dict[Tuple[int, int], List[str]] = {h: [] for h in all_heads}
    for cid_key, top in selected_by_condition.items():
        for h in top:
            selected_counts[h] += 1
            selected_conditions[h].append(cid_key)
    total_conditions = len(conditions)
    selected_any = {h for h, c in selected_counts.items() if c > 0}
    selected_all = {h for h, c in selected_counts.items() if c == total_conditions}
    selected_high = {
        h for h, c in selected_counts.items()
        if c >= HIGH_PERSISTENCE_MIN_CONDITIONS
    }
    selected_any_hf = {mapped_head(h[0], h[1]) for h in selected_any}
    selected_all_hf = {mapped_head(h[0], h[1]) for h in selected_all}
    selected_high_hf = {mapped_head(h[0], h[1]) for h in selected_high}
    and_conditions = {h: set() for h in all_heads}
    for cid_key, top in selected_by_condition.items():
        for h in top:
            and_conditions[h].add(cid_key)

    if r0_head_sets is not None:
        r0_behavior = set(r0_head_sets["behavior_union"])
        r0_d0 = set(r0_head_sets["d0_union_all"])
        r0_d0_strict = set(r0_head_sets["d0_strict_high_rank"])
        r0_d0_strict_behavior = set(r0_head_sets["d0_strict_and_behavior"])
        r0_intersection = set(r0_head_sets["intersection"])
        if "distance_states" not in r0_head_sets:
            raise EvalInvalidError(
                "r0_head_sets 缺少 distance_states，无法执行头号映射一致性守卫"
            )
        mapping_guard = compute_head_mapping_guard(
            states,
            r0_head_sets["distance_states"],
            groups=head_groups,
            rank=head_rank,
        )
        available = True
    else:
        r0_behavior, r0_d0, r0_intersection = set(), set(), set()
        r0_d0_strict, r0_d0_strict_behavior = set(), set()
        mapping_guard = None
        available = False

    def overlap(
        a: set, b: set, denominator: Optional[int] = None
    ) -> Dict[str, Any]:
        inter = sorted(a & b)
        out: Dict[str, Any] = {
            "count": len(inter),
            "heads": [list(h) for h in inter],
        }
        if denominator is not None:
            out["denominator"] = denominator
        return out

    def scope_block(label: str, r0_set: set) -> Dict[str, Any]:
        return {
            "label": label,
            "size": len(r0_set),
            "r1_union_overlap": overlap(selected_any_hf, r0_set, len(selected_any)),
            "r1_high_persistence_overlap": overlap(
                selected_high_hf, r0_set, len(selected_high)
            ),
            "r1_all_conditions_overlap": overlap(
                selected_all_hf, r0_set, len(selected_all)
            ),
        }

    doc_heads: Dict[str, Any] = {}
    for label, head in (("12,6", R0_HEAD_DOC_12_6), ("24,1", R0_HEAD_DOC_24_1)):
        layer, r0_head = head
        yuuka_head = hf_to_yuuka_head(r0_head, head_groups, head_rank)
        r1_key = (layer, yuuka_head)
        doc_heads[label] = {
            "label": label,
            "layer": layer,
            "r0_head": r0_head,
            "head": yuuka_head,
            "yuuka_head": yuuka_head,
            "hf_head": r0_head,
            "selected_conditions_count": selected_counts[r1_key],
            "conditions": sorted(selected_conditions[r1_key]),
            "selected_any": r1_key in selected_any,
            "selected_all_conditions": r1_key in selected_all,
            "in_r1_union": r1_key in selected_any,
        }
    persistence = {
        "n_conditions": total_conditions,
        "total_heads": GDN_HEADS_PER_CASE,
        "top_heads_per_condition": TOP_HEADS,
        "heads_selected_any": len(selected_any),
        "heads_selected_all_conditions": len(selected_all),
        "high_persistence_threshold_conditions": HIGH_PERSISTENCE_MIN_CONDITIONS,
        "high_persistence_heads_count": len(selected_high),
        "persistence_distribution": {
            str(k): sum(1 for h, c in selected_counts.items() if c == k)
            for k in sorted(set(selected_counts.values()))
        },
        "all_conditions_heads": [list(h) for h in sorted(selected_all)],
        "all_conditions_heads_hf": [list(mapped_head(h[0], h[1])) for h in sorted(selected_all)],
        "top_persistent": [
            {
                "layer": h[0],
                "head": h[1],
                "hf_head": mapped_head(h[0], h[1])[1],
                "selected_conditions_count": selected_counts[h],
                "selected_conditions_total": total_conditions,
                "selected_in_all_conditions": h in selected_all,
                "conditions": sorted(selected_conditions[h]),
            }
            for h in sorted(
                selected_any,
                key=lambda h: (-selected_counts[h], h[0], h[1]),
            )[:50]
        ],
        "high_persistence_heads": [
            {
                "layer": h[0],
                "head": h[1],
                "hf_head": mapped_head(h[0], h[1])[1],
                "selected_conditions_count": selected_counts[h],
            }
            for h in sorted(
                selected_high,
                key=lambda h: (-selected_counts[h], h[0], h[1]),
            )
        ],
    }
    r1_comparison: Dict[str, Any] = {
        "available": available,
        "note": (
            "层头排名仅作为线索，不宣称因果或修复收益；"
            "主比较使用 R1 yuuka 头号映射后的 hf_head 与 R0 HF 头号对齐"
        ),
        "head_mapping": head_mapping,
        "r1_union_size": len(selected_any),
        "r1_all_conditions_heads_count": len(selected_all),
        "r1_high_persistence_threshold_conditions": HIGH_PERSISTENCE_MIN_CONDITIONS,
        "r1_high_persistence_denominator": len(selected_high),
        "head_mapping_guard": mapping_guard,
        "r1_high_persistence_overlap_r0_behavior_union": overlap(
            selected_high_hf, r0_behavior, len(selected_high)
        ),
        "r1_high_persistence_overlap_r0_d0_union": overlap(
            selected_high_hf, r0_d0, len(selected_high)
        ),
        "r1_high_persistence_overlap_r0_d0_behavior_intersection": overlap(
            selected_high_hf, r0_intersection, len(selected_high)
        ),
        "r1_union_overlap_r0_behavior_union": overlap(
            selected_any_hf, r0_behavior, len(selected_any)
        ),
        "r1_union_overlap_r0_d0_union": overlap(
            selected_any_hf, r0_d0, len(selected_any)
        ),
        "r1_union_overlap_r0_d0_behavior_intersection": overlap(
            selected_any_hf, r0_intersection, len(selected_any)
        ),
        "r1_all_conditions_overlap_r0_behavior_union": overlap(
            selected_all_hf, r0_behavior, len(selected_all)
        ),
        "r1_all_conditions_overlap_r0_d0_union": overlap(
            selected_all_hf, r0_d0, len(selected_all)
        ),
        "r1_all_conditions_overlap_r0_d0_behavior_intersection": overlap(
            selected_all_hf, r0_intersection, len(selected_all)
        ),
        "d0_union_all": scope_block(
            "D0 宽口径（d/h_heads.csv 至少出现一次，d0_union_all）", r0_d0
        ),
        "d0_strict_high_rank": scope_block(
            "D0 严格高排名口径（EVICT/RETRACT 下 raw_intersection_count == task_count，d0_strict_high_rank）",
            r0_d0_strict,
        ),
        "d0_strict_and_behavior": scope_block(
            "d0_strict_high_rank ∩ behavior_union", r0_d0_strict_behavior
        ),
    }
    if available:
        r1_comparison.update({
            "r0_behavior_union_size": len(r0_behavior),
            "r0_d0_union_size": len(r0_d0),
            "r0_d0_union_all_size": len(r0_d0),
            "r0_d0_strict_high_rank_size": len(r0_d0_strict),
            "r0_d0_strict_and_behavior_size": len(r0_d0_strict_behavior),
            "r0_d0_behavior_intersection_size": len(r0_intersection),
            "r0_source_hashes": dict(r0_head_sets.get("hashes", {})),
            "r0_behavior_stats": dict(r0_head_sets.get("behavior_stats", {})),
            "r0_d0_stats": dict(r0_head_sets.get("d0_stats", {})),
            "r0_distance_guard_stats": dict(r0_head_sets.get("distance_stats", {})),
        })
        raw_reference: Dict[str, Any] = {
            "note": "未映射裸编号对照，仅作参考，不作主结论",
        }
        for label, r0_set in (
            ("r0_behavior_union", r0_behavior),
            ("r0_d0_union", r0_d0),
            ("r0_d0_behavior_intersection", r0_intersection),
        ):
            raw_reference[f"r1_union_overlap_{label}"] = overlap(
                selected_any, r0_set, len(selected_any)
            )
            raw_reference[f"r1_high_persistence_overlap_{label}"] = overlap(
                selected_high, r0_set, len(selected_high)
            )
            raw_reference[f"r1_all_conditions_overlap_{label}"] = overlap(
                selected_all, r0_set, len(selected_all)
            )
        r1_comparison["unmapped_raw_reference"] = raw_reference

    head_rows: List[Dict[str, Any]] = []
    for cid_key in sorted(selected_by_condition):
        info = next(c for c in conditions if c["condition_id"] == cid_key)
        med = info["condition_median_rel"]
        ranks = rank_by_condition[cid_key]
        top = selected_by_condition[cid_key]
        for h in sorted(all_heads):
            layer, head = h
            mapped = mapped_head(layer, head)
            head_rows.append({
                "condition_id": cid_key,
                "kind": info["kind"],
                "family": info["family"],
                "direction": info["direction"],
                "d": info["d"],
                "source_batches": ",".join(info["source_batches"]),
                "n_cases": info["n_cases"],
                "n_tasks": info["n_tasks"],
                "layer": layer,
                "head": head,
                "hf_head": mapped[1],
                "rank": ranks[h],
                "median_rel": med[f"{layer}:{head}"],
                "selected_top5": int(h in top),
                "selected_conditions_count": selected_counts[h],
                "selected_conditions_total": total_conditions,
                "selected_in_all_conditions": int(h in selected_all),
                "is_doc_head_12_6": int(mapped == R0_HEAD_DOC_12_6),
                "is_doc_head_24_1": int(mapped == R0_HEAD_DOC_24_1),
                "in_r0_behavior_union": int(mapped in r0_behavior),
                "in_r0_d0_union": int(mapped in r0_d0),
                "in_r0_d0_behavior_intersection": int(mapped in r0_intersection),
            })
    conditions_out = []
    for info in conditions:
        item = dict(info)
        item.pop("condition_median_rel", None)
        conditions_out.append(item)
    summary = {
        "head_mapping": head_mapping,
        "condition_definition": (
            "condition=(kind|family|direction|d)，方向为空记 (none)；"
            "每个头在任务内取 rel 中位数，再跨任务取中位数；"
            "每个条件按 (-median_rel, layer, head) 取前 39（768 的 5% 向上取整）；"
            "R1 原始 head 为 yuuka 头号，对照前映射为 hf_head"
        ),
        "conditions": conditions_out,
        "persistence": persistence,
        "doc_heads": doc_heads,
        "r0_comparison": r1_comparison,
    }
    return head_rows, summary
