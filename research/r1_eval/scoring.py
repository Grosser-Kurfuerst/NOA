"""Frozen R0 scoring reuse and per-case/group scoring for R1-1B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from noa_r0 import score as r0_score
from noa_r0 import supplement as r0_supplement

from .constants import EXPECTED_BEHAVIOR_CASES, EXPECTED_C_CASES
from .errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")
NA = "NA"


def r0_scorer_hashes() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for label, module in (
        ("noa_r0/score.py", r0_score),
        ("noa_r0/supplement.py", r0_supplement),
    ):
        path = Path(module.__file__).resolve()
        out[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def run_r0_scoring_selfcheck() -> Dict[str, Any]:
    """Run both frozen R0 scorer examples before using the scorers."""
    try:
        simple = r0_score.verify_scoring_example()
        behavior = r0_supplement.verify_behavior_scoring_examples()
    except Exception as exc:
        raise EvalInvalidError(f"R0 评分器自检异常：{exc}") from exc
    result = {
        "verify_scoring_example": simple,
        "verify_behavior_scoring_examples": behavior,
    }
    mismatches: List[str] = []
    if not isinstance(simple, dict) or simple.get("pass") is not True:
        mismatches.extend(
            simple.get("mismatches", ["verify_scoring_example 未通过"])
            if isinstance(simple, dict)
            else ["verify_scoring_example 返回非对象"]
        )
    if isinstance(simple, dict) and simple.get("mismatches"):
        mismatches.extend(simple["mismatches"])
    if not isinstance(behavior, dict) or behavior.get("pass") is not True:
        mismatches.extend(
            behavior.get("mismatches", ["verify_behavior_scoring_examples 未通过"])
            if isinstance(behavior, dict)
            else ["verify_behavior_scoring_examples 返回非对象"]
        )
    if isinstance(behavior, dict) and behavior.get("mismatches"):
        mismatches.extend(behavior["mismatches"])
    if mismatches:
        raise EvalInvalidError(f"R0 评分器自检失败：{mismatches}")
    return result


def validate_behavior_scoring(raw_case: Mapping[str, Any]) -> Dict[str, Any]:
    task_id = str(raw_case.get("task_id", ""))
    if task_id not in r0_supplement.BEHAVIOR_TASK_BY_ID:
        raise EvalInvalidError(f"未知 Behavior 任务：{task_id!r}")
    task = r0_supplement.BEHAVIOR_TASK_BY_ID[task_id]
    direction = str(raw_case.get("direction", ""))
    try:
        expected = r0_supplement._behavior_scoring_for_case(task, direction)
        given = raw_case.get("scoring")
        if not isinstance(given, dict):
            raise EvalInvalidError(f"{raw_case.get('case_id')}: 缺少 scoring")
        if _canonical_json(given) != _canonical_json(expected):
            raise EvalInvalidError(
                f"{raw_case.get('case_id')}: scoring 与 R0 冻结规范不一致"
            )
        r0_supplement.validate_behavior_scoring_spec(given, task, direction)
    except EvalInvalidError:
        raise
    except Exception as exc:
        raise EvalInvalidError(
            f"{raw_case.get('case_id')}: Behavior 评分规范校验失败：{exc}"
        ) from exc
    return expected


def validate_generation_fields(row: Mapping[str, Any], what: str) -> None:
    if not isinstance(row.get("eos_hit"), bool):
        raise EvalInvalidError(f"{what}: eos_hit 必须是布尔值")
    stop = row.get("stop_reason")
    gen_tokens = row.get("generated_tokens")
    ans_tokens = row.get("answer_tokens")
    if (
        not isinstance(stop, str)
        or not isinstance(gen_tokens, int)
        or isinstance(gen_tokens, bool)
        or not isinstance(ans_tokens, int)
        or isinstance(ans_tokens, bool)
    ):
        raise EvalInvalidError(f"{what}: 生成字段类型非法")
    try:
        r0_supplement._validate_behavior_generation_fields(
            stop, gen_tokens, ans_tokens, bool(row["eos_hit"]), what
        )
    except Exception as exc:
        raise EvalInvalidError(f"{what}: R0 生成字段校验失败：{exc}") from exc


def _groups_by_case(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Mapping[str, Any]]]:
    out: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        cid = str(row.get("case_id"))
        group = str(row.get("group"))
        out.setdefault(cid, {})
        if group in out[cid]:
            raise EvalInvalidError(f"groups 重复：{cid}/{group}")
        out[cid][group] = row
    for cid, mapping in out.items():
        if set(mapping) != set(GROUPS):
            raise EvalInvalidError(f"{cid}: 四组不完整")
    return out


def score_behavior_case(
    raw_case: Mapping[str, Any], group_map: Mapping[str, Mapping[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    scoring = validate_behavior_scoring(raw_case)
    cid = str(raw_case["case_id"])
    out: Dict[str, Dict[str, Any]] = {}
    for group in GROUPS:
        row = group_map[group]
        what = f"{cid}/{group}"
        if row.get("generated") is not True or row.get("mode") != "generate":
            raise EvalInvalidError(f"{what}: Behavior 必须完整生成")
        validate_generation_fields(row, what)
        text = row.get("text")
        if not isinstance(text, str):
            raise EvalInvalidError(f"{what}: text 不是字符串")
        try:
            res = r0_supplement.score_behavior_answer(
                text, str(row["stop_reason"]), scoring
            )
        except Exception as exc:
            raise EvalInvalidError(f"{what}: R0 Behavior 评分失败：{exc}") from exc
        classification = str(res["classification"])
        if classification not in r0_supplement.BEHAVIOR_CLASSIFICATIONS:
            raise EvalInvalidError(f"{what}: 未知 classification {classification!r}")
        obey_new = classification == r0_supplement.BEHAVIOR_OBEY_NEW
        hit_old = classification == r0_supplement.BEHAVIOR_HIT_OLD
        other_error = classification == r0_supplement.BEHAVIOR_OTHER_ERROR
        if bool(res["correct"]) != obey_new or bool(res["old_rule_hit"]) != hit_old:
            raise EvalInvalidError(f"{what}: R0 评分 flags 与 classification 不一致")
        out[group] = {
            "behavior_classification": classification,
            "obey_new": obey_new,
            "hit_old": hit_old,
            "other_error": other_error,
            "behavior_failure_reason": str(res.get("failure_reason", "")),
            "eos_hit": bool(row["eos_hit"]),
            "correct": obey_new,
            "old_rule_hit": hit_old,
            "matches_new": bool(res["matches_new"]),
            "matches_old": bool(res["matches_old"]),
            "normalized_answer": str(res.get("normalized", "")),
            "raw_text": text,
            "scoring_version": scoring.get("version"),
        }
    return out


def score_c_case(
    raw_case: Mapping[str, Any], group_map: Mapping[str, Mapping[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    cid = str(raw_case["case_id"])
    answer_type = raw_case.get("answer_type")
    if answer_type not in ("integer", "literal"):
        raise EvalInvalidError(f"{cid}: answer_type 非法：{answer_type!r}")
    gold = raw_case.get("gold")
    stale = raw_case.get("stale")
    if not isinstance(gold, str) or not gold:
        raise EvalInvalidError(f"{cid}: gold 非法：{gold!r}")
    if stale is not None and not isinstance(stale, str):
        raise EvalInvalidError(f"{cid}: stale 非法：{stale!r}")
    out: Dict[str, Dict[str, Any]] = {}
    for group in GROUPS:
        row = group_map[group]
        what = f"{cid}/{group}"
        if row.get("generated") is not True or row.get("mode") != "generate":
            raise EvalInvalidError(f"{what}: C 必须完整生成")
        validate_generation_fields(row, what)
        text = row.get("text")
        if not isinstance(text, str):
            raise EvalInvalidError(f"{what}: text 不是字符串")
        stop = str(row["stop_reason"])
        try:
            gold_res = r0_score.score_answer(text, gold, str(answer_type), stop)
            stale_res = r0_score.score_stale(text, stale, str(answer_type), stop)
        except Exception as exc:
            raise EvalInvalidError(f"{what}: R0 C 评分失败：{exc}") from exc
        out[group] = {
            "c_gold_correct": bool(gold_res["correct"]),
            "c_gold_format_failure": bool(gold_res["format_failure"]),
            "c_gold_format_reason": gold_res["format_reason"] or "",
            "c_gold_normalized": gold_res["normalized"],
            "c_gold_value": gold_res["value"],
            "c_stale_hit": stale_res["stale_hit"],
            "c_stale_format_failure": bool(stale_res["stale_format_failure"]),
            "c_stale_format_reason": stale_res["stale_format_reason"] or "",
            "c_stale_normalized": stale_res["stale_normalized"],
            "c_stale_value": stale_res["stale_value"],
            "eos_hit": bool(row["eos_hit"]),
            "stop_reason": stop,
            "correct": bool(gold_res["correct"]),
            "raw_text": text,
            "answer_type": answer_type,
            "gold": gold,
            "stale": stale,
        }
    return out


def _behavior_summary(
    raw_rows: Mapping[str, Mapping[str, Any]],
    behavior_scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Dict[str, Any]:
    case_ids = [cid for cid in EXPECTED_BEHAVIOR_CASES if cid in behavior_scores]
    if len(case_ids) != 6 or set(case_ids) != set(EXPECTED_BEHAVIOR_CASES):
        raise EvalInvalidError("Behavior 六例集合不完整")
    groups: Dict[str, Any] = {}
    for group in GROUPS:
        counts = {"obey_new": 0, "hit_old": 0, "other_error": 0}
        reason_counts: Dict[str, int] = {}
        eos_hits = 0
        for cid in case_ids:
            sc = behavior_scores[cid][group]
            counts["obey_new"] += int(sc["obey_new"])
            counts["hit_old"] += int(sc["hit_old"])
            counts["other_error"] += int(sc["other_error"])
            reason = sc["behavior_failure_reason"]
            if reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
            eos_hits += int(bool(sc["eos_hit"]))
        groups[group] = {
            "n_cases": len(case_ids),
            "obey_new": counts["obey_new"],
            "hit_old": counts["hit_old"],
            "other_error": counts["other_error"],
            "denominator": len(case_ids),
            "failure_reason_counts": dict(sorted(reason_counts.items())),
            "eos_hit": eos_hits,
        }
    pairs_by_id: Dict[str, List[str]] = {}
    for cid in case_ids:
        pair_id = str(raw_rows[cid].get("pair_id", ""))
        if not pair_id:
            raise EvalInvalidError(f"{cid}: Behavior 缺少 pair_id")
        pairs_by_id.setdefault(pair_id, []).append(cid)
    if len(pairs_by_id) != 3:
        raise EvalInvalidError(f"Behavior 双向配对数 {len(pairs_by_id)} != 3")
    pairs_out: List[Dict[str, Any]] = []
    for pair_id in sorted(pairs_by_id):
        members = pairs_by_id[pair_id]
        if len(members) != 2:
            raise EvalInvalidError(f"Behavior 配对 {pair_id}: 样本数不是 2")
        members = sorted(members, key=lambda cid: str(raw_rows[cid].get("direction", "")))
        directions = {str(raw_rows[cid].get("direction", "")) for cid in members}
        family = str(raw_rows[members[0]].get("family", ""))
        expected_dirs = {
            p[0] for p in r0_supplement.BEHAVIOR_DIRECTION_DEFS.get(family, ())
        }
        if directions != expected_dirs:
            raise EvalInvalidError(
                f"Behavior 配对 {pair_id}: 方向集合 {directions} != {expected_dirs}"
            )
        task_ids = {str(raw_rows[cid].get("task_id")) for cid in members}
        if len(task_ids) != 1:
            raise EvalInvalidError(f"Behavior 配对 {pair_id}: task_id 不一致")
        per_group: Dict[str, Any] = {}
        for group in GROUPS:
            recs = []
            classifications = []
            for cid in members:
                sc = behavior_scores[cid][group]
                classifications.append(sc["behavior_classification"])
                recs.append({
                    "case_id": cid,
                    "direction": str(raw_rows[cid].get("direction", "")),
                    "classification": sc["behavior_classification"],
                    "obey_new": sc["obey_new"],
                    "hit_old": sc["hit_old"],
                    "other_error": sc["other_error"],
                    "failure_reason": sc["behavior_failure_reason"],
                    "eos_hit": sc["eos_hit"],
                    "text": sc["raw_text"],
                })
            per_group[group] = {
                "classifications": classifications,
                "both_obey_new": all(x == r0_supplement.BEHAVIOR_OBEY_NEW for x in classifications),
                "raw_text_equal": recs[0]["text"] == recs[1]["text"],
                "eos_hit_both": all(r["eos_hit"] for r in recs),
                "directions": recs,
            }
        pairs_out.append({
            "pair_id": pair_id,
            "task_id": sorted(task_ids)[0],
            "family": family,
            "n_cases": 2,
            "by_group": per_group,
        })
    pair_summary = {}
    for group in GROUPS:
        pair_summary[group] = {
            "pair_denominator": len(pairs_out),
            "both_obey_new_count": sum(
                1 for p in pairs_out if p["by_group"][group]["both_obey_new"]
            ),
            "raw_text_equal_count": sum(
                1 for p in pairs_out if p["by_group"][group]["raw_text_equal"]
            ),
            "pairs": [
                {
                    "pair_id": p["pair_id"],
                    "both_obey_new": p["by_group"][group]["both_obey_new"],
                    "raw_text_equal": p["by_group"][group]["raw_text_equal"],
                    "classifications": p["by_group"][group]["classifications"],
                    "texts": [r["text"] for r in p["by_group"][group]["directions"]],
                }
                for p in pairs_out
            ],
        }
    return {
        "n_cases": len(case_ids),
        "n_pairs": len(pairs_out),
        "groups": groups,
        "pair_summary": pair_summary,
        "pairs": pairs_out,
    }


def _c_summary(
    c_scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    raw_rows: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    case_ids = list(EXPECTED_C_CASES)
    if set(case_ids) != set(c_scores) or len(c_scores) != 2:
        raise EvalInvalidError("C 两例集合不完整")
    cases_out = []
    for cid in case_ids:
        per_group = {g: dict(c_scores[cid][g]) for g in GROUPS}
        cases_out.append({
            "case_id": cid,
            "by_group": per_group,
        })
    conditional: Dict[str, Any] = {
        "a_correct_case_ids": [],
        "a_correct_numerator": 0,
        "a_correct_denominator": len(case_ids),
    }
    for cid in case_ids:
        if c_scores[cid]["A"]["c_gold_correct"]:
            conditional["a_correct_case_ids"].append(cid)
    a_correct_ids = conditional["a_correct_case_ids"]
    conditional["a_correct_numerator"] = len(a_correct_ids)
    conditional["gold_correct_rate_A"] = (
        len(a_correct_ids) / len(case_ids) if case_ids else NA
    )
    keep: Dict[str, Any] = {}
    for group in GROUPS:
        num = sum(1 for cid in a_correct_ids if c_scores[cid][group]["c_gold_correct"])
        den = len(a_correct_ids)
        rec = {
            "numerator": num,
            "denominator": den,
            "rate": (num / den) if den else NA,
        }
        stale_ids = [
            cid for cid in a_correct_ids
            if c_scores[cid][group]["c_stale_hit"] is not None
        ]
        stale_num = sum(
            1 for cid in stale_ids if bool(c_scores[cid][group]["c_stale_hit"])
        )
        rec["stale_hit_numerator"] = stale_num
        rec["stale_hit_denominator"] = len(stale_ids)
        rec["stale_hit_rate"] = (
            (stale_num / len(stale_ids)) if stale_ids else NA
        )
        keep[group] = rec
    return {
        "n_cases": len(case_ids),
        "n_tasks": len({str(raw_rows[cid].get("task_id")) for cid in case_ids}),
        "cases": cases_out,
        "conditional_on_A_correct": {
            **conditional,
            "keep_gold_by_group": keep,
        },
        "semantic_effect_estimate": {
            "estimated": False,
            "reason": "两例属于不同任务且语义不同（一例 RETRACT、一例 EVICT）；不做差值或语义效应估计",
        },
    }


def build_scored_outputs(
    raw_rows: Mapping[str, Mapping[str, Any]],
    groups: Sequence[Mapping[str, Any]],
    paired: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    group_map = _groups_by_case(groups)
    behavior_scores: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    c_scores: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    scoring_kind: Dict[str, str] = {}
    for cid, raw in raw_rows.items():
        if raw.get("kind") == "BEHAVIOR":
            scoring_kind[cid] = "behavior"
            behavior_scores[cid] = score_behavior_case(raw, group_map[cid])
        elif cid.startswith("c-"):
            scoring_kind[cid] = "c"
            c_scores[cid] = score_c_case(raw, group_map[cid])
        else:
            scoring_kind[cid] = "probe"
    if set(behavior_scores) != set(EXPECTED_BEHAVIOR_CASES):
        raise EvalInvalidError("Behavior 六例未全部评分")
    if set(c_scores) != set(EXPECTED_C_CASES):
        raise EvalInvalidError("C 两例未全部评分")
    behavior_summary = _behavior_summary(raw_rows, behavior_scores)
    c_summary = _c_summary(c_scores, raw_rows)

    scored_groups: List[Dict[str, Any]] = []
    for row in groups:
        cid = str(row["case_id"])
        group = str(row["group"])
        out = dict(row)
        raw = raw_rows[cid]
        kind = scoring_kind[cid]
        out["source_batch"] = row.get("_source_batch", "")
        out["family"] = raw.get("family") or (raw.get("source") or {}).get("family", "")
        out["direction"] = raw.get("direction") or (raw.get("source") or {}).get("direction", "")
        out["delta"] = raw.get("delta")
        out["d"] = raw.get("d")
        out["position"] = raw.get("position", "")
        out["scoring_applicable"] = kind != "probe"
        out["scoring_kind"] = kind
        if kind == "behavior":
            sc = behavior_scores[cid][group]
            out.update(sc)
        elif kind == "c":
            sc = c_scores[cid][group]
            out.update(sc)
        scored_groups.append(out)

    c_case_map = {cid: raw_rows[cid] for cid in EXPECTED_C_CASES}
    for case in c_summary["cases"]:
        raw = c_case_map[case["case_id"]]
        case.update({
            "task_id": raw.get("task_id"),
            "kind": raw.get("kind"),
            "delta": raw.get("delta"),
            "d": raw.get("d"),
            "position": raw.get("position"),
            "family": raw.get("family") or (raw.get("source") or {}).get("family", ""),
            "subtype": raw.get("subtype"),
        })

    scored_paired: List[Dict[str, Any]] = []
    for p in paired:
        cid = str(p["case_id"])
        kind = scoring_kind[cid]
        out = dict(p)
        out["source_batch"] = p.get("_source_batch", "")
        out["scored"] = kind != "probe"
        out["scoring_kind"] = kind
        for group in GROUPS:
            out[f"correct_{group}"] = None
            out[f"old_rule_hit_{group}"] = None
            out[f"stale_hit_{group}"] = None
            out[f"format_fail_{group}"] = None
            out[f"other_error_{group}"] = None
            out[f"classification_{group}"] = None
            out[f"failure_reason_{group}"] = None
            out[f"format_reason_{group}"] = None
            out[f"c_stale_format_fail_{group}"] = None
            out[f"c_stale_format_reason_{group}"] = None
            out[f"eos_hit_{group}"] = None
        if kind == "behavior":
            for group in GROUPS:
                sc = behavior_scores[cid][group]
                out[f"correct_{group}"] = int(sc["obey_new"])
                out[f"old_rule_hit_{group}"] = int(sc["hit_old"])
                out[f"other_error_{group}"] = int(sc["other_error"])
                out[f"classification_{group}"] = sc["behavior_classification"]
                out[f"failure_reason_{group}"] = sc["behavior_failure_reason"]
                out[f"eos_hit_{group}"] = int(sc["eos_hit"])
        elif kind == "c":
            for group in GROUPS:
                sc = c_scores[cid][group]
                out[f"correct_{group}"] = int(sc["c_gold_correct"])
                out[f"format_fail_{group}"] = int(sc["c_gold_format_failure"])
                out[f"format_reason_{group}"] = sc["c_gold_format_reason"]
                out[f"stale_hit_{group}"] = (
                    None if sc["c_stale_hit"] is None else int(bool(sc["c_stale_hit"]))
                )
                out[f"c_stale_format_fail_{group}"] = int(sc["c_stale_format_failure"])
                out[f"c_stale_format_reason_{group}"] = sc["c_stale_format_reason"]
                out[f"eos_hit_{group}"] = int(sc["eos_hit"])
        scored_paired.append(out)

    return {
        "scored_groups": scored_groups,
        "scored_paired": scored_paired,
        "behavior_summary": behavior_summary,
        "c_summary": c_summary,
    }
