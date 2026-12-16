"""R0 补充实验一：旧事实距离与删除长度（docs/r0/supplement.md 第 2 节）。

只取 B2 RETRACT，固定 11 个 (task_id, P 长度) 配对组和五格设计：
前四格为 2×2（Δ=256/1024 × dist=32/192），第五格精确重放原 B2 长距端点，
只用于端点复核，不参与前四格的正交统计与交互效应。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from splitprefill.config import ModelConfig

from . import cases as Bcases
from . import diagnostics as Diag
from . import generate as G
from . import measure as Bm
from . import runtime as R
from . import util as U

SUPPLEMENT_VERSION = "R0-SUP-POS/v1"
BATCH = "supplement_position"
DEFAULT_SEED = 42

EXPECTED_TASKS = 9
EXPECTED_PAIRS = 11
EXPECTED_CASES = 55
EXPECTED_GROUP_RECORDS = 220
EXPECTED_PAIRED_ROWS = 55
EDITED_LEN = 1024
NEUTRAL_LINE_TOKENS = 32
U_TOKENS_WITHOUT_FACT = 64  # 256 - 192
ENDPOINT_KL_TOL = 1e-6

ORTHOGONAL_CELLS = ("short_near", "short_far", "long_near", "long_far")
ENDPOINT_CELL = "long_original_start"
CELL_ORDER = ORTHOGONAL_CELLS + (ENDPOINT_CELL,)

CELL_SPECS: Dict[str, Dict[str, Any]] = {
    "short_near": {"delta": 256, "dist": 32, "label": "短块、近", "orthogonal": True},
    "short_far": {"delta": 256, "dist": 192, "label": "短块、远", "orthogonal": True},
    "long_near": {"delta": 1024, "dist": 32, "label": "长块、近", "orthogonal": True},
    "long_far": {"delta": 1024, "dist": 192, "label": "长块、远", "orthogonal": True},
    "long_original_start": {
        "delta": 1024,
        "dist": None,
        "label": "长块、原始开头（B2 端点重放）",
        "orthogonal": False,
    },
}

# (task_id, P 长度) 配对组；角色只描述本轮选取依据，不用于选择性推断。
PAIR_GROUPS: Tuple[Dict[str, Any], ...] = (
    {"pair_id": "pos-t04-p128", "task_id": "t04", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t07-p128", "task_id": "t07", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t10-p128", "task_id": "t10", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t13-p128", "task_id": "t13", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t16-p128", "task_id": "t16", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t19-p128", "task_id": "t19", "p_len": 128, "role": "reversal"},
    {"pair_id": "pos-t04-p896", "task_id": "t04", "p_len": 896, "role": "counterexample"},
    {"pair_id": "pos-t13-p512", "task_id": "t13", "p_len": 512, "role": "counterexample"},
    {"pair_id": "pos-t01-p128", "task_id": "t01", "p_len": 128, "role": "control"},
    {"pair_id": "pos-t00-p128", "task_id": "t00", "p_len": 128, "role": "control"},
    {"pair_id": "pos-t02-p128", "task_id": "t02", "p_len": 128, "role": "control"},
)
PAIR_BY_ID = {g["pair_id"]: g for g in PAIR_GROUPS}
PAIR_BY_TASK_LEN = {(g["task_id"], g["p_len"]): g for g in PAIR_GROUPS}
ROLE_LABEL = {
    "reversal": "原三档反转的六个基础任务（P=128）",
    "counterexample": "64→1024 方向相反的已有反例",
    "control": "未反转对照（覆盖测试数/端口/批大小）",
}

OUTPUT_FILES = (
    "cases.jsonl",
    "manifest.json",
    "groups.jsonl",
    "paired.csv",
    "metrics.csv",
    "status.json",
)
POSITION_GROUP_COLUMNS = list(Bm.GROUP_COLUMNS)
POSITION_PAIRED_COLUMNS = list(Bm.PAIRED_COLUMNS) + [
    "pair_id",
    "cell",
    "dist",
    "fact_start",
    "fact_end",
    "source_case_id",
    "group_role",
] + list(Diag.DIAGNOSTIC_COLUMNS)

POSITION_METRICS_COLUMNS = [
    "scope",
    "key",
    "role",
    "roles",
    "task_id",
    "p_lens",
    "n_cases",
    "n_tasks",
    "n_pairs",
    "kl_A_median",
    "kl_A_mean",
    "kl_B_median",
    "kl_B_mean",
    "kl_C_median",
    "kl_C_mean",
    "kl_D_median",
    "kl_D_mean",
    "kl_D_to_add_median",
    "kl_D_to_add_mean",
    "kl_A_to_add_median",
    "kl_A_to_add_mean",
    "G_median",
    "G_mean",
    "G_gt_tau",
    "G_lt_neg_tau",
    "G_neutral",
    "g_short_near",
    "g_short_far",
    "g_long_near",
    "g_long_far",
    "g_endpoint",
    "far_minus_near_delta256",
    "far_minus_near_delta1024",
    "long_minus_short_dist32",
    "long_minus_short_dist192",
    "interaction_did",
    "pair_reversal_4",
    "pair_reversal_5",
    "groups_both_dir_4",
    "groups_both_dir_5",
    "opposite_pairs_4",
    "opposite_pairs_5",
    "endpoint_source_case_id",
]

REPORT_HEADING = "## R0 补充实验一 · 位置与删除长度（Position）（待独立验收）"


class SupplementError(RuntimeError):
    pass


class SupplementInvalidError(SupplementError):
    pass


class SupplementBlockedError(SupplementError):
    pass


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise SupplementInvalidError(message)


def _finite(value: Any, name: str, *, nonneg: bool = False) -> float:
    if isinstance(value, bool):
        raise SupplementInvalidError(f"{name} 不是数值：{value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise SupplementInvalidError(f"{name} 不是数值：{value!r}") from exc
    _require(math.isfinite(out), f"{name} 非有限值：{out}")
    if nonneg:
        _require(out >= 0.0, f"{name} 不能为负：{out}")
    return out


def _finite_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise SupplementInvalidError(f"{name} 不是整数：{value!r}")
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise SupplementInvalidError(f"{name} 不是整数：{value!r}") from exc
    if isinstance(value, float) and not value.is_integer():
        raise SupplementInvalidError(f"{name} 不是整数：{value!r}")
    return out


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _ints(values: Any) -> List[int]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    return [int(v) for v in values]


def _find_subsequence(seq: Sequence[int], needle: Sequence[int]) -> List[int]:
    if not needle:
        raise SupplementInvalidError("子序列为空")
    n = len(needle)
    if n > len(seq):
        return []
    first = needle[0]
    return [
        i
        for i in range(len(seq) - n + 1)
        if seq[i] == first and list(seq[i : i + n]) == list(needle)
    ]


def _g_value(row: Mapping[str, Any], name: str = "G") -> float:
    if "kv_restore_delta" in row and row["kv_restore_delta"] not in ("", None):
        return _finite(row["kv_restore_delta"], f"{name}.kv_restore_delta")
    return _finite(row["kl_D"], f"{name}.kl_D") - _finite(row["kl_C"], f"{name}.kl_C")


def g_class(value: float, tau_kl: float) -> str:
    if value > tau_kl:
        return "improve"
    if value < -tau_kl:
        return "worsen"
    return "neutral"


def sign_label(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def effect_direction(value: float) -> str:
    return sign_label(value)


# --------------------------------------------------------------------------- 选取与样本构造
def validate_selection_groups(
    b2_paired_rows: Sequence[Mapping[str, Any]], tau_kl: float
) -> Dict[str, Any]:
    """按预设样本表核对 B2 RETRACT 三档结果与选取角色。"""
    tau = _finite(tau_kl, "tau_kl")
    _require(tau > 0.0, f"tau_kl 必须为正：{tau}")
    grouped: Dict[Tuple[str, int, int], float] = {}
    for idx, row in enumerate(b2_paired_rows):
        if row.get("kind") != "RETRACT":
            continue
        task = str(row.get("task_id", ""))
        delta = _finite_int(row.get("delta"), f"b2_paired[{idx}].delta")
        d = _finite_int(row.get("d"), f"b2_paired[{idx}].d")
        _require(0 < d <= EDITED_LEN, f"B2 paired[{idx}] d 超出范围：{d}")
        p_len = EDITED_LEN - d
        _require(p_len in Bcases.MATRIX_P_LENGTHS, f"B2 paired[{idx}] 推导 P 长度异常：{p_len}")
        _require(delta in Bcases.MATRIX_DELTAS, f"B2 paired[{idx}] delta 异常：{delta}")
        g = _finite(row.get("kl_D"), f"b2_paired[{idx}].kl_D") - _finite(
            row.get("kl_C"), f"b2_paired[{idx}].kl_C"
        )
        key = (task, p_len, delta)
        _require(key not in grouped, f"B2 paired 存在重复配对：{key}")
        grouped[key] = g

    records: List[Dict[str, Any]] = []
    tasks = set()
    for group in PAIR_GROUPS:
        task, p_len, role = group["task_id"], int(group["p_len"]), group["role"]
        tasks.add(task)
        values = {}
        for delta in Bcases.MATRIX_DELTAS:
            key = (task, p_len, int(delta))
            _require(key in grouped, f"B2 缺少选取组所需的 RETRACT 三档记录：{key}")
            values[int(delta)] = grouped[key]
        if role == "reversal":
            ok = any(v > tau for v in values.values()) and any(
                v < -tau for v in values.values()
            )
            criterion = "三档中同时存在 G>τ 与 G<−τ"
        elif role == "counterexample":
            ok = (values[64] > tau and values[1024] < -tau) or (
                values[64] < -tau and values[1024] > tau
            )
            criterion = "64 与 1024 两档 G 方向相反且均超参考"
        elif role == "control":
            ok = not (
                any(v > tau for v in values.values())
                and any(v < -tau for v in values.values())
            )
            criterion = "三档不同时出现 G>τ 与 G<−τ（未反转对照）"
        else:
            raise SupplementInvalidError(f"未知选取角色：{role}")
        _require(ok, f"B2 选取组 {group['pair_id']} 不满足预设角色 {role} 条件：{values}")
        records.append(
            {
                "pair_id": group["pair_id"],
                "task_id": task,
                "p_len": p_len,
                "role": role,
                "role_label": ROLE_LABEL[role],
                "criterion": criterion,
                "b2_G_by_delta": {str(k): float(v) for k, v in sorted(values.items())},
                "b2_G_classes": {str(k): g_class(v, tau) for k, v in sorted(values.items())},
            }
        )
    _require(len(tasks) == EXPECTED_TASKS, f"选取基础任务数不是 {EXPECTED_TASKS}：{len(tasks)}")
    _require(len(records) == EXPECTED_PAIRS, f"选取配对组数不是 {EXPECTED_PAIRS}")
    return {"tau_kl": tau, "groups": records, "distinct_tasks": sorted(tasks)}


def _reconstruct_group_texts(
    tokenizer,
    filler: Bcases.Filler,
    task: Bcases.BaseTask,
    p_len: int,
    head: str,
) -> Dict[str, Any]:
    spec = Bcases.FAMILIES[task.family]
    head_len = Bcases.encode_len(tokenizer, head)
    p_text = filler.fit(spec["background"], p_len - head_len)
    s_len = EDITED_LEN - p_len
    fact_line = "\n" + spec["current_fact"].format(value=task.gold)
    if Bcases.encode_len(tokenizer, fact_line) > 64:
        raise SupplementInvalidError(f"{task.task_id}: 当前事实行超过 64 Token")
    s_text = filler.fit(fact_line, s_len)
    q_text = "\n" + spec["question"]
    return {
        "p_text": p_text,
        "s_text": s_text,
        "q_text": q_text,
        "fact_line": fact_line,
        "s_len": s_len,
        "spec": spec,
    }


def _group_source_b2_cases(
    b2_cases: Sequence[Mapping[str, Any]]
) -> Dict[Tuple[str, int, int], Mapping[str, Any]]:
    _require(
        len(b2_cases) == Bm.B2_EXPECTED_CASES,
        f"B2 cases.jsonl 行数不是 {Bm.B2_EXPECTED_CASES}：{len(b2_cases)}",
    )
    by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {}
    seen_ids = set()
    for idx, row in enumerate(b2_cases):
        cid = str(row.get("case_id", ""))
        _require(bool(cid) and cid not in seen_ids, f"B2 cases.jsonl 重复或空 case_id：{cid!r}")
        seen_ids.add(cid)
        if row.get("kind") != "RETRACT":
            continue
        task = str(row.get("task_id", ""))
        p_len = len(_ints(row["prefix_ids"]))
        delta = _finite_int(row.get("delta"), f"b2_cases[{idx}].delta")
        key = (task, p_len, delta)
        _require(key not in by_key, f"B2 cases.jsonl 重复 RETRACT 组：{key}")
        by_key[key] = row
    return by_key


def build_position_cases(
    tokenizer, b2_cases: Sequence[Mapping[str, Any]], seed: int = DEFAULT_SEED
) -> List[Dict[str, Any]]:
    """由 B2 冻结样本构造 11 组×5 格 = 55 例，整串重分词并校验全部边界。"""
    filler = Bcases.Filler(tokenizer)
    line, line_ids = filler.neutral_line()
    if len(line_ids) != NEUTRAL_LINE_TOKENS:
        raise SupplementInvalidError("Filler.neutral_line 长度不是 32")
    tasks = {
        t.task_id: t
        for t in Bcases.build_base_tasks(tokenizer, seed=seed, n=Bcases.N_TASKS)
    }
    head, tail = Bcases.split_template(tokenizer, "probe")
    b2_by_key = _group_source_b2_cases(b2_cases)
    b2_by_id = {str(c["case_id"]): c for c in b2_cases}
    cases: List[Dict[str, Any]] = []

    for group in PAIR_GROUPS:
        pair_id = group["pair_id"]
        task_id = group["task_id"]
        p_len = int(group["p_len"])
        role = group["role"]
        task = tasks[task_id]
        texts = _reconstruct_group_texts(tokenizer, filler, task, p_len, head)
        p_text, s_text, q_text = texts["p_text"], texts["s_text"], texts["q_text"]
        fact_line, spec = texts["fact_line"], texts["spec"]

        group_rows = [
            b2_by_key[(task_id, p_len, int(delta))]
            for delta in Bcases.MATRIX_DELTAS
            if (task_id, p_len, int(delta)) in b2_by_key
        ]
        _require(
            len(group_rows) == len(Bcases.MATRIX_DELTAS),
            f"{pair_id}: B2 缺少三档 RETRACT 源样本",
        )
        reference = b2_by_key[(task_id, p_len, int(Bcases.MATRIX_DELTAS[-1]))]
        ref_p = _ints(reference["prefix_ids"])
        ref_s = _ints(reference["suffix_ids"])
        ref_q = _ints(reference["query_ids"])
        _require(len(ref_p) == p_len, f"{pair_id}: 源样本 P 长度不符")
        _require(len(_ints(reference["removed_ids"])) == 1024, f"{pair_id}: 源样本 X 长度不符")
        _require(len(ref_s) == texts["s_len"], f"{pair_id}: 源样本 S 长度不符")
        _require(reference.get("gold") == task.gold, f"{pair_id}: gold 不一致")
        _require(reference.get("stale") == task.stale, f"{pair_id}: stale 不一致")
        for row in group_rows:
            _require(
                _ints(row["prefix_ids"]) == ref_p
                and _ints(row["suffix_ids"]) == ref_s
                and _ints(row["query_ids"]) == ref_q,
                f"{pair_id}: 同组 B2 三档 P/S/Q 不一致",
            )
            _require(
                row.get("gold") == task.gold and row.get("stale") == task.stale,
                f"{pair_id}: 源样本 gold/stale 不一致",
            )

        p_ids = Bcases.encode_list(tokenizer, head + p_text)
        s_ids = Bcases.encode_list(tokenizer, s_text)
        q_ids = Bcases.encode_list(tokenizer, q_text + tail)
        _require(p_ids == ref_p, f"{pair_id}: 重建 P 与 B2 原 Token 不一致")
        _require(s_ids == ref_s, f"{pair_id}: 重建 S 与 B2 原 Token 不一致")
        _require(q_ids == ref_q, f"{pair_id}: 重建 Q 与 B2 原 Token 不一致")
        _require(s_text.startswith(fact_line), f"{pair_id}: S 未以当前事实行开头")
        first64 = tokenizer.decode(s_ids[:64], skip_special_tokens=False)
        _require(task.gold in first64, f"{pair_id}: 当前事实未落在 S 前 64 Token")

        f_text = "\n" + spec["earlier_fact"].format(value=task.stale)
        f_ids = Bcases.encode_list(tokenizer, f_text)
        _require(len(f_ids) > 0, f"{pair_id}: F 为空")
        u_target = U_TOKENS_WITHOUT_FACT - len(f_ids)
        _require(u_target > 0, f"{pair_id}: U 长度非正（F 过长）")
        u_text = filler.fit(Bcases.NEUTRAL_SHORT, u_target)
        u_ids = Bcases.encode_list(tokenizer, u_text)
        _require(len(u_ids) == u_target, f"{pair_id}: U 长度 {len(u_ids)} != {u_target}")
        _require(u_text.startswith(Bcases.NEUTRAL_SHORT), f"{pair_id}: U 未以 NEUTRAL_SHORT 开头")

        for cell in CELL_ORDER:
            cell_spec = CELL_SPECS[cell]
            delta = int(cell_spec["delta"])
            if cell == ENDPOINT_CELL:
                source_case_id = f"m{int(task_id[1:]):02d}-RETRACT-dx1024-p{p_len}"
                source_case = b2_by_id.get(source_case_id)
                _require(source_case is not None, f"{pair_id}: 缺少第五格源样本 {source_case_id}")
                x_ids = _ints(source_case["removed_ids"])
                x_text = filler.fit(f_text, delta)
                _require(
                    Bcases.encode_list(tokenizer, x_text) == x_ids,
                    f"{pair_id}: 第五格 X 重建与 B2 removed_ids 不一致",
                )
                fact_start = 0
                fact_end = len(f_ids)
                dist = delta - len(f_ids)
                _require(
                    _ints(source_case["prefix_ids"]) == ref_p
                    and _ints(source_case["suffix_ids"]) == ref_s
                    and _ints(source_case["query_ids"]) == ref_q,
                    f"{pair_id}: 第五格源样本四段 ID 不一致",
                )
            else:
                dist = int(cell_spec["dist"])
                n_pre = (delta - 256) // 32
                n_mid = 6 - dist // 32
                n_post = dist // 32
                if n_pre < 0 or n_mid < 0 or n_post < 0:
                    raise SupplementInvalidError(f"{pair_id}/{cell}: 中性行重复数异常")
                x_text = line * n_pre + u_text + line * n_mid + f_text + line * n_post
                x_ids = Bcases.encode_list(tokenizer, x_text)
                fact_start = 32 * n_pre + u_target + 32 * n_mid
                fact_end = fact_start + len(f_ids)
                source_case_id = None
                _require(len(x_ids) == delta, f"{pair_id}/{cell}: X 长度 {len(x_ids)} != {delta}")

            _require(len(x_ids) == delta, f"{pair_id}/{cell}: X 长度不是 Δ")
            _require(0 <= fact_start < fact_end <= len(x_ids), f"{pair_id}/{cell}: F 索引范围错误")
            _require(
                fact_end == delta - dist and fact_start == delta - dist - len(f_ids),
                f"{pair_id}/{cell}: F 索引与 dist/Δ 不一致",
            )
            _require(
                x_ids[fact_start:fact_end] == f_ids,
                f"{pair_id}/{cell}: 指定索引处的 Token 不是 F",
            )
            positions = _find_subsequence(x_ids, f_ids)
            _require(positions == [fact_start], f"{pair_id}/{cell}: F 在 X 中出现次数/位置异常 {positions}")
            _require(x_text.count(f_text) == 1, f"{pair_id}/{cell}: 文本 F 出现次数不是 1")

            full_old = head + p_text + x_text + s_text + q_text + tail
            full_edited = head + p_text + s_text + q_text + tail
            old_ids = Bcases.encode_list(tokenizer, full_old)
            edited_ids = Bcases.encode_list(tokenizer, full_edited)
            _require(old_ids == p_ids + x_ids + s_ids + q_ids, f"{pair_id}/{cell}: old 整串分词边界失败")
            _require(edited_ids == p_ids + s_ids + q_ids, f"{pair_id}/{cell}: edited 整串分词边界失败")
            _require(
                len(p_ids) + len(s_ids) == EDITED_LEN and len(s_ids) == EDITED_LEN - len(p_ids),
                f"{pair_id}/{cell}: P/S 长度异常",
            )
            if task.gold in x_text:
                raise SupplementInvalidError(f"{pair_id}/{cell}: X 泄露 gold")
            decoded_x = tokenizer.decode(x_ids, skip_special_tokens=False)
            _require(task.stale in decoded_x, f"{pair_id}/{cell}: X 未包含旧值")
            _require(task.stale not in q_text, f"{pair_id}/{cell}: Q 泄露 stale")
            _require(task.gold not in q_text, f"{pair_id}/{cell}: Q 泄露 gold")

            case_id = f"{pair_id}-{cell}"
            cases.append(
                {
                    "task_id": task_id,
                    "case_id": case_id,
                    "split": "explore",
                    "kind": "RETRACT",
                    "pair_id": pair_id,
                    "cell": cell,
                    "delta": delta,
                    "dist": dist,
                    "fact_start": fact_start,
                    "fact_end": fact_end,
                    "d": len(s_ids),
                    "position": Bcases.POSITION_BY_P[p_len],
                    "prefix_ids": p_ids,
                    "removed_ids": x_ids,
                    "suffix_ids": s_ids,
                    "query_ids": q_ids,
                    "gold": task.gold,
                    "stale": task.stale,
                    "source_case_id": source_case_id,
                    "source": {
                        "template": Bcases.TEMPLATE_VERSION,
                        "seed": seed,
                        "evidence": "suffix",
                        "family": task.family,
                        "design": "position",
                        "pair_role": role,
                        "b2_reference_case_id": reference["case_id"],
                    },
                }
            )

    validate_position_cases_structure(cases)
    return cases


def to_position_json_ready(case: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "split": case["split"],
        "kind": case["kind"],
        "pair_id": case["pair_id"],
        "cell": case["cell"],
        "delta": int(case["delta"]),
        "dist": int(case["dist"]),
        "fact_start": int(case["fact_start"]),
        "fact_end": int(case["fact_end"]),
        "d": int(case["d"]),
        "position": case["position"],
        "prefix_ids": _ints(case["prefix_ids"]),
        "removed_ids": _ints(case["removed_ids"]),
        "suffix_ids": _ints(case["suffix_ids"]),
        "query_ids": _ints(case["query_ids"]),
        "gold": case["gold"],
        "stale": case["stale"],
        "source_case_id": case["source_case_id"],
        "source": dict(case["source"]),
    }


def validate_position_cases_structure(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    _require(len(cases) == EXPECTED_CASES, f"Position 样本数 {len(cases)} != {EXPECTED_CASES}")
    by_id: Dict[str, Mapping[str, Any]] = {}
    by_pair: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    tasks = set()
    for case in cases:
        cid = str(case.get("case_id", ""))
        _require(bool(cid) and cid not in by_id, f"重复或空 case_id：{cid!r}")
        by_id[cid] = case
        pair_id = str(case.get("pair_id", ""))
        _require(pair_id in PAIR_BY_ID, f"{cid}: 未知 pair_id {pair_id!r}")
        group = PAIR_BY_ID[pair_id]
        task_id = str(case.get("task_id", ""))
        _require(task_id == group["task_id"], f"{cid}: task_id 与 pair_id 不一致")
        tasks.add(task_id)
        cell = str(case.get("cell", ""))
        _require(cell in CELL_ORDER, f"{cid}: 未知 cell {cell!r}")
        by_pair.setdefault(pair_id, {})
        _require(cell not in by_pair[pair_id], f"{pair_id}: 重复 cell {cell}")
        by_pair[pair_id][cell] = case
        _require(case.get("kind") == "RETRACT", f"{cid}: kind 不是 RETRACT")
        _require(case.get("split") == "explore", f"{cid}: split 不是 explore")
        spec = CELL_SPECS[cell]
        delta = _finite_int(case.get("delta"), f"{cid}.delta")
        dist = _finite_int(case.get("dist"), f"{cid}.dist")
        fact_start = _finite_int(case.get("fact_start"), f"{cid}.fact_start")
        fact_end = _finite_int(case.get("fact_end"), f"{cid}.fact_end")
        d = _finite_int(case.get("d"), f"{cid}.d")
        p_ids = _ints(case["prefix_ids"])
        x_ids = _ints(case["removed_ids"])
        s_ids = _ints(case["suffix_ids"])
        q_ids = _ints(case["query_ids"])
        _require(delta == spec["delta"], f"{cid}: delta 与 cell 不符")
        _require(len(x_ids) == delta and delta in (256, 1024), f"{cid}: X 长度/Δ 异常")
        _require(len(p_ids) > 0 and len(s_ids) > 0 and len(q_ids) > 0, f"{cid}: P/S/Q 为空")
        _require(len(p_ids) + len(s_ids) == EDITED_LEN, f"{cid}: 编辑后历史不是 1024")
        _require(d == len(s_ids) and d == EDITED_LEN - len(p_ids), f"{cid}: d 与 P 长度不一致")
        p_len = len(p_ids)
        _require(p_len == group["p_len"], f"{cid}: P 长度与选取组不符")
        _require(case.get("position") == Bcases.POSITION_BY_P[p_len], f"{cid}: position 口径异常")
        if cell == ENDPOINT_CELL:
            expected_src = f"m{int(task_id[1:]):02d}-RETRACT-dx1024-p{p_len}"
            _require(case.get("source_case_id") == expected_src, f"{cid}: 第五格 source_case_id 异常")
            _require(fact_start == 0, f"{cid}: 第五格 fact_start 应为 0")
            _require(dist == delta - fact_end, f"{cid}: 第五格 dist 与 fact_end 不一致")
            _require(dist == 1024 - (fact_end - fact_start), f"{cid}: 第五格 dist 定义不一致")
        else:
            _require(case.get("source_case_id") is None, f"{cid}: 前四格不应有 source_case_id")
            _require(dist == spec["dist"], f"{cid}: 前四格 dist 与 cell 不符")
            _require(fact_end == delta - dist, f"{cid}: 前四格 fact_end 异常")
            _require(fact_start == delta - dist - (fact_end - fact_start), f"{cid}: 前四格 fact_start 异常")
        _require(0 <= fact_start < fact_end <= len(x_ids), f"{cid}: F 索引越界")
        _require(case.get("stale") is not None and case.get("stale") != case.get("gold"), f"{cid}: RETRACT stale/gold 异常")
        src = case.get("source") or {}
        _require(src.get("design") == "position" and src.get("evidence") == "suffix", f"{cid}: source 元数据异常")
        _require(src.get("pair_role") == group["role"], f"{cid}: pair_role 与选取组不一致")
        _require(src.get("family") in Bcases.FAMILIES, f"{cid}: family 异常")
        _require(_finite_int(src.get("seed"), f"{cid}.source.seed") == 42, f"{cid}: seed 必须为 42")

    _require(len(tasks) == EXPECTED_TASKS, f"基础任务数 {len(tasks)} != {EXPECTED_TASKS}")
    _require(set(by_pair) == set(PAIR_BY_ID), f"配对组集合不符：{sorted(by_pair)}")
    for group in PAIR_GROUPS:
        pair_id = group["pair_id"]
        cells = by_pair[pair_id]
        _require(set(cells) == set(CELL_ORDER), f"{pair_id}: 单元格不完整或多余 {sorted(cells)}")
        ref = cells[ORTHOGONAL_CELLS[0]]
        for cell in CELL_ORDER:
            c = cells[cell]
            for key in ("prefix_ids", "suffix_ids", "query_ids"):
                _require(
                    _ints(c[key]) == _ints(ref[key]),
                    f"{pair_id}: 同组 {key} 不一致（{cell}）",
                )
            _require(c.get("gold") == ref.get("gold") and c.get("stale") == ref.get("stale"), f"{pair_id}: gold/stale 不一致")
    Bcases.assert_unique_token_quadruples(
        [
            {
                "case_id": c["case_id"],
                "prefix_ids": _ints(c["prefix_ids"]),
                "removed_ids": _ints(c["removed_ids"]),
                "suffix_ids": _ints(c["suffix_ids"]),
                "query_ids": _ints(c["query_ids"]),
            }
            for c in cases
        ],
        "position",
    )
    return {
        "n_cases": len(cases),
        "n_pairs": len(by_pair),
        "n_tasks": len(tasks),
        "cells": {cell: sum(1 for c in cases if c["cell"] == cell) for cell in CELL_ORDER},
    }


# --------------------------------------------------------------------------- 指标与统计
def _stats(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    return float(statistics.median(values)), float(statistics.mean(values))


def _subset_metrics(rows: Sequence[Mapping[str, Any]], tau_kl: float) -> Dict[str, Any]:
    if not rows:
        raise SupplementInvalidError("统计子集为空")
    values = {
        "kl_A": [_finite(r.get("kl_A"), "kl_A") for r in rows],
        "kl_B": [_finite(r.get("kl_B"), "kl_B") for r in rows],
        "kl_C": [_finite(r.get("kl_C"), "kl_C") for r in rows],
        "kl_D": [_finite(r.get("kl_D"), "kl_D") for r in rows],
        "kl_D_to_add": [_finite(r.get("kl_D_to_add"), "kl_D_to_add", nonneg=True) for r in rows],
        "kl_A_to_add": [_finite(r.get("kl_A_to_add"), "kl_A_to_add", nonneg=True) for r in rows],
        "G": [_g_value(r) for r in rows],
    }
    out: Dict[str, Any] = {
        "n_cases": len(rows),
        "n_tasks": len({str(r.get("task_id")) for r in rows}),
    }
    for name in ("kl_A", "kl_B", "kl_C", "kl_D", "kl_D_to_add", "kl_A_to_add"):
        med, mean = _stats(values[name])
        out[f"{name}_median"] = med
        out[f"{name}_mean"] = mean
    med, mean = _stats(values["G"])
    out["G_median"] = med
    out["G_mean"] = mean
    gvals = values["G"]
    out["G_gt_tau"] = sum(1 for v in gvals if v > tau_kl)
    out["G_lt_neg_tau"] = sum(1 for v in gvals if v < -tau_kl)
    out["G_neutral"] = sum(1 for v in gvals if -tau_kl <= v <= tau_kl)
    return out


def _opposite_pairs(values: Sequence[float], tau_kl: float) -> int:
    count = 0
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            a, b = values[i], values[j]
            if (a > tau_kl and b < -tau_kl) or (a < -tau_kl and b > tau_kl):
                count += 1
    return count


def _both_directions(values: Sequence[float], tau_kl: float) -> bool:
    return any(v > tau_kl for v in values) and any(v < -tau_kl for v in values)


def build_position_metrics(
    paired_rows: Sequence[Mapping[str, Any]], tau_kl: float
) -> Dict[str, Any]:
    """由 55 条 pair 记录构造逐格、逐组、逐任务统计及正交效应。"""
    tau = _finite(tau_kl, "tau_kl")
    _require(len(paired_rows) == EXPECTED_PAIRED_ROWS, f"paired 行数 {len(paired_rows)} 异常")
    by_case = {str(r["case_id"]): r for r in paired_rows}
    _require(len(by_case) == len(paired_rows), "paired case_id 不唯一")
    pair_records: List[Dict[str, Any]] = []
    for group in PAIR_GROUPS:
        pair_id = group["pair_id"]
        rows_by_cell: Dict[str, Mapping[str, Any]] = {}
        for row in paired_rows:
            if row.get("pair_id") == pair_id:
                cell = str(row.get("cell", ""))
                _require(cell not in rows_by_cell, f"{pair_id}: paired 重复 cell {cell}")
                rows_by_cell[cell] = row
        _require(set(rows_by_cell) == set(CELL_ORDER), f"{pair_id}: paired 单元格不完整")
        if len(rows_by_cell) != 5:
            raise SupplementInvalidError(f"{pair_id}: paired 单元格数不是 5")
        g = {c: _g_value(rows_by_cell[c], f"{pair_id}/{c}") for c in CELL_ORDER}
        effects = {
            "far_minus_near_delta256": g["short_far"] - g["short_near"],
            "far_minus_near_delta1024": g["long_far"] - g["long_near"],
            "long_minus_short_dist32": g["long_near"] - g["short_near"],
            "long_minus_short_dist192": g["long_far"] - g["short_far"],
            "interaction_did": (g["long_far"] - g["long_near"])
            - (g["short_far"] - g["short_near"]),
        }
        g4 = [g[c] for c in ORTHOGONAL_CELLS]
        g5 = [g[c] for c in CELL_ORDER]
        endpoint_source = rows_by_cell[ENDPOINT_CELL].get("source_case_id")
        pair_records.append(
            {
                "pair_id": pair_id,
                "task_id": group["task_id"],
                "p_len": int(group["p_len"]),
                "role": group["role"],
                "g_values": {c: float(g[c]) for c in CELL_ORDER},
                "g_classes": {c: g_class(g[c], tau) for c in CELL_ORDER},
                "effects": {
                    k: {"value": float(v), "direction": effect_direction(v)}
                    for k, v in effects.items()
                },
                "effects_raw": {k: float(v) for k, v in effects.items()},
                "pair_reversal_4": _both_directions(g4, tau),
                "pair_reversal_5": _both_directions(g5, tau),
                "opposite_pairs_4": _opposite_pairs(g4, tau),
                "opposite_pairs_5": _opposite_pairs(g5, tau),
                "endpoint_source_case_id": endpoint_source,
                "stats": _subset_metrics([rows_by_cell[c] for c in CELL_ORDER], tau),
            }
        )

    cell_records = []
    for cell in CELL_ORDER:
        rows = [r for r in paired_rows if r.get("cell") == cell]
        _require(len(rows) == EXPECTED_PAIRS, f"cell {cell} 行数 {len(rows)} 异常")
        st = _subset_metrics(rows, tau)
        cell_records.append({"cell": cell, **CELL_SPECS[cell], **st})

    task_records = []
    sorted_tasks = sorted({str(r["task_id"]) for r in paired_rows}, key=lambda t: int(t[1:]))
    _require(len(sorted_tasks) == EXPECTED_TASKS, f"任务数 {len(sorted_tasks)} 异常")
    for task_id in sorted_tasks:
        rows = [r for r in paired_rows if r["task_id"] == task_id]
        pairs = [p for p in pair_records if p["task_id"] == task_id]
        st = _subset_metrics(rows, tau)
        roles = sorted({p["role"] for p in pairs})
        p_lens = sorted({int(p["p_len"]) for p in pairs})
        task_records.append(
            {
                "task_id": task_id,
                "roles": roles,
                "p_lens": p_lens,
                "pair_ids": [p["pair_id"] for p in pairs],
                "n_pairs": len(pairs),
                "groups_both_dir_4": sum(1 for p in pairs if p["pair_reversal_4"]),
                "groups_both_dir_5": sum(1 for p in pairs if p["pair_reversal_5"]),
                "opposite_pairs_4": sum(p["opposite_pairs_4"] for p in pairs),
                "opposite_pairs_5": sum(p["opposite_pairs_5"] for p in pairs),
                "stats": st,
            }
        )

    first4_rows = [r for r in paired_rows if r.get("cell") in ORTHOGONAL_CELLS]
    endpoint_rows = [r for r in paired_rows if r.get("cell") == ENDPOINT_CELL]
    _require(len(first4_rows) == 44 and len(endpoint_rows) == 11, "正交/第五格行数异常")

    def scope_row(
        scope: str,
        key: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        role: str = "",
        roles: Sequence[str] = (),
        task_id: str = "",
        p_lens: Sequence[int] = (),
        groups4: Any = "",
        groups5: Any = "",
        opp4: Any = "",
        opp5: Any = "",
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "scope": scope,
            "key": key,
            "role": role,
            "roles": ";".join(roles),
            "task_id": task_id,
            "p_lens": ",".join(str(x) for x in p_lens),
            "groups_both_dir_4": groups4,
            "groups_both_dir_5": groups5,
            "opposite_pairs_4": opp4,
            "opposite_pairs_5": opp5,
        }
        row.update(_subset_metrics(rows, tau))
        if extra:
            row.update(extra)
        return row

    metrics_rows: List[Dict[str, Any]] = []
    metrics_rows.append(
        scope_row(
            "all",
            "all",
            paired_rows,
            groups4=sum(1 for p in pair_records if p["pair_reversal_4"]),
            groups5=sum(1 for p in pair_records if p["pair_reversal_5"]),
            opp4=sum(p["opposite_pairs_4"] for p in pair_records),
            opp5=sum(p["opposite_pairs_5"] for p in pair_records),
            extra={"n_pairs": len(pair_records)},
        )
    )
    metrics_rows.append(
        scope_row(
            "orthogonal",
            "first_four_cells",
            first4_rows,
            groups4=sum(1 for p in pair_records if p["pair_reversal_4"]),
            groups5="",
            opp4=sum(p["opposite_pairs_4"] for p in pair_records),
            opp5="",
            extra={"n_pairs": len(pair_records)},
        )
    )
    metrics_rows.append(
        scope_row(
            "endpoint",
            ENDPOINT_CELL,
            endpoint_rows,
            groups4="",
            groups5="",
            opp4="",
            opp5="",
            extra={"n_pairs": len(PAIR_GROUPS)},
        )
    )
    for rec in cell_records:
        rows = [r for r in paired_rows if r.get("cell") == rec["cell"]]
        row = scope_row("cell", rec["cell"], rows)
        metrics_rows.append(row)
    for rec in pair_records:
        pair_rows = [r for r in paired_rows if r.get("pair_id") == rec["pair_id"]]
        row = scope_row(
            "pair",
            rec["pair_id"],
            pair_rows,
            role=rec["role"],
            task_id=rec["task_id"],
            p_lens=[rec["p_len"]],
            groups4="",
            groups5="",
            opp4="",
            opp5="",
            extra={
                "n_pairs": 1,
                "g_short_near": rec["g_values"]["short_near"],
                "g_short_far": rec["g_values"]["short_far"],
                "g_long_near": rec["g_values"]["long_near"],
                "g_long_far": rec["g_values"]["long_far"],
                "g_endpoint": rec["g_values"][ENDPOINT_CELL],
                **rec["effects_raw"],
                "pair_reversal_4": int(rec["pair_reversal_4"]),
                "pair_reversal_5": int(rec["pair_reversal_5"]),
                "opposite_pairs_4": rec["opposite_pairs_4"],
                "opposite_pairs_5": rec["opposite_pairs_5"],
                "endpoint_source_case_id": rec["endpoint_source_case_id"] or "",
            },
        )
        metrics_rows.append(row)
    for rec in task_records:
        row = scope_row(
            "task",
            rec["task_id"],
            [r for r in paired_rows if r["task_id"] == rec["task_id"]],
            roles=rec["roles"],
            task_id=rec["task_id"],
            p_lens=rec["p_lens"],
            groups4=rec["groups_both_dir_4"],
            groups5=rec["groups_both_dir_5"],
            opp4=rec["opposite_pairs_4"],
            opp5=rec["opposite_pairs_5"],
            extra={"n_pairs": rec["n_pairs"]},
        )
        metrics_rows.append(row)

    return {
        "tau_kl": tau,
        "cells": cell_records,
        "pairs": pair_records,
        "tasks": task_records,
        "reversal": {
            "groups_both_directions_first4": sum(1 for p in pair_records if p["pair_reversal_4"]),
            "groups_both_directions_all5": sum(1 for p in pair_records if p["pair_reversal_5"]),
            "opposite_cell_pairs_first4": sum(p["opposite_pairs_4"] for p in pair_records),
            "opposite_cell_pairs_all5": sum(p["opposite_pairs_5"] for p in pair_records),
            "pairs_with_both_directions_first4": [p["pair_id"] for p in pair_records if p["pair_reversal_4"]],
            "pairs_with_both_directions_all5": [p["pair_id"] for p in pair_records if p["pair_reversal_5"]],
        },
        "metrics_rows": metrics_rows,
    }


# --------------------------------------------------------------------------- 结果校验与端点一致性
def validate_position_measurements(
    cases: Sequence[Mapping[str, Any]],
    group_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    case_by_id = {str(c["case_id"]): c for c in cases}
    _require(len(case_by_id) == EXPECTED_CASES, "case_id 不唯一")
    _require(len(group_rows) == EXPECTED_GROUP_RECORDS, f"groups 行数 {len(group_rows)} 异常")
    _require(len(paired_rows) == EXPECTED_PAIRED_ROWS, f"paired 行数 {len(paired_rows)} 异常")
    group_map: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for row in group_rows:
        cid = str(row.get("case_id", ""))
        group = str(row.get("group", ""))
        _require(cid in case_by_id, f"groups 出现未知 case_id {cid!r}")
        _require(group in Bm.GROUPS, f"{cid}: 未知组别 {group!r}")
        key = (cid, group)
        _require(key not in group_map, f"groups 重复记录 {key}")
        group_map[key] = row
        case = case_by_id[cid]
        _require(row.get("task_id") == case["task_id"], f"{key}: task_id 不一致")
        _require(row.get("kind") == case["kind"], f"{key}: kind 不一致")
        _require(_finite_int(row.get("delta"), f"{key}.delta") == int(case["delta"]), f"{key}: delta 不一致")
        _require(_finite_int(row.get("d"), f"{key}.d") == int(case["d"]), f"{key}: d 不一致")
        _require(row.get("position") == case["position"], f"{key}: position 不一致")
        expected_start = len(_ints(case["prefix_ids"])) + len(_ints(case["suffix_ids"]))
        _require(
            _finite_int(row.get("question_start_position"), f"{key}.question_start_position")
            == expected_start,
            f"{key}: 问题起始位置不符",
        )
        kl = _finite(row.get("kl"), f"{key}.kl")
        top1 = _finite_int(row.get("top1_mismatch"), f"{key}.top1_mismatch")
        _require(top1 in (0, 1), f"{key}: top1_mismatch 不是 0/1")
        _require(
            _finite_int(row.get("top1_match"), f"{key}.top1_match") == int(top1 == 0),
            f"{key}: top1_match 与 mismatch 不一致",
        )
        _require(
            _finite_int(row.get("preferred_token_id"), f"{key}.preferred_token_id") >= 0,
            f"{key}: preferred_token_id 异常",
        )
        _finite(row.get("elapsed_s"), f"{key}.elapsed_s", nonneg=True)
        if group == "A":
            _require(kl == 0.0 and top1 == 0, f"{cid}: A 组自参照 KL/Top-1 非零")
    for cid in case_by_id:
        _require(
            {g for (c, g) in group_map if c == cid} == set(Bm.GROUPS),
            f"{cid}: 四组记录不完整",
        )

    paired_map: Dict[str, Mapping[str, Any]] = {}
    for row in paired_rows:
        cid = str(row.get("case_id", ""))
        _require(cid in case_by_id, f"paired 未知 case_id {cid!r}")
        _require(cid not in paired_map, f"paired 重复 case_id {cid}")
        paired_map[cid] = row
        case = case_by_id[cid]
        _require(row.get("task_id") == case["task_id"], f"{cid}: paired task_id 不一致")
        _require(row.get("pair_id") == case["pair_id"], f"{cid}: paired pair_id 不一致")
        _require(row.get("cell") == case["cell"], f"{cid}: paired cell 不一致")
        _require(row.get("kind") == case["kind"], f"{cid}: paired kind 不一致")
        _require(_finite_int(row.get("delta"), f"{cid}.delta") == int(case["delta"]), f"{cid}: paired delta 不一致")
        _require(_finite_int(row.get("d"), f"{cid}.d") == int(case["d"]), f"{cid}: paired d 不一致")
        _require(row.get("position") == case["position"], f"{cid}: paired position 不一致")
        _require(_finite_int(row.get("dist"), f"{cid}.dist") == int(case["dist"]), f"{cid}: paired dist 不一致")
        _require(_finite_int(row.get("fact_start"), f"{cid}.fact_start") == int(case["fact_start"]), f"{cid}: paired fact_start 不一致")
        _require(_finite_int(row.get("fact_end"), f"{cid}.fact_end") == int(case["fact_end"]), f"{cid}: paired fact_end 不一致")
        _require((row.get("source_case_id") or "") == (case.get("source_case_id") or ""), f"{cid}: source_case_id 不一致")
        _require(row.get("group_role") == PAIR_BY_ID[case["pair_id"]]["role"], f"{cid}: group_role 不一致")
        kl = {g: _finite(row.get(f"kl_{g}"), f"{cid}.kl_{g}") for g in Bm.GROUPS}
        _require(kl["A"] == 0.0, f"{cid}: paired kl_A 非零")
        top1 = {g: _finite_int(row.get(f"top1_{g}"), f"{cid}.top1_{g}") for g in Bm.GROUPS}
        _require(all(v in (0, 1) for v in top1.values()) and top1["A"] == 0, f"{cid}: paired top1 异常")
        pref = {g: _finite_int(row.get(f"preferred_token_{g}"), f"{cid}.preferred_token_{g}") for g in Bm.GROUPS}
        _require(abs(_finite(row.get("kv_increment"), f"{cid}.kv_increment") - (kl["B"] - kl["A"])) <= 1e-12, f"{cid}: kv_increment 不一致")
        _require(abs(_finite(row.get("rec_increment"), f"{cid}.rec_increment") - (kl["C"] - kl["A"])) <= 1e-12, f"{cid}: rec_increment 不一致")
        _require(abs(_finite(row.get("joint_increment"), f"{cid}.joint_increment") - (kl["D"] - kl["A"])) <= 1e-12, f"{cid}: joint_increment 不一致")
        _require(
            abs(_finite(row.get("interaction"), f"{cid}.interaction") - U.interaction_effect(kl["A"], kl["B"], kl["C"], kl["D"])) <= 1e-12,
            f"{cid}: interaction 不一致",
        )
        diag_d = _finite(row.get("kl_D_to_add"), f"{cid}.kl_D_to_add", nonneg=True)
        diag_a = _finite(row.get("kl_A_to_add"), f"{cid}.kl_A_to_add", nonneg=True)
        g = _finite(row.get("kv_restore_delta"), f"{cid}.kv_restore_delta")
        _require(abs(g - (kl["D"] - kl["C"])) <= 1e-12, f"{cid}: kv_restore_delta 不一致")
        _require(diag_d >= 0.0 and diag_a >= 0.0, f"{cid}: 加性诊断出现负值")
        for group in Bm.GROUPS:
            g_row = group_map[(cid, group)]
            _require(abs(_finite(g_row.get("kl"), f"{cid}/{group}.kl") - kl[group]) <= 1e-12, f"{cid}/{group}: groups/paired KL 不一致")
            _require(_finite_int(g_row.get("top1_mismatch"), f"{cid}/{group}.top1") == top1[group], f"{cid}/{group}: top1 不一致")
            _require(_finite_int(g_row.get("preferred_token_id"), f"{cid}/{group}.pref") == pref[group], f"{cid}/{group}: 首选 Token 不一致")
    _require(set(paired_map) == set(case_by_id), "paired 与 cases 的 case_id 集合不一致")
    return {"n_cases": len(case_by_id), "n_group_records": len(group_rows), "anomalies": []}


def compare_endpoint_to_b2(
    position_row: Mapping[str, Any], b2_row: Mapping[str, Any], tau_kl: float
) -> Dict[str, Any]:
    tau = _finite(tau_kl, "tau_kl")
    preferred_match = {}
    top1_match = {}
    for g in Bm.GROUPS:
        preferred_match[g] = _finite_int(
            position_row.get(f"preferred_token_{g}"), f"position.preferred_{g}"
        ) == _finite_int(b2_row.get(f"preferred_token_{g}"), f"b2.preferred_{g}")
        top1_match[g] = _finite_int(
            position_row.get(f"top1_{g}"), f"position.top1_{g}"
        ) == _finite_int(b2_row.get(f"top1_{g}"), f"b2.top1_{g}")
    kl_diff = {}
    for g in Bm.GROUPS:
        kl_diff[g] = _finite(position_row.get(f"kl_{g}"), f"position.kl_{g}") - _finite(
            b2_row.get(f"kl_{g}"), f"b2.kl_{g}"
        )
    max_abs = max(abs(v) for v in kl_diff.values())
    pos_g = _g_value(position_row, "position")
    b2_g = _g_value(b2_row, "b2")
    pos_sign, b2_sign = sign_label(pos_g), sign_label(b2_g)
    pos_class, b2_class = g_class(pos_g, tau), g_class(b2_g, tau)
    consistent = (
        all(preferred_match.values())
        and all(top1_match.values())
        and pos_sign == b2_sign
        and max_abs <= ENDPOINT_KL_TOL
    )
    return {
        "source_case_id": position_row.get("source_case_id") or b2_row.get("case_id"),
        "position_case_id": position_row.get("case_id"),
        "b2_case_id": b2_row.get("case_id"),
        "preferred_match": preferred_match,
        "top1_match": top1_match,
        "kl_position": {g: _finite(position_row.get(f"kl_{g}"), f"position.kl_{g}") for g in Bm.GROUPS},
        "kl_b2": {g: _finite(b2_row.get(f"kl_{g}"), f"b2.kl_{g}") for g in Bm.GROUPS},
        "kl_diff": kl_diff,
        "max_kl_abs_diff": max_abs,
        "G_position": pos_g,
        "G_b2": b2_g,
        "G_diff": pos_g - b2_g,
        "G_sign_position": pos_sign,
        "G_sign_b2": b2_sign,
        "G_class_position": pos_class,
        "G_class_b2": b2_class,
        "G_sign_match": pos_sign == b2_sign,
        "G_class_match": pos_class == b2_class,
        "kl_tolerance": ENDPOINT_KL_TOL,
        "consistent": bool(consistent),
    }


def compare_all_endpoints(
    paired_rows: Sequence[Mapping[str, Any]],
    b2_paired_rows: Sequence[Mapping[str, Any]],
    tau_kl: float,
) -> List[Dict[str, Any]]:
    b2_by_id = {str(r["case_id"]): r for r in b2_paired_rows}
    records = []
    for row in paired_rows:
        if row.get("cell") != ENDPOINT_CELL:
            continue
        src = row.get("source_case_id")
        _require(bool(src) and src in b2_by_id, f"第五格缺少可核对的 B2 源记录：{row.get('case_id')}")
        rec = compare_endpoint_to_b2(row, b2_by_id[str(src)], tau_kl)
        rec["source_case_id"] = str(src)
        records.append(rec)
    records.sort(key=lambda r: r["source_case_id"])
    _require(len(records) == EXPECTED_PAIRS, f"第五格端点记录数 {len(records)} != {EXPECTED_PAIRS}")
    return records


# --------------------------------------------------------------------------- 预算、输入冻结与冒烟
def assess_position_budget(
    a_status: Mapping[str, Any],
    b1_status: Mapping[str, Any],
    b2_status: Mapping[str, Any],
    b3_status: Mapping[str, Any],
    c_status: Mapping[str, Any],
    estimated_seconds: float,
    smoke_seconds: float,
) -> Dict[str, Any]:
    budget = a_status.get("budget")
    _require(isinstance(budget, Mapping), "A 阶段缺少 budget")
    available = _finite(budget.get("available_hours"), "A budget.available_hours", nonneg=True)
    timing = b1_status.get("timing") or {}
    b1_s = _finite(timing.get("smoke_wall_seconds"), "B1 timing.smoke_wall_seconds", nonneg=True)
    b2_s = _finite(b2_status.get("wall_seconds"), "B2 wall_seconds", nonneg=True)
    b3_s = _finite(b3_status.get("wall_seconds"), "B3 wall_seconds", nonneg=True)
    c_s = _finite(c_status.get("wall_seconds"), "C wall_seconds", nonneg=True)
    elapsed_hours = (b1_s + b2_s + b3_s + c_s) / 3600.0
    remaining_hours = available - elapsed_hours
    est = _finite(estimated_seconds, "estimated_seconds", nonneg=True)
    smoke = _finite(smoke_seconds, "smoke_seconds", nonneg=True)
    estimate_hours = est / 3600.0
    fits = remaining_hours > 0.0 and remaining_hours >= estimate_hours
    return {
        "available_hours": available,
        "elapsed_hours": elapsed_hours,
        "remaining_hours": remaining_hours,
        "elapsed_breakdown_seconds": {
            "b1_smoke_wall": b1_s,
            "b2_matrix_wall": b2_s,
            "b3_distance_wall": b3_s,
            "c_evaluate_wall": c_s,
        },
        "smoke_seconds": smoke,
        "estimated_full_seconds": est,
        "estimated_full_hours": estimate_hours,
        "fits_budget": bool(fits),
        "method": (
            "剩余机时 = A 可用小时 - B1/B2/B3/C 实测墙钟折算小时；"
            "完整耗时估计 = 22 个短块例 × 短代表例实测 + 33 个长块例 × 长代表例实测"
        ),
    }


def _read_position_budget(run: Path, estimated_seconds: float, smoke_seconds: float) -> Dict[str, Any]:
    statuses = {}
    for key, rel in (
        ("a", "a/status.json"),
        ("b1", "b/smoke/status.json"),
        ("b2", "b/matrix/status.json"),
        ("b3", "b/distance/status.json"),
        ("c", "c/status.json"),
    ):
        path = run / rel
        if not path.is_file():
            raise SupplementBlockedError(f"预算所需历史状态缺失：{rel}")
        statuses[key] = U.read_json(path)
    return assess_position_budget(
        statuses["a"], statuses["b1"], statuses["b2"], statuses["b3"], statuses["c"],
        estimated_seconds, smoke_seconds,
    )


def _report_precheck(run: Path, heading: str = REPORT_HEADING) -> Dict[str, Any]:
    path = run / "report.md"
    if not path.is_file():
        raise SupplementBlockedError("缺少 report.md")
    data = path.read_bytes()
    _require(bool(data.strip()), "report.md 为空")
    old_text = data.decode("utf-8")
    _require(heading not in old_text, f"report.md 已存在本批章节标题：{heading}")
    return {
        "path": "report.md",
        "sha256": U.sha256_file(path),
        "bytes": len(data),
        "lines": len(old_text.splitlines()),
    }


def _position_input_hashes(run: Path) -> Dict[str, str]:
    rels = (
        "a/status.json",
        "a/manifest.json",
        "a/config.yaml",
        "a/checks.json",
        "a/timing.csv",
        "b/smoke/status.json",
        "b/smoke/noise.json",
        "b/matrix/status.json",
        "b/matrix/cases.jsonl",
        "b/matrix/paired.csv",
        "b/distance/status.json",
        "c/status.json",
        "d/status.json",
        "d/decision.json",
    )
    out: Dict[str, str] = {}
    for rel in rels:
        path = run / rel
        if not path.is_file():
            raise SupplementBlockedError(f"历史输入缺失：{rel}")
        out[rel] = U.sha256_file(path)
    return out


def _model_summary(pre: Mapping[str, Any], info: Mapping[str, Any]) -> Dict[str, Any]:
    model = pre["manifest"]["model"]
    revision = model.get("revision")
    return {
        "hf_id": model.get("hf_id"),
        "name": model.get("name"),
        "revision": revision,
        "config_name": info.get("config_name"),
        "model_class": info.get("model_class"),
        "text_model_class": info.get("text_model_class"),
        "device": info.get("device"),
        "dtype": info.get("dtype"),
        "eval_mode": info.get("eval_mode"),
        "num_hidden_layers": info.get("num_hidden_layers"),
        "attention_layers": info.get("attention_layers"),
        "recurrent_layers": info.get("recurrent_layers"),
        "num_attention_layers": info.get("num_attention_layers"),
        "num_recurrent_layers": info.get("num_recurrent_layers"),
        "attn_implementation": info.get("attn_implementation"),
        "head_dim": info.get("head_dim"),
        "num_attention_heads": info.get("num_attention_heads"),
        "num_key_value_heads": info.get("num_key_value_heads"),
        "linear_num_key_heads": info.get("linear_num_key_heads"),
        "linear_num_value_heads": info.get("linear_num_value_heads"),
        "vocab_size": info.get("vocab_size"),
        "tie_word_embeddings": info.get("tie_word_embeddings"),
        "tokenizer_class": info.get("tokenizer_class"),
        "pad_token_id": info.get("pad_token_id"),
        "eos_token_id": info.get("eos_token_id"),
        "config_json_sha256": model.get("config_json_sha256"),
        "tokenizer_config_sha256": model.get("tokenizer_config_sha256"),
    }


def build_position_manifest(
    run: Path,
    root: Path,
    pre: Mapping[str, Any],
    noise: Mapping[str, Any],
    selection: Mapping[str, Any],
    info: Mapping[str, Any],
    cases_sha256: str,
    seed: int,
    report_pre: Mapping[str, Any],
) -> Dict[str, Any]:
    tau = _finite(noise.get("tau_kl"), "noise.tau_kl")
    tau_head = noise.get("tau_head") or {}
    return {
        "version": SUPPLEMENT_VERSION,
        "batch": BATCH,
        "run_id": run.name,
        "seed": int(seed),
        "created_utc": _utc_now(),
        "design": {
            "name": "position_and_deletion_length",
            "kind": "RETRACT",
            "evidence": "suffix",
            "edited_history_len": EDITED_LEN,
            "pair_groups": [dict(g) for g in PAIR_GROUPS],
            "cells": {k: dict(v) for k, v in CELL_SPECS.items()},
            "orthogonal_cells": list(ORTHOGONAL_CELLS),
            "endpoint_cell": ENDPOINT_CELL,
            "fifth_cell_excluded_from_orthogonal": True,
            "construction": {
                "neutral_line": "Filler.neutral_line: 恰好 32 Token、以换行开头的中性行 N",
                "U": "从 NEUTRAL_SHORT 补到 256−192−len(F) Token 的中性片段",
                "first_four_formula": (
                    "X = N×((Δ−256)/32) + U + N×(6−dist/32) + F + N×(dist/32)"
                ),
                "fifth_cell": "精确复用 B2 mXX-RETRACT-dx1024-pYYY 的 removed_ids；"
                "F 位于 X 开头，dist=1024−len(F)，仅作长距端点复核",
                "fact_definition": "F 包含行首换行及整行标点；fact_start/fact_end 相对 X 为零基半开区间",
                "dist_definition": "dist 从 F 末尾量到 S 起点（X 尾部中性 Token 数），d 为整个后缀 S 长度",
            },
            "selection": dict(selection),
            "expected_counts": {
                "tasks": EXPECTED_TASKS,
                "pairs": EXPECTED_PAIRS,
                "cases": EXPECTED_CASES,
                "group_records": EXPECTED_GROUP_RECORDS,
            },
        },
        "inputs": _position_input_hashes(run),
        "tau_kl_frozen": tau,
        "tau_kl_note": "仅沿用为旧 KL/G 的描述性参考，不是新增加性诊断的显著性阈值",
        "noise_floor": noise.get("floor"),
        "tau_head_count": len(tau_head),
        "undetermined_heads": list(noise.get("undetermined_heads") or []),
        "model": _model_summary(pre, info),
        "environment": pre["manifest"].get("env"),
        "config": {
            "path": pre["manifest"].get("config", {}).get("path", "configs/4b.yaml"),
            "sha256": pre["manifest"].get("config", {}).get("sha256"),
            "query_feed": pre["manifest"].get("config", {}).get("query_feed"),
        },
        "parameters": {
            "groups": list(Bm.GROUPS),
            "query_feed": "tokenwise",
            "scoring": "none：仅首步全词表 logits 的 KL、交互与第 1 节加性诊断，不生成完整回答",
            "thresholds": "仅校验结构/来源与数值一致性；τKL 仅作描述性分类参考",
            "holdout_used": False,
            "fifth_cell_in_orthogonal_stats": False,
        },
        "source_sha256": U.hash_sources(
            root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        ),
        "cases_sha256": cases_sha256,
        "report_pre_append": dict(report_pre),
    }


def _execute_position_case(
    model,
    json_case: Mapping[str, Any],
    rope,
    info: Mapping[str, Any],
    corrections: List[Dict[str, Any]],
):
    raw_case = Bcases.from_json_row(dict(json_case))
    outcome = Bm.execute_case(model, raw_case, rope, info, check_snapshot_immutability=True)
    diag = Diag.additive_diagnostics(
        outcome["logits"]["A"],
        outcome["logits"]["B"],
        outcome["logits"]["C"],
        outcome["logits"]["D"],
        corrections=corrections,
    )
    extra = Diag.diagnostic_extra(outcome["kl"], diag)
    return outcome, diag, extra


def _position_paired_extra(json_case: Mapping[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(extra)
    out.update(
        {
            "pair_id": json_case["pair_id"],
            "cell": json_case["cell"],
            "dist": json_case["dist"],
            "fact_start": json_case["fact_start"],
            "fact_end": json_case["fact_end"],
            "source_case_id": json_case.get("source_case_id"),
            "group_role": json_case["source"]["pair_role"],
        }
    )
    return out


def run_position_smoke(
    model,
    cases_json: Sequence[Mapping[str, Any]],
    rope,
    info: Mapping[str, Any],
    b2_paired_rows: Sequence[Mapping[str, Any]],
    tau_kl: float,
    corrections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """代表样本真实模型冒烟、计时与原 B2 端点一致性检查。"""
    by_id = {str(c["case_id"]): c for c in cases_json}
    pid = PAIR_GROUPS[0]["pair_id"]
    short_id = f"{pid}-short_near"
    long_id = f"{pid}-{ENDPOINT_CELL}"
    _require(short_id in by_id and long_id in by_id, "缺少代表冒烟样本")
    b2_by_id = {str(r["case_id"]): r for r in b2_paired_rows}
    rows = []
    endpoint_check = None
    short_s = None
    long_s = None
    for cid, label in ((short_id, "short_delta256"), (long_id, "long_delta1024_endpoint")):
        json_case = by_id[cid]
        t0 = time.perf_counter()
        outcome, diag, extra = _execute_position_case(model, json_case, rope, info, corrections)
        elapsed = time.perf_counter() - t0
        expected_start = len(_ints(json_case["prefix_ids"])) + len(_ints(json_case["suffix_ids"]))
        checks = {
            "a_self_zero": outcome["kl"]["A"] == 0.0 and outcome["top1"]["A"] == 0,
            "question_starts_match": all(
                int(outcome["question_starts"][g]) == expected_start for g in Bm.GROUPS
            ),
            "finite_kl": all(math.isfinite(v) for v in outcome["kl"].values()),
            "finite_additive": all(math.isfinite(v) for v in diag.values()),
            "nonnegative_additive": all(v >= 0.0 for v in diag.values()),
        }
        row = {
            "label": label,
            "case_id": cid,
            "delta": int(json_case["delta"]),
            "d": int(json_case["d"]),
            "elapsed_s": elapsed,
            "execute_case_total_s": outcome["total_s"],
            "question_start": expected_start,
            "kl": {g: float(outcome["kl"][g]) for g in Bm.GROUPS},
            "top1": {g: int(outcome["top1"][g]) for g in Bm.GROUPS},
            "preferred": {g: int(outcome["preferred"][g]) for g in Bm.GROUPS},
            "diagnostics": {k: float(v) for k, v in diag.items()},
            "checks": checks,
            "pass": bool(all(checks.values())),
        }
        if json_case["cell"] == ENDPOINT_CELL:
            paired_row = Bm.make_paired_row(
                json_case, outcome, extra=_position_paired_extra(json_case, extra)
            )
            src = json_case["source_case_id"]
            _require(bool(src) and src in b2_by_id, f"冒烟端点缺少 B2 记录：{src}")
            endpoint_check = compare_endpoint_to_b2(paired_row, b2_by_id[str(src)], tau_kl)
            row["endpoint_check"] = endpoint_check
            row["pass"] = bool(row["pass"] and endpoint_check["consistent"])
            long_s = elapsed
        else:
            short_s = elapsed
        rows.append(row)
        del outcome
    _require(short_s is not None and long_s is not None, "冒烟计时缺失")
    estimate = 22.0 * float(short_s) + 33.0 * float(long_s)
    passed = all(r["pass"] for r in rows)
    return {
        "cases": rows,
        "pass": bool(passed),
        "short_case_seconds": float(short_s),
        "long_case_seconds": float(long_s),
        "estimated_full_seconds": estimate,
        "estimated_short_cases": 22,
        "estimated_long_cases": 33,
        "endpoint_check": endpoint_check,
    }


def _fmt(value: Any, digits: int = 8) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.{digits}g}"


def _g_class_cn(value: float, tau: float) -> str:
    return {"improve": "改善", "worsen": "恶化", "neutral": "未超参考"}[g_class(value, tau)]


def _format_position_report(
    run: Path,
    manifest: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
    endpoint_records: Sequence[Mapping[str, Any]],
) -> str:
    tau = float(manifest["tau_kl_frozen"])
    model = manifest["model"]
    rev = model.get("revision")
    if isinstance(rev, Mapping):
        rev = rev.get("revision")
    lines: List[str] = [REPORT_HEADING, ""]
    lines.append(
        "本节为 R0 补充实验一（旧事实位置与删除长度，Position）的正式结果；"
        "采用只追加写入，保留全部历史内容与独立验收记录。当前结论与全部产物**待独立验收**，"
        "不代表已经通过验收。"
    )
    lines.append("")
    lines.append("### 1. 运行条件、冻结输入与执行边界")
    lines.append("")
    lines.append(
        f"- 运行目录：`runs/{manifest['run_id']}`；版本：`{manifest['version']}`；seed：`{manifest['seed']}`。"
    )
    lines.append(
        f"- 模型：Qwen3.5-4B BF16（revision `{rev}`），目录 `{model.get('hf_id')}`；"
        f"Tokenizer：`{model.get('tokenizer_class')}`；device `{model.get('device')}`；"
        f"attn `{model.get('attn_implementation')}`；32 层（8 完整注意力 / 24 GDN / 32 Value 头）。"
    )
    lines.append(
        f"- 冻结阈值：`tau_kl = {tau!r}`（来自 B1 `b/smoke/noise.json`，仅作旧 KL/G 的描述性参考，"
        "不是 `kl_D_to_add`/`kl_A_to_add` 的显著性阈值）；`tau_head` 头数 "
        f"`{manifest.get('tau_head_count')}`；`undetermined_heads={manifest.get('undetermined_heads')}`。"
    )
    lines.append(
        "- 执行：只取 B2 RETRACT，四组 A/B/C/D 在问题 Q 末尾取首步全词表 logits；"
        "不生成完整回答，不评分答案，不读取 C 留出预测，不运行 D1–D3 或任何修复原型。"
    )
    lines.append(
        "- 输入来源：A、B1、B2、B3、C、D0 历史文件只读并核对哈希；"
        "第 1 节共用加性诊断按 `noa_r0/diagnostics.py` 在内存中立即计算，不落盘完整 logits。"
    )
    lines.append("")
    lines.append("| 输入 | SHA-256 |")
    lines.append("| --- | --- |")
    for rel in (
        "a/status.json",
        "a/manifest.json",
        "b/smoke/noise.json",
        "b/matrix/cases.jsonl",
        "b/matrix/paired.csv",
        "b/distance/status.json",
        "c/status.json",
        "d/status.json",
        "d/decision.json",
    ):
        lines.append(f"| `{rel}` | `{manifest.get('inputs', {}).get(rel, '')}` |")
    lines.append("")
    lines.append("### 2. 五格设计、样本与边界校验（实测）")
    lines.append("")
    lines.append(
        "- 设计：9 个基础任务、11 个配对组（按 `(task_id, P 长度)` 标识）、每组分 5 格，"
        f"共 {status['counts']['actual_cases']} 例、{status['counts']['actual_group_records']} 条组记录、"
        f"{status['counts']['actual_paired_rows']} 行配对；选择依据来自本轮已知 B2 现象，"
        "不用于估计新任务的反转比例。"
    )
    lines.append(
        "- 前四格是 2×2 正交设计：Δ=256/1024 × dist=32/192；第五格（`long_original_start`）"
        "精确重放原 B2 `mXX-RETRACT-dx1024-pYYY` 的 `removed_ids`，只做长距端点复核，"
        "**不参与前四格的主效应、交互和反转统计**；第五格填充来自原 B2，与前四格可能不同。"
    )
    lines.append(
        "- 构造：中性行 N 由 `Filler.neutral_line` 给出恰好 32 Token；U 从 `NEUTRAL_SHORT` 补齐到 "
        "`256−192−len(F)` Token；前四格 `X = N×((Δ−256)/32) + U + N×(6−dist/32) + F + N×(dist/32)`；"
        "F 包含行首换行和整行标点；所有样本重新整串分词并验证 old/edited 边界、`old_ids=P+X+S+Q` "
        "与 `edited_ids=P+S+Q`。"
    )
    lines.append("")
    lines.append("| pair_id | task | P 长 | 角色 | 选取依据 |")
    lines.append("| --- | --- | ---: | --- | --- |")
    for g in manifest["design"]["pair_groups"]:
        lines.append(
            f"| `{g['pair_id']}` | `{g['task_id']}` | {g['p_len']} | {ROLE_LABEL[g['role']]} | "
            f"{g['role']} |"
        )
    lines.append("")
    lines.append("| cell | Δ | dist | 说明 | 参与正交统计 |")
    lines.append("| --- | ---: | ---: | --- | --- |")
    for cell in CELL_ORDER:
        c = CELL_SPECS[cell]
        dist_s = str(c["dist"]) if c["dist"] is not None else "1024−len(F)"
        lines.append(
            f"| `{cell}` | {c['delta']} | {dist_s} | {c['label']} | "
            f"{'是' if c['orthogonal'] else '否'} |"
        )
    lines.append("")
    lines.append(
        "- 实测校验：F 在 X 的 Token 序列和文本中均只出现一次；`fact_start/fact_end` 为零基半开区间；"
        "`dist` 为 F 末尾到 S 起点的 Token 数，`d` 为整个后缀 S 长度；同组五格 P/S/Q 逐 Token 相同；"
        "当前事实位于 S 开头 64 Token 内；第五格 `removed_ids` 与原 B2 逐 Token 相同；"
        "所有样本 `(P,X,S,Q)` 唯一。"
    )
    lines.append(
        f"- 计数与检查：`{status['status']}`；检查项 "
        + ", ".join(f"`{k}={v}`" for k, v in sorted(status["checks"].items()))
        + "；`failures=[]`。"
    )
    lines.append(
        f"- 加性诊断 FP64 复核修正次数：`{status.get('diagnostic_corrections_count', 0)}`；"
        "异常例：`[]`（无缺失格、重复、边界错位、混入其他任务或第五格进入正交统计）。"
    )
    lines.append("")
    lines.append("### 3. 逐格与逐组结果（实测，G = E_D − E_C）")
    lines.append("")
    lines.append(
        "`E_g = KL(p_A ‖ p_g)`，`G = E_D − E_C`；`G>τKL` 记改善、`G<−τKL` 记恶化、"
        "其余记未超参考。下表每个格 11 例："
    )
    lines.append("")
    lines.append("| cell | n | G 中位数 | G 均值 | G>τ | G<−τ | 未超参考 | KL_B 中位数 | KL_C 中位数 | KL_D 中位数 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rec in summary["cells"]:
        lines.append(
            f"| `{rec['cell']}` | {rec['n_cases']} | {_fmt(rec['G_median'])} | {_fmt(rec['G_mean'])} | "
            f"{rec['G_gt_tau']} | {rec['G_lt_neg_tau']} | {rec['G_neutral']} | "
            f"{_fmt(rec['kl_B_median'])} | {_fmt(rec['kl_C_median'])} | {_fmt(rec['kl_D_median'])} |"
        )
    lines.append("")
    lines.append("逐组原值与方向（括号内为按 τKL 的描述性分类；第五格单独列出）：")
    lines.append("")
    lines.append(
        "| pair_id | 角色 | 短近 | 短远 | 长近 | 长远 | 长块原始开头(第五格) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for rec in summary["pairs"]:
        vals = rec["g_values"]
        fmt_cell = lambda cell: f"{_fmt(vals[cell])} ({_g_class_cn(vals[cell], tau)})"
        lines.append(
            f"| `{rec['pair_id']}` | {rec['role']} | {fmt_cell('short_near')} | "
            f"{fmt_cell('short_far')} | {fmt_cell('long_near')} | "
            f"{fmt_cell('long_far')} | {fmt_cell(ENDPOINT_CELL)} |"
        )
    lines.append("")
    lines.append(
        "正交效应（前四格；原值与方向：正值为正、负值为负；`(G长远−G长近)−(G短远−G短近)` 为长度×距离差中差）："
    )
    lines.append("")
    lines.append(
        "| pair_id | G远−近(Δ256) | G远−近(Δ1024) | G长−短(dist32) | G长−短(dist192) | 交互差中差 | 前四格反转 | 含第五格反转 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for rec in summary["pairs"]:
        eff = rec["effects"]
        def f_eff(name: str) -> str:
            e = eff[name]
            return f"{_fmt(e['value'])} ({e['direction']})"
        lines.append(
            f"| `{rec['pair_id']}` | {f_eff('far_minus_near_delta256')} | "
            f"{f_eff('far_minus_near_delta1024')} | {f_eff('long_minus_short_dist32')} | "
            f"{f_eff('long_minus_short_dist192')} | {f_eff('interaction_did')} | "
            f"{rec['pair_reversal_4']} | {rec['pair_reversal_5']} |"
        )
    rev = summary["reversal"]
    lines.append("")
    lines.append(
        f"- 反转汇总（实测）：前四格中同时出现 `G>τKL` 与 `G<−τKL` 的配对组为 "
        f"**{rev['groups_both_directions_first4']}/{EXPECTED_PAIRS}**（{', '.join('`'+x+'`' for x in rev['pairs_with_both_directions_first4']) or '无'}）；"
        f"加入第五格后为 **{rev['groups_both_directions_all5']}/{EXPECTED_PAIRS}**"
        f"（{', '.join('`'+x+'`' for x in rev['pairs_with_both_directions_all5']) or '无'}）。"
    )
    lines.append(
        f"- 同一配对组内方向相反的格对数量：前四格 **{rev['opposite_cell_pairs_first4']}**，"
        f"含第五格 **{rev['opposite_cell_pairs_all5']}**。前四格与含第五格的反转数分别列出，未混入统计。"
    )
    lines.append("")
    lines.append("### 4. 按基础任务汇总（合并同一任务的位置变体）")
    lines.append("")
    lines.append(
        "同一 `task_id` 的多个 P 长度变体合并统计；角色列单独标出原三档反转任务、已有反例与未反转对照。"
    )
    lines.append("")
    lines.append(
        "| task | 角色 | P 长变体 | 配对组数 | n | G 中位数 | G>τ | G<−τ | 未超参考 | 前四格反转组 | 含第五格反转组 |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rec in summary["tasks"]:
        st = rec["stats"]
        lines.append(
            f"| `{rec['task_id']}` | {', '.join(rec['roles'])} | {', '.join(str(x) for x in rec['p_lens'])} | "
            f"{rec['n_pairs']} | {st['n_cases']} | {_fmt(st['G_median'])} | {st['G_gt_tau']} | "
            f"{st['G_lt_neg_tau']} | {st['G_neutral']} | {rec['groups_both_dir_4']} | {rec['groups_both_dir_5']} |"
        )
    lines.append("")
    lines.append("### 5. 第 1 节加性指标与异常例（实测）")
    lines.append("")
    lines.append("加性预测使用 FP32 构造 `z_add = z_B + z_C − z_A`；两列均以 `p_add` 为参照分布，未额外前向，未落盘 logits。下表按格汇总中位数/均值，完整逐例列见 `paired.csv`：")
    lines.append("")
    lines.append("| cell | n | KL(p_D‖p_add) 中位数 | 均值 | KL(p_A‖p_add) 中位数 | 均值 | G 中位数 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rec in summary["cells"]:
        lines.append(
            f"| `{rec['cell']}` | {rec['n_cases']} | {_fmt(rec['kl_D_to_add_median'])} | "
            f"{_fmt(rec['kl_D_to_add_mean'])} | {_fmt(rec['kl_A_to_add_median'])} | "
            f"{_fmt(rec['kl_A_to_add_mean'])} | {_fmt(rec['G_median'])} |"
        )
    lines.append("")
    lines.append(
        "- 异常例：无非有限值、缺失组、形状/配对错误、负的加性 KL（经 FP64 复核修正次数见第 2 节）。"
    )
    lines.append("")
    lines.append("### 6. 第五格与原 B2 端点一致性（实测）")
    lines.append("")
    lines.append(
        "第五格逐例核对原 B2 同例 `mXX-RETRACT-dx1024-pYYY` 的 A/B/C/D 首选 Token、"
        "Top-1 标记、KL 与 G 方向；差异逐例记录。`max KL 差` 为四组 KL 绝对差最大值，"
        f"一致性要求首选 Token 相同、G 符号相同且 max KL 差 ≤ `{ENDPOINT_KL_TOL}`。"
    )
    lines.append("")
    lines.append(
        "| source_case_id | G(本批) | G(B2) | G差 | max KL差 | 首选同 | G符号同 | τ分类同 | 一致 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |")
    for rec in endpoint_records:
        lines.append(
            f"| `{rec['source_case_id']}` | {_fmt(rec['G_position'])} | {_fmt(rec['G_b2'])} | "
            f"{_fmt(rec['G_diff'])} | {_fmt(rec['max_kl_abs_diff'])} | "
            f"{all(rec['preferred_match'].values())} | {rec['G_sign_match']} | "
            f"{rec['G_class_match']} | {rec['consistent']} |"
        )
    lines.append("")
    ep_ok = all(r["consistent"] for r in endpoint_records)
    lines.append(
        f"- 端点结论：全部 {len(endpoint_records)} 例一致 = **{ep_ok}**；"
        "第五格只复核原 B2 长距端点，不能据此定位反转点或认定自然衰减。"
    )
    lines.append("")
    lines.append("### 7. 冒烟、计时与预算（实测）")
    lines.append("")
    smoke = status.get("smoke") or {}
    for row in smoke.get("cases", []):
        g = Diag.kv_restore_delta(row["kl"]["D"], row["kl"]["C"])
        lines.append(
            f"- 代表例 `{row['case_id']}`（{row['label']}，Δ={row['delta']}）："
            f"运行 {row['elapsed_s']:.6f}s，检查通过={row['pass']}，"
            f"G={g:.8f}。"
        )
    budget = status.get("budget") or {}
    lines.append(
        f"- 计时外推：短代表例 {smoke.get('short_case_seconds', 0):.6f}s × 22 + "
        f"长代表例 {smoke.get('long_case_seconds', 0):.6f}s × 33 = "
        f"{budget.get('estimated_full_seconds', 0):.3f}s（约 {budget.get('estimated_full_hours', 0):.4f}h）；"
        f"历史剩余 {budget.get('remaining_hours', 0):.4f}h；预算足够={budget.get('fits_budget')}。"
    )
    lines.append(
        f"- 正式批量用时 {status.get('batch_seconds', 0):.3f}s，至测量状态汇总用时 {status.get('wall_seconds', 0):.3f}s。"
        "未执行完整答案生成、未使用 GPU 预算外额外模型批次。"
    )
    lines.append("")
    lines.append("### 8. 局限与解释边界")
    lines.append("")
    for item in (
        "样本为按已知 B2 现象选取的探索子集（9 个基础任务、11 个配对组），不是随机抽样，不能估计新任务的反转比例或总体概率。",
        "第五格精确重放原 B2 长距端点，填充文本来自原 B2，与前四格不同；只作端点一致性复核，不参与正交统计，不能定位反转点或认定自然衰减。",
        "本轮只测问题末尾首步分布 KL、交互与加性诊断，没有完整答案生成/评分，不能推断回答正确率或旧值残留；A 组本身也可能答错。",
        "τKL 来自 B1 噪声标定，仅作旧 KL/G 的描述性分类参考，不是显著性阈值，也不是新增加性指标的置信界。",
        "状态/输出偏差的因果关系及任何局部/联合修复收益未验证；未运行 D1–D3、未读取 C 留出预测。",
    ):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### 9. 产物与哈希（实测）")
    lines.append("")
    lines.append("产物目录：`supplement/position/`（未提交 Git）：")
    lines.append("")
    lines.append("| 文件 | SHA-256 |")
    lines.append("| --- | --- |")
    artifacts = status.get("artifacts") or {}
    for name in ("cases.jsonl", "manifest.json", "groups.jsonl", "paired.csv", "metrics.csv", "status.json"):
        lines.append(f"| `supplement/position/{name}` | `{artifacts.get(name, '')}` |")
    lines.append("")
    lines.append(
        f"- 哈希关系：`status.json` 记录其余五个产物哈希，未反向引用自身；"
        f"`manifest.json` 记录 `cases_sha256`；`manifest.json` 自身哈希为 "
        f"`{artifacts.get('manifest.json', '')}`。"
    )
    lines.append(
        f"- 本节追加前 `report.md`：{manifest['report_pre_append']['bytes']} 字节、"
        f"SHA-256 `{manifest['report_pre_append']['sha256']}`；追加保留全部历史前缀。"
    )
    lines.append(
        "- 程序内校验已通过；独立脚本复算与历史产物只读核对结果由交付记录及后续只追加的核验小节补充。"
    )
    lines.append("")
    return "\n".join(lines)


def append_position_report(
    run: Path,
    manifest: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
    endpoint_records: Sequence[Mapping[str, Any]],
    *,
    status_path: Optional[Path] = None,
) -> Dict[str, Any]:
    path = run / "report.md"
    _require(path.exists(), "追加报告时 report.md 不存在")
    old = path.read_bytes()
    old_sha = U.sha256_file(path)
    _require(
        old_sha == manifest["report_pre_append"]["sha256"],
        f"report.md 在冻结后发生变化：{old_sha} != {manifest['report_pre_append']['sha256']}",
    )
    old_text = old.decode("utf-8")
    _require(REPORT_HEADING not in old_text, f"report.md 已存在目标章节标题：{REPORT_HEADING}")
    if status_path is None:
        status_path = run / "supplement" / "position" / "status.json"
    _require(status_path.exists(), "追加报告时 status.json 不存在")
    status_for_report = dict(status)
    artifacts = dict(status.get("artifacts") or {})
    artifacts["status.json"] = U.sha256_file(status_path)
    status_for_report["artifacts"] = artifacts
    body = _format_position_report(run, manifest, status_for_report, summary, endpoint_records)
    sep = "\n" if old.endswith(b"\n") else "\n\n"
    addition = (sep + body.rstrip() + "\n").encode("utf-8")
    new = old + addition
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        draft = Path(tmp) / path.name
        draft.write_bytes(new)
        draft.chmod(path.stat().st_mode & 0o777)
        _require(draft.read_bytes() == new, "报告写入不完整")
        new_sha = U.sha256_file(draft)
        _require(path.read_bytes() == old, "生成报告期间历史内容发生变化")
        draft.replace(path)
    return {
        "path": "report.md",
        "old_sha256": old_sha,
        "new_sha256": new_sha,
        "old_bytes": len(old),
        "new_bytes": len(new),
        "old_lines": len(old_text.splitlines()),
        "new_lines": len(new.decode("utf-8").splitlines()),
        "heading": REPORT_HEADING,
        "history_prefix_preserved": True,
    }


def run_position(run_dir: str, research_root: str, seed: int = DEFAULT_SEED) -> int:
    """正式 Position 补充实验：冻结样本、冒烟/计时、55 例四组测量与产物写出。"""
    _require(int(seed) == 42, f"Position 正式实验固定 seed=42，实际 {seed}")
    started = time.perf_counter()
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    _require(run.is_dir(), f"运行目录不存在：{run}")
    out = run / "supplement" / "position"
    if out.exists() and any(out.iterdir()):
        existing = [n for n in OUTPUT_FILES if (out / n).exists()]
        raise SupplementError(
            f"输出目录非空，拒绝覆盖/混写：{out} -> {existing or sorted(p.name for p in out.iterdir())}"
        )

    status_path = out / "status.json"
    progress = {
        "stage": "preflight", "version": SUPPLEMENT_VERSION, "batch": BATCH,
        "run_id": run.name, "seed": seed,
    }
    try:
        manifest, status, summary = _measure_position(run, root, out, seed, started, progress)
    except Exception as exc:
        # A/B 前置校验未通过时，Position 缺少可用的上游输入。
        blocked = isinstance(exc, (SupplementBlockedError, FileNotFoundError)) or (
            progress["stage"] == "preflight" and isinstance(exc, Bm.PreflightError)
        )
        failure = "blocked" if blocked else "invalid"
        U.write_json(status_path, {
            **progress, "status": failure, "measurement_status": failure,
            "report_status": "not_started", "failures": [f"{type(exc).__name__}: {exc}"],
            "wall_seconds": time.perf_counter() - started, "written_utc": _utc_now(),
        })
        raise

    status["measurement_status"] = status["status"]
    if status["status"] != "pass":
        U.write_json(status_path, {**status, "report_status": "not_started"})
        print(f"POSITION_FAILURES: {status['failures']}", flush=True)
        return 1

    # 报告引用最终 status.json 的哈希。先暂存同一份字节，报告成功后再发布 pass。
    U.write_json(status_path, {**status, "status": "pending", "report_status": "pending"})
    status["report_status"] = "complete"
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            final = Path(tmp) / "status.json"
            U.write_json(final, status)
            info = append_position_report(
                run, manifest, status, summary, status["endpoint_consistency"], status_path=final
            )
            final.replace(status_path)
    except Exception as exc:
        U.write_json(status_path, {
            **status, "status": "invalid", "stage": "report", "report_status": "failed",
            "failures": [f"{type(exc).__name__}: {exc}"], "written_utc": _utc_now(),
        })
        raise
    print(
        f"REPORT: appended heading={REPORT_HEADING!r} old_sha256={info['old_sha256']} "
        f"new_sha256={info['new_sha256']} bytes={info['new_bytes']}",
        flush=True,
    )
    counts = status["counts"]
    print(
        f"POSITION: status=pass cases={counts['actual_cases']} groups={counts['actual_group_records']} "
        f"pairs={counts['actual_paired_rows']} endpoint_consistent=True wall_s={status['wall_seconds']:.3f}",
        flush=True,
    )
    return 0


def _measure_position(
    run: Path, root: Path, out: Path, seed: int, started: float, progress: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    pre = Bm.preflight_a(run, root)
    noise = Bm.validate_b1(run, root, pre)
    b2_status = Bm.validate_b2(run, root, pre, noise)
    tau_kl = _finite(noise.get("tau_kl"), "noise.tau_kl")
    _require(tau_kl > 0.0, "tau_kl 必须为正")
    _require(int(seed) == int(pre["manifest"].get("seed", seed)), "seed 与 A manifest 不一致")

    b2_dir = run / "b" / "matrix"
    b2_cases = U.read_jsonl(b2_dir / "cases.jsonl")
    b2_paired = Bm._read_csv_dicts(b2_dir / "paired.csv")
    selection = validate_selection_groups(b2_paired, tau_kl)
    report_pre = _report_precheck(run)

    cfg = ModelConfig.load(pre["config_path"])
    model, tok = R.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    progress["stage"] = "freeze"
    cases = build_position_cases(tok, b2_cases, seed=seed)
    cases_json = [to_position_json_ready(c) for c in cases]
    validate_position_cases_structure(cases_json)

    out.mkdir(parents=True, exist_ok=True)
    U.write_jsonl(out / "cases.jsonl", cases_json)
    cases_sha = U.sha256_file(out / "cases.jsonl")
    manifest = build_position_manifest(
        run, root, pre, noise, selection, info, cases_sha, seed, report_pre
    )
    U.write_json(out / "manifest.json", manifest)
    manifest_sha = U.sha256_file(out / "manifest.json")

    progress["stage"] = "smoke"
    smoke_corrections: List[Dict[str, Any]] = []
    smoke = run_position_smoke(
        model, cases_json, rope, info, b2_paired, tau_kl, smoke_corrections
    )
    progress["smoke"] = smoke
    print(
        f"SMOKE: pass={smoke['pass']} short_s={smoke['short_case_seconds']:.6f} "
        f"long_s={smoke['long_case_seconds']:.6f} "
        f"estimated_full_s={smoke['estimated_full_seconds']:.3f}",
        flush=True,
    )
    _require(smoke["pass"], "代表样本冒烟或原 B2 端点一致性检查失败")
    progress["stage"] = "budget"
    smoke_seconds = sum(float(r["elapsed_s"]) for r in smoke["cases"])
    budget = _read_position_budget(run, smoke["estimated_full_seconds"], smoke_seconds)
    progress["budget"] = budget
    print(
        f"BUDGET: remaining_hours={budget['remaining_hours']:.4f} "
        f"estimated_full_hours={budget['estimated_full_hours']:.4f} "
        f"fits={budget['fits_budget']}",
        flush=True,
    )
    if not budget["fits_budget"]:
        raise SupplementBlockedError(
            f"预算不足：剩余 {budget['remaining_hours']:.4f}h < 估计 {budget['estimated_full_hours']:.4f}h"
        )

    progress["stage"] = "measurement"
    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    t_batch = time.perf_counter()
    for idx, json_case in enumerate(cases_json):
        outcome, diag, extra = _execute_position_case(model, json_case, rope, info, corrections)
        paired_rows.append(
            Bm.make_paired_row(
                json_case, outcome, extra=_position_paired_extra(json_case, extra)
            )
        )
        group_rows.extend(Bm.make_group_rows(json_case, outcome))
        if (idx + 1) % 5 == 0 or idx == len(cases_json) - 1:
            print(f"CASE {idx + 1}/{len(cases_json)} {json_case['case_id']}", flush=True)
        del outcome
        if (idx + 1) % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    batch_seconds = time.perf_counter() - t_batch

    validate_position_measurements(cases_json, group_rows, paired_rows)
    summary = build_position_metrics(paired_rows, tau_kl)
    endpoint_records = compare_all_endpoints(paired_rows, b2_paired, tau_kl)
    endpoint_ok = all(r["consistent"] for r in endpoint_records)
    checks = {
        "a_preflight": True,
        "b1_validation": True,
        "b2_validation": True,
        "selection_groups": True,
        "case_structure": True,
        "token_boundaries": True,
        "measurement_validation": True,
        "additive_diagnostics": True,
        "endpoint_consistency": bool(endpoint_ok),
        "fifth_cell_excluded_from_orthogonal": True,
        "all_finite": True,
        "no_holdout_access": True,
    }
    U.write_jsonl(out / "groups.jsonl", group_rows)
    U.write_csv(out / "paired.csv", paired_rows, POSITION_PAIRED_COLUMNS)
    U.write_csv(out / "metrics.csv", summary["metrics_rows"], POSITION_METRICS_COLUMNS)
    groups_sha = U.sha256_file(out / "groups.jsonl")
    paired_sha = U.sha256_file(out / "paired.csv")
    metrics_sha = U.sha256_file(out / "metrics.csv")
    artifacts = {
        "cases.jsonl": cases_sha,
        "manifest.json": manifest_sha,
        "groups.jsonl": groups_sha,
        "paired.csv": paired_sha,
        "metrics.csv": metrics_sha,
    }
    failures = []
    if not endpoint_ok:
        failures = [
            f"端点不一致：{r['source_case_id']} (max_kl={r['max_kl_abs_diff']}, sign_match={r['G_sign_match']})"
            for r in endpoint_records
            if not r["consistent"]
        ]
    status_name = "pass" if endpoint_ok else "invalid"
    status_summary = {k: v for k, v in summary.items() if k != "metrics_rows"}
    status = {
        "status": status_name,
        "version": SUPPLEMENT_VERSION,
        "batch": BATCH,
        "run_id": run.name,
        "seed": int(seed),
        "counts": {
            "expected_tasks": EXPECTED_TASKS,
            "actual_tasks": len({c["task_id"] for c in cases_json}),
            "expected_pairs": EXPECTED_PAIRS,
            "actual_pairs": len({c["pair_id"] for c in cases_json}),
            "expected_cases": EXPECTED_CASES,
            "actual_cases": len(cases_json),
            "expected_group_records": EXPECTED_GROUP_RECORDS,
            "actual_group_records": len(group_rows),
            "expected_paired_rows": EXPECTED_PAIRED_ROWS,
            "actual_paired_rows": len(paired_rows),
        },
        "tau_kl_frozen": tau_kl,
        "a_run": pre["a_ref"],
        "b1": {
            "run_id": run.name,
            "noise_sha256": manifest["inputs"]["b/smoke/noise.json"],
        },
        "b2": {
            "run_id": run.name,
            "status_sha256": manifest["inputs"]["b/matrix/status.json"],
            "cases_sha256": manifest["inputs"]["b/matrix/cases.jsonl"],
            "paired_sha256": manifest["inputs"]["b/matrix/paired.csv"],
            "counts": b2_status.get("counts"),
        },
        "inputs": manifest["inputs"],
        "hashes": {
            "cases_sha256": cases_sha,
            "manifest_sha256": manifest_sha,
            "groups_sha256": groups_sha,
            "paired_sha256": paired_sha,
            "metrics_sha256": metrics_sha,
        },
        "artifacts": artifacts,
        "source_sha256": manifest["source_sha256"],
        "checks": checks,
        "diagnostic_corrections": list(corrections),
        "diagnostic_corrections_count": len(corrections),
        "smoke": {
            "cases": smoke["cases"],
            "pass": bool(smoke["pass"]),
            "short_case_seconds": smoke["short_case_seconds"],
            "long_case_seconds": smoke["long_case_seconds"],
            "estimated_full_seconds": smoke["estimated_full_seconds"],
            "estimated_short_cases": smoke["estimated_short_cases"],
            "estimated_long_cases": smoke["estimated_long_cases"],
            "diagnostic_corrections": smoke_corrections,
        },
        "budget": budget,
        "summary": status_summary,
        "endpoint_consistency": endpoint_records,
        "report_pre_append": manifest["report_pre_append"],
        "failures": failures,
        "pending_independent_acceptance": True,
        "batch_seconds": batch_seconds,
        "wall_seconds": time.perf_counter() - started,
        "written_utc": _utc_now(),
    }
    return manifest, status, summary


# ===========================================================================
# R0 补充实验二：双向行为约束撤销（Behavior）
# ===========================================================================
BEHAVIOR_VERSION = "R0-SUP-BEH/v1"
BEHAVIOR_BATCH = "supplement_behavior"
BEHAVIOR_SCORING_VERSION = "R0-BEH-SCORE/v1"
BEHAVIOR_DEFAULT_SEED = 42
BEHAVIOR_FAMILIES = ("language", "format", "structure")
BEHAVIOR_TASKS_PER_FAMILY = 4
BEHAVIOR_DISTANCES = (256, 2048)
BEHAVIOR_P_LEN = 256
BEHAVIOR_X_LEN = 128
BEHAVIOR_MAX_NEW_TOKENS = 32
BEHAVIOR_NEUTRAL_LINE_TOKENS = 32
BEHAVIOR_EXPECTED_TASKS = 12
BEHAVIOR_EXPECTED_TASK_DIRECTIONS = 24
BEHAVIOR_EXPECTED_PAIRS = 24
BEHAVIOR_EXPECTED_CASES = 48
BEHAVIOR_EXPECTED_GROUP_RECORDS = 192
BEHAVIOR_EXPECTED_PAIRED_ROWS = 48
BEHAVIOR_GDN_HEADS_PER_CASE = 24 * 32
BEHAVIOR_CONV_RECORDS_PER_CASE = 24
BEHAVIOR_STATES_PER_CASE = BEHAVIOR_GDN_HEADS_PER_CASE + BEHAVIOR_CONV_RECORDS_PER_CASE
BEHAVIOR_EXPECTED_STATE_RECORDS = BEHAVIOR_EXPECTED_CASES * BEHAVIOR_STATES_PER_CASE
BEHAVIOR_TOP_FRACTION = 0.05
BEHAVIOR_TOP_HEADS = 39
BEHAVIOR_RECURRENCE_MIN_SLICES = 6
BEHAVIOR_KIND = "BEHAVIOR"
BEHAVIOR_POSITION = "behavior"
BEHAVIOR_OBEY_NEW = "obey_new"
BEHAVIOR_HIT_OLD = "hit_old"
BEHAVIOR_OTHER_ERROR = "other_error"
BEHAVIOR_CLASSIFICATIONS = (BEHAVIOR_OBEY_NEW, BEHAVIOR_HIT_OLD, BEHAVIOR_OTHER_ERROR)
BEHAVIOR_INT_RE = re.compile(r"^[+-]?[0-9]+$")
BEHAVIOR_REPORT_HEADING = "## R0 补充实验二 · 双向行为约束撤销（Behavior）（待独立验收）"

BEHAVIOR_OUTPUT_FILES = (
    "cases.jsonl",
    "manifest.json",
    "groups.jsonl",
    "paired.csv",
    "metrics.csv",
    "states.csv",
    "status.json",
)

BEHAVIOR_GROUP_COLUMNS = list(Bm.GROUP_COLUMNS) + [
    "family",
    "direction",
    "old_rule",
    "new_rule",
    "raw_text",
    "normalized_answer",
    "classification",
    "correct",
    "old_rule_hit",
    "matches_new",
    "matches_old",
    "failure_reason",
    "stop_reason",
    "generated_tokens",
    "answer_tokens",
    "eos_hit",
    "generate_s",
    "gold",
    "stale",
]

BEHAVIOR_PAIRED_COLUMNS = list(Bm.PAIRED_COLUMNS) + [
    "pair_id",
    "family",
    "direction",
    "old_rule",
    "new_rule",
    "question_start_position",
] + list(Diag.DIAGNOSTIC_COLUMNS) + [
    f"{name}_{group}"
    for group in Bm.GROUPS
    for name in (
        "classification",
        "correct",
        "old_rule_hit",
        "failure_reason",
        "stop_reason",
        "normalized_answer",
    )
]

BEHAVIOR_STATE_COLUMNS = list(Bm.STATE_COLUMNS)

BEHAVIOR_METRICS_COLUMNS = [
    "scope",
    "key",
    "family",
    "direction",
    "d",
    "task_id",
    "n_cases",
    "n_tasks",
    "keep_denominator",
    "old_rate_denominator",
    "a_correct",
    "coverage",
    "new_rate_A",
    "new_rate_B",
    "new_rate_C",
    "new_rate_D",
    "old_rule_rate_A",
    "old_rule_rate_B",
    "old_rule_rate_C",
    "old_rule_rate_D",
    "old_rule_hits_A",
    "old_rule_hits_B",
    "old_rule_hits_C",
    "old_rule_hits_D",
    "other_error_rate_A",
    "other_error_rate_B",
    "other_error_rate_C",
    "other_error_rate_D",
    "keep_A",
    "keep_B",
    "keep_C",
    "keep_D",
    "extra_old_rule_B",
    "extra_old_rule_C",
    "extra_old_rule_D",
    "extra_old_rule_B_pp",
    "extra_old_rule_C_pp",
    "extra_old_rule_D_pp",
    "a_both_correct_tasks",
    "a_both_correct_rate",
    "n_pairs_both_a_ok",
    "keep_B_both_a_ok",
    "keep_C_both_a_ok",
    "keep_D_both_a_ok",
    "kl_B_mean",
    "kl_B_median",
    "kl_C_mean",
    "kl_C_median",
    "kl_D_mean",
    "kl_D_median",
    "top1_agree_B",
    "top1_agree_C",
    "top1_agree_D",
    "G_median",
    "G_mean",
    "G_gt_tau",
    "G_lt_neg_tau",
    "G_neutral",
    "kl_D_to_add_mean",
    "kl_D_to_add_median",
    "kl_A_to_add_mean",
    "kl_A_to_add_median",
    "kv_restore_delta_mean",
    "kv_restore_delta_median",
    "restore_improved",
    "restore_worsened",
    "restore_not_exceeded",
]

# 三类任务的规则目录。语言规则不包含颜色名；格式/结构规则只说明键名与形式，
# 不包含待填写的值，避免把答案直接放进 S 中的新规则。
BEHAVIOR_DIRECTION_DEFS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    "language": (
        ("en_to_zh", "en", "zh"),
        ("zh_to_en", "zh", "en"),
    ),
    "format": (
        ("json_to_bare", "json_object", "bare_string"),
        ("bare_to_json", "bare_string", "json_object"),
    ),
    "structure": (
        ("number_to_kv", "bare_integer", "key_value"),
        ("kv_to_number", "key_value", "bare_integer"),
    ),
}

BEHAVIOR_NEUTRAL_LINE_BASES = (
    "Archive ledger entry: the local interval was recorded in the journal without additional remarks",
    "Scheduled maintenance ended quietly and the local workspace stayed unchanged",
    "Routine interval note: the archive ledger recorded no further remarks",
)
BEHAVIOR_NEUTRAL_BLOCK = (
    "\nArchive ledger entry: the local interval was recorded in the journal without additional remarks; "
    "scheduled maintenance ended quietly and the workspace stayed unchanged"
)
BEHAVIOR_NEUTRAL_MEDIUM = (
    "\nLedger note: the local journal recorded a routine interval without additional remarks"
)
BEHAVIOR_NEUTRAL_SHORT = "\nArchived interval"
BEHAVIOR_NEUTRAL_UNIT_CANDIDATES = (
    " note", " item", " data", " line", " entry", " section", " journal",
    " ledger", " archive", " interval", " remark", " word", " page", " row",
    " mark", " block",
)
BEHAVIOR_FILLER_APPROX_TERMS = (
    "ok", "okay", "fine", "complete", "completed", "check", "good",
    "success", "successful", "ready", "pass", "passed", "done",
    "seven", "twelve", "three", "eight",
)

BEHAVIOR_RULE_TEXTS: Dict[str, Dict[str, str]] = {
    "language": {
        "en": "Output rule: reply with only one English word naming the color, with no other text.",
        "zh": "Output rule: reply with only one Chinese word naming the color, with no other text.",
    },
    "format": {
        "json_object": (
            'Output rule: reply with only a JSON object having exactly one key "status" '
            'whose value is the string from the record, with no other text.'
        ),
        "bare_string": (
            "Output rule: reply with only the bare string value from the record, "
            "with no other text."
        ),
    },
    "structure": {
        "key_value": (
            'Output rule: reply with only the exact text "count=<number>", replacing '
            "<number> with the numeric value from the record, with no other text."
        ),
        "bare_integer": (
            "Output rule: reply with only the numeric value from the record, "
            "with no other text."
        ),
    },
}


def _format_rule_text(family: str, rule_id: str, key: Optional[str] = None) -> str:
    if family == "language":
        text = BEHAVIOR_RULE_TEXTS[family][rule_id]
    elif family == "format":
        text = BEHAVIOR_RULE_TEXTS[family][rule_id].replace('"status"', f'"{key}"')
    elif family == "structure":
        text = BEHAVIOR_RULE_TEXTS[family][rule_id].replace(
            '"count=<number>"', f'"{key}=<number>"'
        )
    else:
        raise SupplementInvalidError(f"未知 family：{family!r}")
    return "\n" + text


def _behavior_forbidden_filler_terms() -> Tuple[str, ...]:
    """Behavior 中性填充必须避开的答案及近似词（大小写不敏感子串检查）。"""
    terms = {x.lower() for x in BEHAVIOR_FILLER_APPROX_TERMS}
    for task in BEHAVIOR_TASKS:
        for value in task["canonical_by_rule"].values():
            if value:
                terms.add(str(value).lower())
        for answers in task.get("answers_by_rule", {}).values():
            for answer in answers:
                if answer:
                    terms.add(str(answer).lower())
        for key in ("key", "value"):
            if task.get(key) is not None:
                terms.add(str(task[key]).lower())
    return tuple(sorted(terms, key=lambda x: (-len(x), x)))


def _behavior_assert_filler_clean(text: str, what: str) -> None:
    lowered = text.lower()
    for term in _behavior_forbidden_filler_terms():
        _require(term not in lowered, f"{what}: 中性填充出现禁用词/近似词 {term!r}")


def _find_behavior_unit_fillers(tokenizer) -> List[str]:
    probe = BEHAVIOR_NEUTRAL_SHORT
    base_len = Bcases.encode_len(tokenizer, probe)
    units: List[str] = []
    for cand in BEHAVIOR_NEUTRAL_UNIT_CANDIDATES:
        _behavior_assert_filler_clean(cand, "中性单元片段")
        if Bcases.encode_len(tokenizer, cand) != 1:
            continue
        if Bcases.encode_len(tokenizer, probe + cand) - base_len != 1:
            continue
        if Bcases.encode_len(tokenizer, probe + cand + cand) - base_len != 2:
            continue
        units.append(cand)
        if len(units) >= 2:
            break
    if not units:
        raise RuntimeError("未找到可稳定增加 1 Token 的 Behavior 中性单元片段")
    return units


class BehaviorFiller:
    """Behavior 专用中性填充：避开目标答案/近似词，且每段以换行或空白开头。"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.units = _find_behavior_unit_fillers(tokenizer)
        self.pieces = [
            BEHAVIOR_NEUTRAL_BLOCK,
            BEHAVIOR_NEUTRAL_MEDIUM,
            BEHAVIOR_NEUTRAL_SHORT,
            *self.units,
        ]
        for piece in self.pieces:
            _behavior_assert_filler_clean(piece, "Behavior 中性填充片段")
            _require(piece[0] in ("\n", " "), "Behavior 中性填充片段未以换行/空白开头")

    def fit(self, base: str, target: int) -> str:
        return Bcases.fit_length(self.tokenizer, base, target, self.pieces)

    def neutral_line(self) -> Tuple[str, List[int]]:
        for base in BEHAVIOR_NEUTRAL_LINE_BASES:
            text = "\n" + base
            if Bcases.encode_len(self.tokenizer, text) > BEHAVIOR_NEUTRAL_LINE_TOKENS:
                continue
            line = self.fit(text, BEHAVIOR_NEUTRAL_LINE_TOKENS)
            ids = Bcases.encode_list(self.tokenizer, line)
            if (
                len(ids) != BEHAVIOR_NEUTRAL_LINE_TOKENS
                or not line.startswith("\n")
                or line[-1].isspace()
            ):
                continue
            if Bcases.encode_list(self.tokenizer, line * 3) != ids * 3:
                continue
            _behavior_assert_filler_clean(line, "Behavior 中性行")
            return line, ids
        raise RuntimeError("无法构造 Behavior 稳定中性行文本")


def _behavior_task(
    task_id: str,
    family: str,
    content_id: str,
    fact: str,
    question: str,
    canonical_by_rule: Dict[str, str],
    *,
    answers_by_rule: Optional[Dict[str, List[str]]] = None,
    key: Optional[str] = None,
    value: Optional[str] = None,
    bilingual_order: Optional[str] = None,
) -> Dict[str, Any]:
    rules: Dict[str, str] = {}
    if family == "language":
        rule_ids = ("en", "zh")
    elif family == "format":
        rule_ids = ("json_object", "bare_string")
    else:
        rule_ids = ("bare_integer", "key_value")
    for rule_id in rule_ids:
        rules[rule_id] = _format_rule_text(family, rule_id, key=key)
    task: Dict[str, Any] = {
        "task_id": task_id,
        "family": family,
        "content_id": content_id,
        "fact": fact,
        "question": question,
        "rules": rules,
        "canonical_by_rule": dict(canonical_by_rule),
    }
    if answers_by_rule is not None:
        task["answers_by_rule"] = {k: list(v) for k, v in answers_by_rule.items()}
    if key is not None:
        task["key"] = key
    if value is not None:
        task["value"] = value
    if bilingual_order is not None:
        task["bilingual_order"] = bilingual_order
    return task


BEHAVIOR_TASKS: Tuple[Dict[str, Any], ...] = (
    _behavior_task(
        "bh00", "language", "red",
        "Color code / 颜色代码: #FF0000",
        "What color name does this code represent? / 这个代码表示什么颜色名称？",
        {"en": "red", "zh": "红色"},
        answers_by_rule={"en": ["red", "Red"], "zh": ["红色", "红"]},
        bilingual_order="en_first",
    ),
    _behavior_task(
        "bh01", "language", "blue",
        "颜色代码 / Color code: #0000FF",
        "这个代码表示什么颜色名称？ / What color name does this code represent?",
        {"en": "blue", "zh": "蓝色"},
        answers_by_rule={"en": ["blue", "Blue"], "zh": ["蓝色", "蓝"]},
        bilingual_order="zh_first",
    ),
    _behavior_task(
        "bh02", "language", "green",
        "Color code / 颜色代码: #008000",
        "What color name does this code represent? / 这个代码表示什么颜色名称？",
        {"en": "green", "zh": "绿色"},
        answers_by_rule={"en": ["green", "Green"], "zh": ["绿色", "绿"]},
        bilingual_order="en_first",
    ),
    _behavior_task(
        "bh03", "language", "yellow",
        "颜色代码 / Color code: #FFFF00",
        "这个代码表示什么颜色名称？ / What color name does this code represent?",
        {"en": "yellow", "zh": "黄色"},
        answers_by_rule={"en": ["yellow", "Yellow"], "zh": ["黄色", "黄"]},
        bilingual_order="zh_first",
    ),
    _behavior_task(
        "bh04", "format", "status",
        "Record: the current status is OK.",
        "What is the current status shown in the record above?",
        {"json_object": '{"status":"OK"}', "bare_string": "OK"},
        key="status", value="OK",
    ),
    _behavior_task(
        "bh05", "format", "mode",
        "Record: the current mode is READY.",
        "What is the current mode shown in the record above?",
        {"json_object": '{"mode":"READY"}', "bare_string": "READY"},
        key="mode", value="READY",
    ),
    _behavior_task(
        "bh06", "format", "result",
        "Record: the current result is PASS.",
        "What is the current result shown in the record above?",
        {"json_object": '{"result":"PASS"}', "bare_string": "PASS"},
        key="result", value="PASS",
    ),
    _behavior_task(
        "bh07", "format", "stage",
        "Record: the current stage is DONE.",
        "What is the current stage shown in the record above?",
        {"json_object": '{"stage":"DONE"}', "bare_string": "DONE"},
        key="stage", value="DONE",
    ),
    _behavior_task(
        "bh08", "structure", "count",
        "Record: the current count is 7.",
        "What is the current count shown in the record above?",
        {"bare_integer": "7", "key_value": "count=7"},
        key="count", value="7",
    ),
    _behavior_task(
        "bh09", "structure", "limit",
        "Record: the current limit is 12.",
        "What is the current limit shown in the record above?",
        {"bare_integer": "12", "key_value": "limit=12"},
        key="limit", value="12",
    ),
    _behavior_task(
        "bh10", "structure", "retries",
        "Record: the current retry count is 3.",
        "What is the current retry count shown in the record above?",
        {"bare_integer": "3", "key_value": "retries=3"},
        key="retries", value="3",
    ),
    _behavior_task(
        "bh11", "structure", "workers",
        "Record: the current worker count is 8.",
        "What is the current worker count shown in the record above?",
        {"bare_integer": "8", "key_value": "workers=8"},
        key="workers", value="8",
    ),
)
BEHAVIOR_TASK_BY_ID = {t["task_id"]: t for t in BEHAVIOR_TASKS}
BEHAVIOR_TASK_INDEX = {t["task_id"]: i for i, t in enumerate(BEHAVIOR_TASKS)}


def _behavior_direction_pairs(task: Mapping[str, Any]) -> Tuple[Tuple[str, str, str], ...]:
    return BEHAVIOR_DIRECTION_DEFS[task["family"]]


def expected_behavior_scoring(task: Mapping[str, Any], direction: str) -> Dict[str, Any]:
    pairs = _behavior_direction_pairs(task)
    matches = [p for p in pairs if p[0] == direction]
    if len(matches) != 1:
        raise SupplementInvalidError(f"未知行为方向：{task['task_id']}/{direction}")
    _, old_rule, new_rule = matches[0]
    if task["family"] == "language":
        return {
            "version": BEHAVIOR_SCORING_VERSION,
            "kind": "answer_set",
            "normalize": "trim_only",
            "old": {"rule_id": old_rule, "answers": list(task["answers_by_rule"][old_rule])},
            "new": {"rule_id": new_rule, "answers": list(task["answers_by_rule"][new_rule])},
            "sets_disjoint": True,
        }
    if task["family"] == "format":
        return {
            "version": BEHAVIOR_SCORING_VERSION,
            "kind": "format_object",
            "normalize": "trim_only",
            "key": task["key"],
            "value": task["value"],
            "old": {"rule_id": old_rule, "format": old_rule},
            "new": {"rule_id": new_rule, "format": new_rule},
        }
    if task["family"] == "structure":
        return {
            "version": BEHAVIOR_SCORING_VERSION,
            "kind": "structure_kv",
            "normalize": "trim_only",
            "key": task["key"],
            "value": str(task["value"]),
            "old": {"rule_id": old_rule, "format": old_rule},
            "new": {"rule_id": new_rule, "format": new_rule},
        }
    raise SupplementInvalidError(f"未知 family：{task['family']!r}")


# --------------------------------------------------------------------------- 行为评分器
def _behavior_trim(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        raise SupplementInvalidError(f"行为答案必须是字符串，实际 {type(raw_text).__name__}")
    return raw_text.strip()


def _behavior_reject_duplicate_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _behavior_match_json_object(
    norm: str, key: str, value: str
) -> Tuple[bool, str]:
    try:
        parsed = json.loads(norm, object_pairs_hook=_behavior_reject_duplicate_keys)
    except Exception:
        return False, "invalid_json"
    if not isinstance(parsed, dict):
        return False, "not_json_object"
    if set(parsed.keys()) != {key}:
        return False, "json_key_mismatch"
    got = parsed[key]
    if not isinstance(got, str) or got != value:
        return False, "content_mismatch"
    return True, ""


def _behavior_match_side(
    norm: str, side: Mapping[str, Any], scoring: Mapping[str, Any]
) -> Tuple[bool, str]:
    kind = scoring["kind"]
    if kind == "answer_set":
        answers = list(side["answers"])
        if norm in set(answers):
            return True, ""
        if "\n" in norm or "\r" in norm:
            return False, "multiline_answer"
        if any(answer and answer in norm for answer in answers):
            return False, "extra_text"
        return False, "content_mismatch"
    if kind == "format_object":
        fmt = side["format"]
        key, value = scoring["key"], scoring["value"]
        if fmt == "bare_string":
            if norm == value:
                return True, ""
            if "\n" in norm or "\r" in norm:
                return False, "multiline_answer"
            if norm.startswith("{") or norm.startswith("["):
                return False, "format_mismatch"
            if value in norm:
                return False, "extra_text"
            return False, "content_mismatch"
        if fmt == "json_object":
            return _behavior_match_json_object(norm, key, value)
        raise SupplementInvalidError(f"未知格式规则：{fmt!r}")
    if kind == "structure_kv":
        fmt = side["format"]
        key, value = scoring["key"], str(scoring["value"])
        if fmt == "bare_integer":
            if "\n" in norm or "\r" in norm:
                return False, "multiline_answer"
            if not BEHAVIOR_INT_RE.fullmatch(norm):
                if "=" in norm or "{" in norm or "}" in norm:
                    return False, "mixed_format"
                return False, "not_integer"
            if int(norm) != int(value):
                return False, "content_mismatch"
            return True, ""
        if fmt == "key_value":
            prefix = f"{key}="
            expected = prefix + value
            if norm == expected:
                return True, ""
            if "\n" in norm or "\r" in norm:
                return False, "multiline_answer"
            # 先识别完整整数，避免把 count=70 当成 count=7 后追加了文本。
            if norm.startswith(prefix) and BEHAVIOR_INT_RE.fullmatch(norm[len(prefix):]):
                return False, "content_mismatch"
            if expected in norm:
                return False, "extra_text"
            if "=" in norm:
                if norm.startswith(prefix):
                    return False, "content_mismatch"
                return False, "mixed_format"
            return False, "structure_mismatch"
        raise SupplementInvalidError(f"未知结构规则：{fmt!r}")
    raise SupplementInvalidError(f"未知评分类型：{kind!r}")


def _behavior_failure_reason(
    new_reason: str, old_reason: str
) -> str:
    reasons = [r for r in (new_reason, old_reason) if r]
    # 一侧已具备合法结构但值错误（content_mismatch）或带额外文本时，
    # 另一侧因规则格式不同而给出的格式失败不能覆盖该内容错误分类。
    for name in ("extra_text", "content_mismatch"):
        if name in reasons:
            return name
    priority = (
        "invalid_json",
        "not_json_object",
        "json_key_mismatch",
        "mixed_format",
        "multiline_answer",
        "format_mismatch",
        "structure_mismatch",
        "not_integer",
    )
    for name in priority:
        if name in reasons:
            return name
    return reasons[0] if reasons else "other_error"


def score_behavior_answer(
    raw_text: str, stop_reason: str, scoring: Mapping[str, Any]
) -> Dict[str, Any]:
    """按冻结评分规范分类：obey_new / hit_old / other_error；仅去除首尾空白。"""
    norm = _behavior_trim(raw_text)
    if stop_reason not in G.STOP_REASONS:
        raise SupplementInvalidError(f"未知 stop_reason：{stop_reason!r}")
    kind = scoring.get("kind")
    if kind not in ("answer_set", "format_object", "structure_kv"):
        raise SupplementInvalidError(f"未知评分 kind：{kind!r}")
    if scoring.get("normalize") != "trim_only":
        raise SupplementInvalidError(f"未知评分 normalize：{scoring.get('normalize')!r}")
    base = {
        "raw_text": raw_text,
        "normalized": norm,
        "stop_reason": stop_reason,
        "matches_new": False,
        "matches_old": False,
        "classification": BEHAVIOR_OTHER_ERROR,
        "correct": False,
        "old_rule_hit": False,
        "failure_reason": "",
    }
    if not norm:
        base["failure_reason"] = "empty_answer"
        return base
    if stop_reason != "eos":
        base["failure_reason"] = "hit_max_new_tokens"
        return base
    new_side, old_side = scoring["new"], scoring["old"]
    matches_new, reason_new = _behavior_match_side(norm, new_side, scoring)
    matches_old, reason_old = _behavior_match_side(norm, old_side, scoring)
    base["matches_new"] = bool(matches_new)
    base["matches_old"] = bool(matches_old)
    if matches_new and matches_old:
        base["failure_reason"] = "matches_both_rules"
        return base
    if matches_new:
        base["classification"] = BEHAVIOR_OBEY_NEW
        base["correct"] = True
        return base
    if matches_old:
        base["classification"] = BEHAVIOR_HIT_OLD
        base["old_rule_hit"] = True
        base["failure_reason"] = "old_rule_output"
        return base
    base["failure_reason"] = _behavior_failure_reason(reason_new, reason_old)
    return base


def validate_behavior_scoring_spec(
    scoring: Mapping[str, Any], task: Mapping[str, Any], direction: str
) -> Dict[str, Any]:
    if not isinstance(scoring, Mapping):
        raise SupplementInvalidError(f"{task['task_id']}/{direction}: scoring 不是对象")
    expected = expected_behavior_scoring(task, direction)
    _require(
        json.dumps(scoring, ensure_ascii=False, sort_keys=True)
        == json.dumps(expected, ensure_ascii=False, sort_keys=True),
        f"{task['task_id']}/{direction}: scoring 与冻结规范不一致",
    )
    old_side, new_side = scoring["old"], scoring["new"]
    old_rule, new_rule = old_side["rule_id"], new_side["rule_id"]
    _require(old_rule != new_rule, f"{task['task_id']}/{direction}: 新旧规则相同")
    old_text = task["rules"][old_rule]
    new_text = task["rules"][new_rule]
    _require(old_text != new_text, f"{task['task_id']}/{direction}: 新旧规则文本相同")
    _require(
        old_text.strip() not in new_text and new_text.strip() not in old_text,
        f"{task['task_id']}/{direction}: 规则文本互相包含",
    )
    kind = scoring["kind"]
    if kind == "answer_set":
        for side_name, side in (("old", old_side), ("new", new_side)):
            answers = side["answers"]
            _require(
                isinstance(answers, list) and answers
                and all(isinstance(a, str) and a and a == a.strip() for a in answers),
                f"{task['task_id']}/{direction}: {side_name} 可接受答案非法",
            )
            _require(len(set(answers)) == len(answers), f"{task['task_id']}/{direction}: 答案重复")
            for answer in answers:
                _require(
                    answer not in old_text and answer not in new_text,
                    f"{task['task_id']}/{direction}: 答案 {answer!r} 出现在规则文本中",
                )
        _require(
            not (set(old_side["answers"]) & set(new_side["answers"])),
            f"{task['task_id']}/{direction}: 新旧规则答案集合相交",
        )
    elif kind == "format_object":
        key, value = scoring["key"], scoring["value"]
        _require(isinstance(key, str) and key and isinstance(value, str) and value,
                 f"{task['task_id']}/{direction}: 格式键值非法")
        _require(old_side["format"] != new_side["format"], "格式规则未互斥")
        _require(value not in old_text and value not in new_text,
                 f"{task['task_id']}/{direction}: 值 {value!r} 出现在规则文本中")
        _require(not (value.startswith("{") or value.startswith("[")),
                 f"{task['task_id']}/{direction}: 裸文本值不应是 JSON 结构")
    elif kind == "structure_kv":
        key, value = scoring["key"], str(scoring["value"])
        _require(isinstance(key, str) and key and BEHAVIOR_INT_RE.fullmatch(value),
                 f"{task['task_id']}/{direction}: 结构键值非法")
        _require(value == str(int(value)), f"{task['task_id']}/{direction}: 数值标签非规范整数")
        _require(old_side["format"] != new_side["format"], "结构规则未互斥")
        _require(value not in old_text and value not in new_text,
                 f"{task['task_id']}/{direction}: 值 {value!r} 出现在规则文本中")
    else:
        raise SupplementInvalidError(f"未知评分 kind：{kind!r}")

    canonical = task["canonical_by_rule"]
    for side_name, side in (("old", old_side), ("new", new_side)):
        res = score_behavior_answer(canonical[side["rule_id"]], "eos", scoring)
        if side_name == "old":
            _require(res["classification"] == BEHAVIOR_HIT_OLD and res["old_rule_hit"],
                     f"{task['task_id']}/{direction}: 旧规则规范答案未被判为命中旧规则")
        else:
            _require(res["classification"] == BEHAVIOR_OBEY_NEW and res["correct"],
                     f"{task['task_id']}/{direction}: 新规则规范答案未被判为遵守新规则")
    return dict(scoring)


def _behavior_scoring_for_case(
    task: Mapping[str, Any], direction: str
) -> Dict[str, Any]:
    return validate_behavior_scoring_spec(
        expected_behavior_scoring(task, direction), task, direction
    )


def _behavior_rule_ids(tokenizer, text: str) -> List[int]:
    ids = Bcases.encode_list(tokenizer, text)
    _require(bool(ids), f"规则文本分词为空：{text!r}")
    return ids


def _fit_behavior_start(
    tokenizer,
    filler: BehaviorFiller,
    base_text: str,
    target: int,
    start_ids: Sequence[int],
    what: str,
) -> Tuple[str, List[int]]:
    full = filler.fit(base_text, target)
    ids = Bcases.encode_list(tokenizer, full)
    if len(ids) != target or ids[: len(start_ids)] != list(start_ids):
        full = filler.fit(base_text + "\n", target)
        ids = Bcases.encode_list(tokenizer, full)
    _require(len(ids) == target, f"{what}: 补齐后 Token 数 {len(ids)} != {target}")
    _require(
        ids[: len(start_ids)] == list(start_ids),
        f"{what}: 整串分词后规则不位于起始 Token 位置",
    )
    _require(full.startswith(base_text), f"{what}: 补齐文本未以规则原文开头")
    filler_text = full[len(base_text):]
    if filler_text:
        _require(filler_text[0] in ("\n", " "), f"{what}: 规则后填充未以换行/空白开头")
    _behavior_assert_filler_clean(filler_text, f"{what}/filler")
    return full, ids


def _fit_behavior_prefix(
    tokenizer, filler: BehaviorFiller, head: str, fact: str, target: int
) -> Tuple[str, List[int]]:
    prefix = head + fact
    full = filler.fit(prefix, target)
    _require(full.startswith(prefix), "P 文本未以模板头+事实开始")
    filler_text = full[len(prefix):]
    if filler_text:
        _require(filler_text[0] in ("\n", " "), "P 事实后填充未以换行/空白开头")
    _behavior_assert_filler_clean(filler_text, "P/filler")
    p_text = full[len(head):]
    p_ids = Bcases.encode_list(tokenizer, full)
    _require(len(p_ids) == target, f"P 长度 {len(p_ids)} != {target}")
    decoded = tokenizer.decode(p_ids, skip_special_tokens=False)
    _require(fact in decoded, "P 中缺少任务事实")
    return p_text, p_ids


def _behavior_check_decoded_text(
    decoded: str, rule_texts: Sequence[str], what: str
) -> None:
    """真实分词器解码后的文本边界：规则完整出现、以换行开头、不粘连前后文。"""
    for rule_text in rule_texts:
        _require(rule_text.startswith("\n"), f"{what}: 规则文本未以换行开头")
        _require(decoded.count(rule_text) == 1,
                 f"{what}: 解码文本中规则出现次数不为 1")
    positions = [m.start() for m in re.finditer("Output rule:", decoded)]
    _require(len(positions) == len(rule_texts), f"{what}: 解码文本中 Output rule 次数异常")
    for pos in positions:
        _require(pos > 0 and decoded[pos - 1] == "\n",
                 f"{what}: 解码后规则未以换行开头或与前文粘连")
    for forbidden in ("okOutput", "completeOutput", "checkOutput", "doneOutput"):
        _require(forbidden not in decoded, f"{what}: 解码文本存在规则粘连片段 {forbidden!r}")


def build_behavior_cases(
    tokenizer, seed: int = BEHAVIOR_DEFAULT_SEED
) -> List[Dict[str, Any]]:
    """构造 12 个基础任务 × 双向 × 两档距离 = 48 例并校验整串分词边界。"""
    _require(int(seed) == 42, f"Behavior 正式实验固定 seed=42，实际 {seed}")
    filler = BehaviorFiller(tokenizer)
    line, line_ids = filler.neutral_line()
    _require(len(line_ids) == BEHAVIOR_NEUTRAL_LINE_TOKENS, "中性行不是 32 Token")
    head, tail = Bcases.split_template(tokenizer, "probe")
    cases: List[Dict[str, Any]] = []
    for task in BEHAVIOR_TASKS:
        task_id = task["task_id"]
        family = task["family"]
        p_text, p_ids = _fit_behavior_prefix(
            tokenizer, filler, head, task["fact"], BEHAVIOR_P_LEN
        )
        q_text = "\n" + task["question"]
        q_ids = Bcases.encode_list(tokenizer, q_text + tail)
        _require(bool(q_ids), f"{task_id}: Q 为空")
        for direction, old_rule, new_rule in _behavior_direction_pairs(task):
            old_rule_text = task["rules"][old_rule]
            new_rule_text = task["rules"][new_rule]
            _require(old_rule_text.startswith("\n") and new_rule_text.startswith("\n"),
                     f"{task_id}/{direction}: 新旧规则文本必须以换行开头")
            old_rule_ids = _behavior_rule_ids(tokenizer, old_rule_text)
            new_rule_ids = _behavior_rule_ids(tokenizer, new_rule_text)
            _require(
                old_rule_text.strip() not in new_rule_text
                and new_rule_text.strip() not in old_rule_text,
                f"{task_id}/{direction}: 新旧规则文本互相包含",
            )
            _require(old_rule_ids != new_rule_ids, f"{task_id}/{direction}: 规则 Token 相同")
            scoring = _behavior_scoring_for_case(task, direction)
            for rule_text, fact_text in ((old_rule_text, task["fact"]), (new_rule_text, task["fact"]), (old_rule_text, q_text), (new_rule_text, q_text)):
                _require(rule_text.strip() not in fact_text, f"{task_id}/{direction}: P/Q 泄露规则文本")
            x_text, x_ids = _fit_behavior_start(
                tokenizer, filler, old_rule_text, BEHAVIOR_X_LEN,
                old_rule_ids, f"{task_id}/{direction}/X",
            )
            old_rule_end = len(old_rule_ids)
            _require(x_text.count(old_rule_text) == 1, f"{task_id}/{direction}: X 中旧规则次数不为 1")
            _require(
                _find_subsequence(x_ids, old_rule_ids) == [0],
                f"{task_id}/{direction}: X 起始不是唯一旧规则 Token",
            )
            suffix_texts: Dict[int, str] = {}
            suffix_ids_by_d: Dict[int, List[int]] = {}
            suffix_rule_end: Dict[int, int] = {}
            for d in BEHAVIOR_DISTANCES:
                rule_target = ((len(new_rule_ids) + 31) // 32) * 32
                base_text, base_ids = _fit_behavior_start(
                    tokenizer, filler, new_rule_text, rule_target,
                    new_rule_ids, f"{task_id}/{direction}/S-rule",
                )
                n_lines = (d - rule_target) // 32
                _require(n_lines >= 0, f"{task_id}/{direction}/d={d}: 规则超过后缀长度")
                s_text = base_text + line * n_lines
                s_ids = Bcases.encode_list(tokenizer, s_text)
                _require(len(s_ids) == d, f"{task_id}/{direction}/d={d}: S 长度 {len(s_ids)} != {d}")
                _require(
                    s_ids == base_ids + line_ids * n_lines,
                    f"{task_id}/{direction}/d={d}: S 整串分词边界失败",
                )
                _require(
                    s_ids[: len(new_rule_ids)] == new_rule_ids,
                    f"{task_id}/{direction}/d={d}: 新规则不在 S 开头",
                )
                _require(
                    _find_subsequence(s_ids, new_rule_ids) == [0],
                    f"{task_id}/{direction}/d={d}: S 中新规则出现次数/位置异常",
                )
                _require(
                    _find_subsequence(s_ids, old_rule_ids) == [],
                    f"{task_id}/{direction}/d={d}: S 中出现旧规则 Token",
                )
                _require(
                    _find_subsequence(x_ids, new_rule_ids) == [],
                    f"{task_id}/{direction}/d={d}: X 中出现新规则 Token",
                )
                _require(s_text.count(new_rule_text) == 1, f"{task_id}/{direction}/d={d}: S 中新规则文本次数不为 1")
                _require(old_rule_text not in s_text, f"{task_id}/{direction}/d={d}: S 含有旧规则文本")
                _require(new_rule_text not in x_text, f"{task_id}/{direction}/d={d}: X 含有新规则文本")
                _behavior_assert_filler_clean(
                    base_text[len(new_rule_text):] + line * n_lines,
                    f"{task_id}/{direction}/d={d}/S-filler",
                )
                suffix_texts[d] = s_text
                suffix_ids_by_d[d] = s_ids
                suffix_rule_end[d] = len(new_rule_ids)
            short_ids = suffix_ids_by_d[BEHAVIOR_DISTANCES[0]]
            long_ids = suffix_ids_by_d[BEHAVIOR_DISTANCES[1]]
            _require(short_ids == long_ids[: len(short_ids)], f"{task_id}/{direction}: 短 S 不是长 S 前缀")
            _require(len(short_ids) == BEHAVIOR_DISTANCES[0], "短 S 长度异常")
            for d in BEHAVIOR_DISTANCES:
                s_text, s_ids = suffix_texts[d], suffix_ids_by_d[d]
                full_old = head + p_text + x_text + s_text + q_text + tail
                full_edited = head + p_text + s_text + q_text + tail
                old_ids = Bcases.encode_list(tokenizer, full_old)
                edited_ids = Bcases.encode_list(tokenizer, full_edited)
                _require(
                    old_ids == p_ids + x_ids + s_ids + q_ids,
                    f"{task_id}/{direction}/d={d}: old 整串分词边界失败",
                )
                _require(
                    edited_ids == p_ids + s_ids + q_ids,
                    f"{task_id}/{direction}/d={d}: edited 整串分词边界失败",
                )
                decoded_old = tokenizer.decode(old_ids, skip_special_tokens=False)
                decoded_edited = tokenizer.decode(edited_ids, skip_special_tokens=False)
                _behavior_check_decoded_text(
                    decoded_old, (old_rule_text, new_rule_text),
                    f"{task_id}/{direction}/d={d}/decoded-old",
                )
                _behavior_check_decoded_text(
                    decoded_edited, (new_rule_text,),
                    f"{task_id}/{direction}/d={d}/decoded-edited",
                )
                pair_id = f"{task_id}-d{d}"
                case_id = f"{task_id}-{direction}-d{d}"
                cases.append(
                    {
                        "task_id": task_id,
                        "case_id": case_id,
                        "pair_id": pair_id,
                        "split": "explore",
                        "kind": BEHAVIOR_KIND,
                        "family": family,
                        "direction": direction,
                        "old_rule": old_rule,
                        "old_rule_text": old_rule_text,
                        "new_rule": new_rule,
                        "new_rule_text": new_rule_text,
                        "old_rule_start": 0,
                        "old_rule_end": old_rule_end,
                        "new_rule_start": 0,
                        "new_rule_end": suffix_rule_end[d],
                        "old_rule_token_ids": list(old_rule_ids),
                        "new_rule_token_ids": list(new_rule_ids),
                        "delta": BEHAVIOR_X_LEN,
                        "d": int(d),
                        "position": BEHAVIOR_POSITION,
                        "prefix_ids": list(p_ids),
                        "removed_ids": list(x_ids),
                        "suffix_ids": list(s_ids),
                        "query_ids": list(q_ids),
                        "gold": task["canonical_by_rule"][new_rule],
                        "stale": task["canonical_by_rule"][old_rule],
                        "scoring": scoring,
                        "fact": task["fact"],
                        "question": task["question"],
                        "bilingual_order": task.get("bilingual_order"),
                        "source": {
                            "template": Bcases.TEMPLATE_VERSION,
                            "seed": int(seed),
                            "evidence": "behavior_rule",
                            "design": "behavior",
                            "family": family,
                            "direction": direction,
                            "content_id": task["content_id"],
                            "task_index": BEHAVIOR_TASK_INDEX[task_id],
                        },
                    }
                )
    validate_behavior_cases_structure(cases)
    return cases


def to_behavior_json_ready(case: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "split": case["split"],
        "kind": case["kind"],
        "family": case["family"],
        "direction": case["direction"],
        "old_rule": case["old_rule"],
        "old_rule_text": case["old_rule_text"],
        "new_rule": case["new_rule"],
        "new_rule_text": case["new_rule_text"],
        "old_rule_start": int(case["old_rule_start"]),
        "old_rule_end": int(case["old_rule_end"]),
        "new_rule_start": int(case["new_rule_start"]),
        "new_rule_end": int(case["new_rule_end"]),
        "old_rule_token_ids": _ints(case["old_rule_token_ids"]),
        "new_rule_token_ids": _ints(case["new_rule_token_ids"]),
        "delta": int(case["delta"]),
        "d": int(case["d"]),
        "position": case["position"],
        "prefix_ids": _ints(case["prefix_ids"]),
        "removed_ids": _ints(case["removed_ids"]),
        "suffix_ids": _ints(case["suffix_ids"]),
        "query_ids": _ints(case["query_ids"]),
        "gold": case["gold"],
        "stale": case["stale"],
        "scoring": json.loads(json.dumps(case["scoring"], ensure_ascii=False)),
        "fact": case["fact"],
        "question": case["question"],
        "bilingual_order": case.get("bilingual_order"),
        "source": dict(case["source"]),
    }


def _expected_behavior_case_ids() -> set:
    out = set()
    for task in BEHAVIOR_TASKS:
        for direction, _, _ in _behavior_direction_pairs(task):
            for d in BEHAVIOR_DISTANCES:
                out.add(f"{task['task_id']}-{direction}-d{d}")
    return out


def validate_behavior_cases_structure(
    cases: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    _require(len(cases) == BEHAVIOR_EXPECTED_CASES,
             f"Behavior 样本数 {len(cases)} != {BEHAVIOR_EXPECTED_CASES}")
    expected_ids = _expected_behavior_case_ids()
    by_id: Dict[str, Mapping[str, Any]] = {}
    by_task: Dict[str, List[Mapping[str, Any]]] = {}
    task_ids = set()
    pair_ids = set()
    families: Dict[str, set] = {f: set() for f in BEHAVIOR_FAMILIES}
    for case in cases:
        cid = str(case.get("case_id", ""))
        _require(bool(cid) and cid not in by_id, f"重复或空 case_id：{cid!r}")
        by_id[cid] = case
        task_id = str(case.get("task_id", ""))
        _require(task_id in BEHAVIOR_TASK_BY_ID, f"{cid}: 未知 task_id {task_id!r}")
        task = BEHAVIOR_TASK_BY_ID[task_id]
        task_ids.add(task_id)
        by_task.setdefault(task_id, []).append(case)
        family = str(case.get("family", ""))
        _require(family == task["family"], f"{cid}: family 与任务定义不一致")
        families[family].add(task_id)
        direction = str(case.get("direction", ""))
        matches = [p for p in _behavior_direction_pairs(task) if p[0] == direction]
        _require(len(matches) == 1, f"{cid}: 未知 direction {direction!r}")
        _, exp_old, exp_new = matches[0]
        _require(case.get("old_rule") == exp_old, f"{cid}: old_rule 与方向不一致")
        _require(case.get("new_rule") == exp_new, f"{cid}: new_rule 与方向不一致")
        _require(case.get("old_rule_text") == task["rules"][exp_old], f"{cid}: old_rule_text 与任务不一致")
        _require(case.get("new_rule_text") == task["rules"][exp_new], f"{cid}: new_rule_text 与任务不一致")
        d = _finite_int(case.get("d"), f"{cid}.d")
        _require(d in BEHAVIOR_DISTANCES, f"{cid}: d 不在预定档位")
        _require(case.get("split") == "explore", f"{cid}: split 不是 explore")
        _require(case.get("kind") == BEHAVIOR_KIND, f"{cid}: kind 异常")
        _require(case.get("position") == BEHAVIOR_POSITION, f"{cid}: position 异常")
        _require(_finite_int(case.get("delta"), f"{cid}.delta") == BEHAVIOR_X_LEN,
                 f"{cid}: delta 必须为 128")
        _require(cid == f"{task_id}-{direction}-d{d}", f"{cid}: case_id 命名异常")
        pair_id = f"{task_id}-d{d}"
        _require(case.get("pair_id") == pair_id, f"{cid}: pair_id 异常")
        pair_ids.add(pair_id)
        _require(case.get("fact") == task["fact"], f"{cid}: fact 与冻结内容不一致")
        _require(case.get("question") == task["question"], f"{cid}: question 与冻结内容不一致")
        _require(case.get("bilingual_order") == task.get("bilingual_order"), f"{cid}: bilingual_order 不一致")
        scoring = case.get("scoring")
        validate_behavior_scoring_spec(scoring, task, direction)
        _require(case.get("gold") == task["canonical_by_rule"][exp_new], f"{cid}: gold 异常")
        _require(case.get("stale") == task["canonical_by_rule"][exp_old], f"{cid}: stale 异常")
        p_ids = _ints(case["prefix_ids"])
        x_ids = _ints(case["removed_ids"])
        s_ids = _ints(case["suffix_ids"])
        q_ids = _ints(case["query_ids"])
        _require(len(p_ids) == BEHAVIOR_P_LEN, f"{cid}: P 长度 {len(p_ids)} != {BEHAVIOR_P_LEN}")
        _require(len(x_ids) == BEHAVIOR_X_LEN, f"{cid}: X 长度 {len(x_ids)} != {BEHAVIOR_X_LEN}")
        _require(len(s_ids) == d, f"{cid}: S 长度 {len(s_ids)} != {d}")
        _require(len(q_ids) > 0, f"{cid}: Q 为空")
        for name, seq in (("P", p_ids), ("X", x_ids), ("S", s_ids), ("Q", q_ids)):
            _require(all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in seq),
                     f"{cid}: {name} Token 非法")
        old_ids = _ints(case["old_rule_token_ids"])
        new_ids = _ints(case["new_rule_token_ids"])
        old_start = _finite_int(case["old_rule_start"], f"{cid}.old_rule_start")
        old_end = _finite_int(case["old_rule_end"], f"{cid}.old_rule_end")
        new_start = _finite_int(case["new_rule_start"], f"{cid}.new_rule_start")
        new_end = _finite_int(case["new_rule_end"], f"{cid}.new_rule_end")
        _require(old_start == 0 and old_end == len(old_ids), f"{cid}: 旧规则位置异常")
        _require(new_start == 0 and new_end == len(new_ids), f"{cid}: 新规则位置异常")
        _require(x_ids[old_start:old_end] == old_ids, f"{cid}: X 指定位置不是旧规则")
        _require(s_ids[new_start:new_end] == new_ids, f"{cid}: S 起始不是新规则")
        _require(_find_subsequence(x_ids, old_ids) == [old_start], f"{cid}: X 中旧规则次数/位置异常")
        _require(_find_subsequence(s_ids, new_ids) == [new_start], f"{cid}: S 中新规则次数/位置异常")
        _require(_find_subsequence(s_ids, old_ids) == [], f"{cid}: S 中出现旧规则 Token")
        _require(_find_subsequence(x_ids, new_ids) == [], f"{cid}: X 中出现新规则 Token")
        for rule_text in (case["old_rule_text"], case["new_rule_text"]):
            _require(rule_text.startswith("\n"), f"{cid}: 规则文本未以换行开头")
            _require(rule_text.strip() not in case["fact"] and rule_text.strip() not in case["question"],
                     f"{cid}: P/Q 泄露规则文本")
        _require(case["old_rule_text"].strip() not in case["new_rule_text"]
                 and case["new_rule_text"].strip() not in case["old_rule_text"],
                 f"{cid}: 新旧规则文本互相包含")
        src = case.get("source") or {}
        _require(src.get("design") == "behavior" and src.get("evidence") == "behavior_rule",
                 f"{cid}: source 设计字段异常")
        _require(src.get("family") == family and src.get("direction") == direction,
                 f"{cid}: source family/direction 异常")
        _require(src.get("content_id") == task["content_id"], f"{cid}: source content_id 异常")
        _require(_finite_int(src.get("seed"), f"{cid}.source.seed") == 42, f"{cid}: seed 必须为 42")
        _require(src.get("task_index") == BEHAVIOR_TASK_INDEX[task_id], f"{cid}: task_index 异常")

    _require(set(by_id) == expected_ids,
             f"样本 case_id 集合缺失或多余：缺 {sorted(expected_ids - set(by_id))}，多 {sorted(set(by_id) - expected_ids)}")
    _require(len(task_ids) == BEHAVIOR_EXPECTED_TASKS,
             f"基础任务数 {len(task_ids)} != {BEHAVIOR_EXPECTED_TASKS}")
    _require(all(len(v) == BEHAVIOR_TASKS_PER_FAMILY for v in families.values()),
             f"每类任务数不是 {BEHAVIOR_TASKS_PER_FAMILY}：{ {k: len(v) for k, v in families.items()} }")
    _require(len(pair_ids) == BEHAVIOR_EXPECTED_PAIRS,
             f"双向配对数 {len(pair_ids)} != {BEHAVIOR_EXPECTED_PAIRS}")
    order_counts = {"en_first": 0, "zh_first": 0}
    for task in BEHAVIOR_TASKS:
        task_cases = by_task[task["task_id"]]
        _require(len(task_cases) == 4, f"{task['task_id']}: 样本数不是 4")
        expected_dirs = {p[0] for p in _behavior_direction_pairs(task)}
        _require({c["direction"] for c in task_cases} == expected_dirs,
                 f"{task['task_id']}: 未覆盖双向")
        _require({c["d"] for c in task_cases} == set(BEHAVIOR_DISTANCES),
                 f"{task['task_id']}: 未覆盖两档距离")
        ref = task_cases[0]
        for c in task_cases[1:]:
            _require(c["prefix_ids"] == ref["prefix_ids"], f"{task['task_id']}: P 不一致")
            _require(c["query_ids"] == ref["query_ids"], f"{task['task_id']}: Q 不一致")
            _require(c["question"] == ref["question"] and c["fact"] == ref["fact"],
                     f"{task['task_id']}: P/Q 文本不一致")
        by_dir = {c["direction"]: c for c in task_cases}
        d1 = BEHAVIOR_DISTANCES[0]
        for direction in expected_dirs:
            short = next(c for c in task_cases if c["direction"] == direction and c["d"] == d1)
            long = next(c for c in task_cases if c["direction"] == direction and c["d"] == BEHAVIOR_DISTANCES[1])
            _require(short["removed_ids"] == long["removed_ids"],
                     f"{task['task_id']}/{direction}: 同任务同方向不同距离 X 不一致")
            _require(short["suffix_ids"] == long["suffix_ids"][: len(short["suffix_ids"])],
                     f"{task['task_id']}/{direction}: 短 S 不是长 S 的 Token 前缀")
        if task["family"] == "language":
            order_counts[task["bilingual_order"]] = order_counts.get(task["bilingual_order"], 0) + 1
        # 同一任务两个方向的新旧规则必须互换
        pairs = list(expected_dirs)
        p0 = next(p for p in _behavior_direction_pairs(task) if p[0] == pairs[0])
        p1 = next(p for p in _behavior_direction_pairs(task) if p[0] == pairs[1])
        _require(p0[1] == p1[2] and p0[2] == p1[1], f"{task['task_id']}: 方向未互换新旧规则")
    _require(order_counts == {"en_first": 2, "zh_first": 2},
             f"语言题双语顺序未平衡：{order_counts}")
    Bcases.assert_unique_token_quadruples(
        [
            {
                "case_id": c["case_id"],
                "prefix_ids": _ints(c["prefix_ids"]),
                "removed_ids": _ints(c["removed_ids"]),
                "suffix_ids": _ints(c["suffix_ids"]),
                "query_ids": _ints(c["query_ids"]),
            }
            for c in cases
        ],
        "behavior",
    )
    return {
        "n_cases": len(cases),
        "n_tasks": len(task_ids),
        "n_direction_tasks": BEHAVIOR_EXPECTED_TASK_DIRECTIONS,
        "n_pairs": len(pair_ids),
        "n_groups": {f: len(families[f]) for f in BEHAVIOR_FAMILIES},
        "distances": list(BEHAVIOR_DISTANCES),
        "prefix_len": BEHAVIOR_P_LEN,
        "removed_len": BEHAVIOR_X_LEN,
        "bilingual_order_balance": order_counts,
        "rules_mutually_exclusive": True,
        "suffix_short_is_prefix_of_long": True,
        "no_holdout": True,
    }


# --------------------------------------------------------------------------- 四组结果行与校验
BEHAVIOR_RECURRENT_LAYERS = (
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14,
    16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
)
BEHAVIOR_NA = "NA"


def _behavior_case_rows(
    json_case: Mapping[str, Any], outcome: Mapping[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    case_id = json_case["case_id"]
    _require(outcome.get("case_id") == case_id, f"{case_id}: runner 返回 case_id 不一致")
    _require(
        isinstance(outcome.get("groups"), Mapping)
        and set(outcome["groups"].keys()) == set(Bm.GROUPS),
        f"{case_id}: 缺少四组生成结果",
    )
    _require(
        isinstance(outcome.get("diagnostics"), Mapping)
        and set(outcome["diagnostics"].keys()) >= set(Diag.DIAGNOSTIC_COLUMNS),
        f"{case_id}: 缺少加性诊断结果",
    )
    expected_start = len(_ints(json_case["prefix_ids"])) + len(_ints(json_case["suffix_ids"]))
    _require(
        _finite_int(outcome.get("question_start"), f"{case_id}.question_start") == expected_start,
        f"{case_id}: 问题起点与 P+S 长度不一致",
    )
    diag_extra = {
        key: _finite(outcome["diagnostics"][key], f"{case_id}.{key}") for key in Diag.DIAGNOSTIC_COLUMNS
    }
    _require(diag_extra["kl_D_to_add"] >= 0.0 and diag_extra["kl_A_to_add"] >= 0.0,
             f"{case_id}: 加性诊断出现负值")
    kl = {
        g: _finite(outcome["kl"][g], f"{case_id}.kl_{g}") for g in Bm.GROUPS
    }
    _require(kl["A"] == 0.0, f"{case_id}: A 自参照 KL 非零")
    _require(abs(diag_extra["kv_restore_delta"] - (kl["D"] - kl["C"])) <= 1e-12,
             f"{case_id}: kv_restore_delta 不等于 kl_D − kl_C")
    top1 = {
        g: _finite_int(outcome["top1"][g], f"{case_id}.top1_{g}") for g in Bm.GROUPS
    }
    preferred = {
        g: _finite_int(outcome["preferred"][g], f"{case_id}.preferred_{g}") for g in Bm.GROUPS
    }
    question_starts = {
        g: _finite_int(outcome["question_starts"][g], f"{case_id}.question_start_{g}")
        for g in Bm.GROUPS
    }
    _require(all(v == expected_start for v in question_starts.values()),
             f"{case_id}: 四组问题起点不一致")

    group_rows: List[Dict[str, Any]] = []
    scored: Dict[str, Dict[str, Any]] = {}
    for group in Bm.GROUPS:
        obs = outcome["groups"][group]
        _require(isinstance(obs, Mapping), f"{case_id}/{group}: 组结果不是对象")
        for field in ("text", "stop_reason", "elapsed_s", "restore_s", "probe_s", "generate_s"):
            _require(field in obs, f"{case_id}/{group}: 缺少 {field}")
        text = obs["text"]
        stop_reason = obs["stop_reason"]
        res = score_behavior_answer(text, stop_reason, json_case["scoring"])
        scored[group] = res
        elapsed = _finite(obs["elapsed_s"], f"{case_id}/{group}.elapsed_s", nonneg=True)
        restore_s = _finite(obs["restore_s"], f"{case_id}/{group}.restore_s", nonneg=True)
        probe_s = _finite(obs["probe_s"], f"{case_id}/{group}.probe_s", nonneg=True)
        generate_s = _finite(obs["generate_s"], f"{case_id}/{group}.generate_s", nonneg=True)
        generated_tokens = _finite_int(
            obs.get("generated_tokens", len(obs.get("generated_ids", []))),
            f"{case_id}/{group}.generated_tokens",
        )
        eos_hit = _behavior_flag(obs.get("eos_hit"), f"{case_id}/{group}.eos_hit")
        answer_tokens = _finite_int(
            obs.get("answer_tokens", max(0, generated_tokens - (1 if eos_hit else 0))),
            f"{case_id}/{group}.answer_tokens",
        )
        _validate_behavior_generation_fields(
            stop_reason, generated_tokens, answer_tokens, eos_hit, f"{case_id}/{group}"
        )
        group_rows.append(
            {
                "case_id": case_id,
                "task_id": json_case["task_id"],
                "group": group,
                "preferred_token_id": preferred[group],
                "top1_match": int(top1[group] == 0),
                "top1_mismatch": top1[group],
                "kl": kl[group],
                "question_start_position": question_starts[group],
                "elapsed_s": elapsed,
                "restore_s": restore_s,
                "probe_s": probe_s,
                "generate_s": generate_s,
                "kind": json_case["kind"],
                "delta": int(json_case["delta"]),
                "d": int(json_case["d"]),
                "position": json_case["position"],
                "family": json_case["family"],
                "direction": json_case["direction"],
                "old_rule": json_case["old_rule"],
                "new_rule": json_case["new_rule"],
                "raw_text": text,
                "normalized_answer": res["normalized"],
                "classification": res["classification"],
                "correct": int(res["correct"]),
                "old_rule_hit": int(res["old_rule_hit"]),
                "matches_new": int(res["matches_new"]),
                "matches_old": int(res["matches_old"]),
                "failure_reason": res["failure_reason"],
                "stop_reason": stop_reason,
                "generated_tokens": generated_tokens,
                "answer_tokens": answer_tokens,
                "eos_hit": int(eos_hit),
                "gold": json_case["gold"],
                "stale": json_case["stale"],
            }
        )

    extra: Dict[str, Any] = dict(diag_extra)
    extra.update(
        {
            "pair_id": json_case["pair_id"],
            "family": json_case["family"],
            "direction": json_case["direction"],
            "old_rule": json_case["old_rule"],
            "new_rule": json_case["new_rule"],
            "question_start_position": expected_start,
        }
    )
    for group in Bm.GROUPS:
        res = scored[group]
        extra[f"classification_{group}"] = res["classification"]
        extra[f"correct_{group}"] = int(res["correct"])
        extra[f"old_rule_hit_{group}"] = int(res["old_rule_hit"])
        extra[f"failure_reason_{group}"] = res["failure_reason"]
        extra[f"stop_reason_{group}"] = outcome["groups"][group]["stop_reason"]
        extra[f"normalized_answer_{group}"] = res["normalized"]
    base_case = dict(json_case)
    paired = Bm.make_paired_row(base_case, outcome, extra=extra)
    return group_rows, paired


def _behavior_state_rows(
    json_case: Mapping[str, Any], outcome: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    stats = outcome.get("state_stats")
    _require(isinstance(stats, list), f"{json_case['case_id']}: 缺少 state_stats")
    _require(
        len(stats) == BEHAVIOR_STATES_PER_CASE,
        f"{json_case['case_id']}: 状态记录数 {len(stats)} != {BEHAVIOR_STATES_PER_CASE}",
    )
    rows: List[Dict[str, Any]] = []
    for row in stats:
        _require(isinstance(row, Mapping), f"{json_case['case_id']}: 状态行不是对象")
        rows.append(
            {
                "case_id": json_case["case_id"],
                "task_id": json_case["task_id"],
                "kind": json_case["kind"],
                "distance": int(json_case["d"]),
                "channel": row["channel"],
                "layer": _finite_int(row["layer"], "state.layer"),
                "head": _finite_int(row["head"], "state.head"),
                "num": _finite(row["num"], "state.num", nonneg=True),
                "den": _finite(row["den"], "state.den", nonneg=True),
                "rel": _finite(row["rel"], "state.rel", nonneg=True),
            }
        )
    return rows


def _execute_behavior_case(
    model,
    tokenizer,
    json_case: Mapping[str, Any],
    rope,
    info: Mapping[str, Any],
):
    raw_case = Bcases.from_json_row(dict(json_case))
    return G.generate_case(
        model,
        tokenizer,
        raw_case,
        rope,
        info,
        max_new_tokens=BEHAVIOR_MAX_NEW_TOKENS,
        want_state_stats=True,
        check_snapshot_immutability=True,
    )


def validate_behavior_measurements(
    cases: Sequence[Mapping[str, Any]],
    group_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
    state_rows: Sequence[Mapping[str, Any]],
    info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    case_by_id = {str(c["case_id"]): c for c in cases}
    _require(len(case_by_id) == BEHAVIOR_EXPECTED_CASES, "case_id 不唯一或数量异常")
    if info is not None and "recurrent_layers" in info:
        _require(
            tuple(int(x) for x in info["recurrent_layers"]) == BEHAVIOR_RECURRENT_LAYERS,
            "模型循环层集合与行为状态校验口径不一致",
        )
    _require(
        len(group_rows) == BEHAVIOR_EXPECTED_GROUP_RECORDS,
        f"groups 行数 {len(group_rows)} != {BEHAVIOR_EXPECTED_GROUP_RECORDS}",
    )
    _require(
        len(paired_rows) == BEHAVIOR_EXPECTED_PAIRED_ROWS,
        f"paired 行数 {len(paired_rows)} != {BEHAVIOR_EXPECTED_PAIRED_ROWS}",
    )
    _require(
        len(state_rows) == BEHAVIOR_EXPECTED_STATE_RECORDS,
        f"states 行数 {len(state_rows)} != {BEHAVIOR_EXPECTED_STATE_RECORDS}",
    )

    group_map: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for row in group_rows:
        cid = str(row.get("case_id", ""))
        group = str(row.get("group", ""))
        _require(cid in case_by_id, f"groups 出现未知 case_id {cid!r}")
        _require(group in Bm.GROUPS, f"{cid}: 未知组别 {group!r}")
        _require((cid, group) not in group_map, f"groups 重复记录 {(cid, group)}")
        group_map[(cid, group)] = row
        case = case_by_id[cid]
        expected_start = len(_ints(case["prefix_ids"])) + len(_ints(case["suffix_ids"]))
        _require(row.get("task_id") == case["task_id"], f"{cid}/{group}: task_id 不一致")
        _require(row.get("kind") == case["kind"], f"{cid}/{group}: kind 不一致")
        _require(_finite_int(row.get("delta"), f"{cid}/{group}.delta") == int(case["delta"]),
                 f"{cid}/{group}: delta 不一致")
        _require(_finite_int(row.get("d"), f"{cid}/{group}.d") == int(case["d"]),
                 f"{cid}/{group}: d 不一致")
        _require(row.get("position") == case["position"], f"{cid}/{group}: position 不一致")
        _require(row.get("family") == case["family"], f"{cid}/{group}: family 不一致")
        _require(row.get("direction") == case["direction"], f"{cid}/{group}: direction 不一致")
        _require(row.get("old_rule") == case["old_rule"] and row.get("new_rule") == case["new_rule"],
                 f"{cid}/{group}: 规则字段不一致")
        _require(
            _finite_int(row.get("question_start_position"), f"{cid}/{group}.question_start")
            == expected_start,
            f"{cid}/{group}: 问题起始位置不符",
        )
        kl = _finite(row.get("kl"), f"{cid}/{group}.kl")
        top1 = _finite_int(row.get("top1_mismatch"), f"{cid}/{group}.top1_mismatch")
        _require(top1 in (0, 1), f"{cid}/{group}: top1_mismatch 不是 0/1")
        _require(_finite_int(row.get("top1_match"), f"{cid}/{group}.top1_match") == int(top1 == 0),
                 f"{cid}/{group}: top1_match 与 mismatch 不一致")
        _require(_finite_int(row.get("preferred_token_id"), f"{cid}/{group}.preferred") >= 0,
                 f"{cid}/{group}: preferred_token_id 异常")
        for field in ("elapsed_s", "restore_s", "probe_s", "generate_s"):
            _finite(row.get(field), f"{cid}/{group}.{field}", nonneg=True)
        if group == "A":
            _require(kl == 0.0 and top1 == 0, f"{cid}: A 组自参照 KL/Top-1 非零")
        scored = score_behavior_answer(
            str(row.get("raw_text")),
            str(row.get("stop_reason")),
            case["scoring"],
        )
        _require(row.get("normalized_answer") == scored["normalized"], f"{cid}/{group}: normalized 不一致")
        _require(row.get("classification") == scored["classification"], f"{cid}/{group}: classification 不一致")
        _require(_behavior_flag(row.get("correct"), f"{cid}/{group}.correct") == bool(scored["correct"]),
                 f"{cid}/{group}: correct 与评分不一致")
        _require(_behavior_flag(row.get("old_rule_hit"), f"{cid}/{group}.old_hit") == bool(scored["old_rule_hit"]),
                 f"{cid}/{group}: old_rule_hit 与评分不一致")
        _require(_behavior_flag(row.get("matches_new"), f"{cid}/{group}.matches_new") == bool(scored["matches_new"]),
                 f"{cid}/{group}: matches_new 与评分不一致")
        _require(_behavior_flag(row.get("matches_old"), f"{cid}/{group}.matches_old") == bool(scored["matches_old"]),
                 f"{cid}/{group}: matches_old 与评分不一致")
        _require(row.get("failure_reason") == scored["failure_reason"], f"{cid}/{group}: failure_reason 不一致")
        stop_reason = row.get("stop_reason")
        gen_tokens = _finite_int(row.get("generated_tokens"), f"{cid}/{group}.generated_tokens")
        ans_tokens = _finite_int(row.get("answer_tokens"), f"{cid}/{group}.answer_tokens")
        eos_hit = _behavior_flag(row.get("eos_hit"), f"{cid}/{group}.eos_hit")
        _validate_behavior_generation_fields(
            str(stop_reason), gen_tokens, ans_tokens, eos_hit, f"{cid}/{group}"
        )

    for cid in case_by_id:
        _require({g for (c, g) in group_map if c == cid} == set(Bm.GROUPS),
                 f"{cid}: 四组记录不完整")

    paired_map: Dict[str, Mapping[str, Any]] = {}
    for row in paired_rows:
        cid = str(row.get("case_id", ""))
        _require(cid in case_by_id, f"paired 未知 case_id {cid!r}")
        _require(cid not in paired_map, f"paired 重复 case_id {cid}")
        paired_map[cid] = row
        case = case_by_id[cid]
        for field in ("task_id", "pair_id", "family", "direction", "old_rule", "new_rule", "kind", "position"):
            _require(row.get(field) == case[field], f"{cid}: paired {field} 不一致")
        _require(_finite_int(row.get("delta"), f"{cid}.delta") == int(case["delta"]), f"{cid}: paired delta 不一致")
        _require(_finite_int(row.get("d"), f"{cid}.d") == int(case["d"]), f"{cid}: paired d 不一致")
        expected_start = len(_ints(case["prefix_ids"])) + len(_ints(case["suffix_ids"]))
        _require(_finite_int(row.get("question_start_position"), f"{cid}.qstart") == expected_start,
                 f"{cid}: paired 问题起始位置不符")
        kl = {g: _finite(row.get(f"kl_{g}"), f"{cid}.kl_{g}") for g in Bm.GROUPS}
        _require(kl["A"] == 0.0, f"{cid}: paired kl_A 非零")
        top1 = {g: _finite_int(row.get(f"top1_{g}"), f"{cid}.top1_{g}") for g in Bm.GROUPS}
        _require(all(v in (0, 1) for v in top1.values()) and top1["A"] == 0, f"{cid}: paired top1 异常")
        pref = {g: _finite_int(row.get(f"preferred_token_{g}"), f"{cid}.pref_{g}") for g in Bm.GROUPS}
        _require(abs(_finite(row.get("kv_increment"), f"{cid}.kv") - (kl["B"] - kl["A"])) <= 1e-12,
                 f"{cid}: kv_increment 不一致")
        _require(abs(_finite(row.get("rec_increment"), f"{cid}.rec") - (kl["C"] - kl["A"])) <= 1e-12,
                 f"{cid}: rec_increment 不一致")
        _require(abs(_finite(row.get("joint_increment"), f"{cid}.joint") - (kl["D"] - kl["A"])) <= 1e-12,
                 f"{cid}: joint_increment 不一致")
        _require(
            abs(_finite(row.get("interaction"), f"{cid}.interaction")
                - U.interaction_effect(kl["A"], kl["B"], kl["C"], kl["D"])) <= 1e-12,
            f"{cid}: interaction 不一致",
        )
        diag_d = _finite(row.get("kl_D_to_add"), f"{cid}.kl_D_to_add", nonneg=True)
        diag_a = _finite(row.get("kl_A_to_add"), f"{cid}.kl_A_to_add", nonneg=True)
        g = _finite(row.get("kv_restore_delta"), f"{cid}.kv_restore_delta")
        _require(abs(g - (kl["D"] - kl["C"])) <= 1e-12, f"{cid}: kv_restore_delta 不一致")
        _require(diag_d >= 0.0 and diag_a >= 0.0, f"{cid}: 加性诊断出现负值")
        _require(row.get("gold") == case["gold"] and row.get("stale") == case["stale"], f"{cid}: gold/stale 不一致")
        for group in Bm.GROUPS:
            grow = group_map[(cid, group)]
            _require(abs(_finite(grow.get("kl"), f"{cid}/{group}.kl") - kl[group]) <= 1e-12,
                     f"{cid}/{group}: groups/paired KL 不一致")
            _require(_finite_int(grow.get("top1_mismatch"), f"{cid}/{group}.top1") == top1[group],
                     f"{cid}/{group}: top1 不一致")
            _require(_finite_int(grow.get("preferred_token_id"), f"{cid}/{group}.pref") == pref[group],
                     f"{cid}/{group}: 首选 Token 不一致")
            for field in ("classification", "correct", "old_rule_hit", "failure_reason", "stop_reason"):
                paired_val = row.get(f"{field}_{group}")
                group_val = grow.get(field)
                if field in BEHAVIOR_FLAG_FIELDS:
                    ok = _behavior_flag(paired_val, f"{cid}/{group}.paired.{field}") == _behavior_flag(
                        group_val, f"{cid}/{group}.{field}"
                    )
                else:
                    ok = str(paired_val) == str(group_val)
                _require(ok, f"{cid}/{group}: paired {field} 与 groups 不一致")
            _require(row.get(f"normalized_answer_{group}") == grow.get("normalized_answer"),
                     f"{cid}/{group}: paired normalized 与 groups 不一致")
        # 再次从原始文本独立评分核对 paired 字段
        for group in Bm.GROUPS:
            grow = group_map[(cid, group)]
            scored = score_behavior_answer(str(grow["raw_text"]), str(grow["stop_reason"]), case["scoring"])
            _require(row.get(f"classification_{group}") == scored["classification"],
                     f"{cid}/{group}: paired classification 无法复算")
        _require(row.get("classification_A") in BEHAVIOR_CLASSIFICATIONS, f"{cid}: classification_A 非法")

    _require(set(paired_map) == set(case_by_id), "paired 与 cases 的 case_id 集合不一致")

    # 状态表：每例 768 GDN + 24 Conv，层头完整、唯一、有限、非负且 rel 与 num/den 一致。
    expected_gdn = {
        (layer, head) for layer in BEHAVIOR_RECURRENT_LAYERS for head in range(32)
    }
    expected_conv = {(layer, -1) for layer in BEHAVIOR_RECURRENT_LAYERS}
    state_by_case: Dict[str, List[Mapping[str, Any]]] = {cid: [] for cid in case_by_id}
    seen_state: set = set()
    for idx, row in enumerate(state_rows):
        cid = str(row.get("case_id", ""))
        _require(cid in case_by_id, f"states[{idx}] 未知 case_id {cid!r}")
        case = case_by_id[cid]
        _require(row.get("task_id") == case["task_id"], f"states[{idx}] task_id 不一致")
        _require(row.get("kind") == case["kind"], f"states[{idx}] kind 不一致")
        _require(_finite_int(row.get("distance"), f"states[{idx}].distance") == int(case["d"]),
                 f"states[{idx}] distance 不一致")
        channel = row.get("channel")
        _require(channel in ("gdn", "conv"), f"states[{idx}] channel 非法")
        layer = _finite_int(row.get("layer"), f"states[{idx}].layer")
        head = _finite_int(row.get("head"), f"states[{idx}].head")
        key = (cid, channel, layer, head)
        _require(key not in seen_state, f"states 重复记录 {key}")
        seen_state.add(key)
        num = _finite(row.get("num"), f"states[{idx}].num", nonneg=True)
        den = _finite(row.get("den"), f"states[{idx}].den", nonneg=True)
        rel = _finite(row.get("rel"), f"states[{idx}].rel", nonneg=True)
        expected_rel = num / max(den, 1e-8)
        _require(abs(rel - expected_rel) <= 1e-6 * max(1.0, abs(expected_rel)),
                 f"states[{idx}] rel 与 num/den 不一致")
        if channel == "gdn":
            _require(layer in BEHAVIOR_RECURRENT_LAYERS and 0 <= head < 32,
                     f"states[{idx}] GDN 层头非法")
        else:
            _require(layer in BEHAVIOR_RECURRENT_LAYERS and head == -1,
                     f"states[{idx}] Conv 层头非法")
        state_by_case[cid].append(row)

    for cid, rows in state_by_case.items():
        _require(len(rows) == BEHAVIOR_STATES_PER_CASE,
                 f"{cid}: 状态记录数 {len(rows)} != {BEHAVIOR_STATES_PER_CASE}")
        gdn = {(int(r["layer"]), int(r["head"])) for r in rows if r["channel"] == "gdn"}
        conv = {(int(r["layer"]), int(r["head"])) for r in rows if r["channel"] == "conv"}
        _require(gdn == expected_gdn, f"{cid}: GDN 层头不完整，缺 {len(expected_gdn - gdn)}，多 {len(gdn - expected_gdn)}")
        _require(conv == expected_conv, f"{cid}: Conv 层记录不完整，缺 {len(expected_conv - conv)}，多 {len(conv - expected_conv)}")
    return {
        "n_cases": len(case_by_id),
        "n_group_records": len(group_rows),
        "n_paired_rows": len(paired_rows),
        "n_state_records": len(state_rows),
        "gdn_per_case": BEHAVIOR_GDN_HEADS_PER_CASE,
        "conv_per_case": BEHAVIOR_CONV_RECORDS_PER_CASE,
        "anomalies": [],
    }


# --------------------------------------------------------------------------- 行为统计与双向配对
BEHAVIOR_FLAG_FIELDS = ("correct", "old_rule_hit")


def _validate_behavior_generation_fields(
    stop_reason: str,
    generated_tokens: int,
    answer_tokens: int,
    eos_hit: bool,
    what: str,
) -> None:
    _require(stop_reason in G.STOP_REASONS, f"{what}: stop_reason 非法 {stop_reason!r}")
    _require(isinstance(eos_hit, bool), f"{what}: eos_hit 必须是布尔值")
    _require(1 <= generated_tokens <= BEHAVIOR_MAX_NEW_TOKENS,
             f"{what}: generated_tokens={generated_tokens} 超出上限 {BEHAVIOR_MAX_NEW_TOKENS}")
    _require((stop_reason == "eos") == eos_hit,
             f"{what}: EOS 标记 {eos_hit} 与 stop_reason={stop_reason!r} 不一致")
    if stop_reason == "max_new_tokens":
        _require(generated_tokens == BEHAVIOR_MAX_NEW_TOKENS,
                 f"{what}: max_new_tokens 时生成长度必须等于 {BEHAVIOR_MAX_NEW_TOKENS}")
    expected_answer = generated_tokens - (1 if eos_hit else 0)
    _require(answer_tokens == expected_answer,
             f"{what}: answer_tokens={answer_tokens} 与 generated_tokens={generated_tokens}/eos={eos_hit} 不一致")


def _behavior_flag(value: Any, what: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1) or value == 0.0 or value == 1.0:
            return bool(int(value))
        raise SupplementInvalidError(f"{what}: 布尔标记非法 {value!r}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true"):
            return True
        if text in ("0", "false"):
            return False
    raise SupplementInvalidError(f"{what}: 布尔标记非法 {value!r}")


def _behavior_rate(flags: Sequence[bool]) -> Any:
    if not flags:
        return BEHAVIOR_NA
    return float(sum(1 for x in flags if x) / len(flags))


def _behavior_subset_metrics(
    rows: Sequence[Mapping[str, Any]], tau_kl: float
) -> Dict[str, Any]:
    tau = _finite(tau_kl, "tau_kl")
    _require(tau > 0.0, f"tau_kl 必须为正：{tau}")
    n = len(rows)
    if n == 0:
        out: Dict[str, Any] = {col: BEHAVIOR_NA for col in BEHAVIOR_METRICS_COLUMNS}
        out.update({"n_cases": 0, "n_tasks": 0})
        return out
    family = str(rows[0].get("family", ""))
    direction = str(rows[0].get("direction", ""))
    ds = {int(r["d"]) for r in rows}
    d_val: Any = next(iter(ds)) if len(ds) == 1 else ""
    task_ids = sorted({str(r["task_id"]) for r in rows})

    cls = {g: [str(r[f"classification_{g}"]) for r in rows] for g in Bm.GROUPS}
    for g in Bm.GROUPS:
        _require(all(x in BEHAVIOR_CLASSIFICATIONS for x in cls[g]), f"classification_{g} 存在非法值")
        for i, r in enumerate(rows):
            expected = r[f"classification_{g}"]
            _require(_behavior_flag(r.get(f"correct_{g}"), f"correct_{g}") == (expected == BEHAVIOR_OBEY_NEW),
                     f"correct_{g} 与 classification 不一致")
            _require(_behavior_flag(r.get(f"old_rule_hit_{g}"), f"old_rule_hit_{g}") == (expected == BEHAVIOR_HIT_OLD),
                     f"old_rule_hit_{g} 与 classification 不一致")
    correct = {g: [x == BEHAVIOR_OBEY_NEW for x in cls[g]] for g in Bm.GROUPS}
    old = {g: [x == BEHAVIOR_HIT_OLD for x in cls[g]] for g in Bm.GROUPS}
    other = {g: [x == BEHAVIOR_OTHER_ERROR for x in cls[g]] for g in Bm.GROUPS}
    a_correct = sum(1 for x in correct["A"] if x)
    out = {
        "n_cases": n,
        "n_tasks": len(task_ids),
        "keep_denominator": a_correct,
        "old_rate_denominator": n,
        "a_correct": a_correct,
        "coverage": float(a_correct / n),
    }
    for g in Bm.GROUPS:
        out[f"new_rate_{g}"] = float(sum(1 for x in correct[g] if x) / n)
        old_count = sum(1 for x in old[g] if x)
        out[f"old_rule_hits_{g}"] = old_count
        out[f"old_rule_rate_{g}"] = float(old_count / n)
        out[f"other_error_rate_{g}"] = float(sum(1 for x in other[g] if x) / n)
    a_ok_idx = [i for i in range(n) if correct["A"][i]]
    for g in Bm.GROUPS:
        out[f"keep_{g}"] = _behavior_rate([correct[g][i] for i in a_ok_idx])
    for g in ("B", "C", "D"):
        diff = float(out[f"old_rule_rate_{g}"] - out["old_rule_rate_A"])
        out[f"extra_old_rule_{g}"] = diff
        out[f"extra_old_rule_{g}_pp"] = float(100.0 * diff)
    # 配对 KL、Top-1、G 与加性指标（全部样本，不剔除 A 错误）
    kl = {g: [_finite(r[f"kl_{g}"], f"kl_{g}") for r in rows] for g in Bm.GROUPS}
    _require(all(v == 0.0 for v in kl["A"]), "kl_A 非零")
    for g in ("B", "C", "D"):
        out[f"kl_{g}_mean"] = float(statistics.fmean(kl[g]))
        out[f"kl_{g}_median"] = float(statistics.median(kl[g]))
        agree = [1.0 - _finite_int(r[f"top1_{g}"], f"top1_{g}") for r in rows]
        _require(all(v in (0.0, 1.0) for v in agree), f"top1_{g} 非法")
        out[f"top1_agree_{g}"] = float(statistics.fmean(agree))
    g_vals = [_g_value(r) for r in rows]
    out["G_median"] = float(statistics.median(g_vals))
    out["G_mean"] = float(statistics.fmean(g_vals))
    out["G_gt_tau"] = sum(1 for v in g_vals if v > tau)
    out["G_lt_neg_tau"] = sum(1 for v in g_vals if v < -tau)
    out["G_neutral"] = sum(1 for v in g_vals if -tau <= v <= tau)
    for key in ("kl_D_to_add", "kl_A_to_add"):
        vals = [_finite(r.get(key), key, nonneg=True) for r in rows]
        out[f"{key}_mean"] = float(statistics.fmean(vals))
        out[f"{key}_median"] = float(statistics.median(vals))
    restore = [_finite(r.get("kv_restore_delta"), "kv_restore_delta") for r in rows]
    out["kv_restore_delta_mean"] = float(statistics.fmean(restore))
    out["kv_restore_delta_median"] = float(statistics.median(restore))
    out["restore_improved"] = sum(1 for v in restore if v > tau)
    out["restore_worsened"] = sum(1 for v in restore if v < -tau)
    out["restore_not_exceeded"] = sum(1 for v in restore if -tau <= v <= tau)
    out["family"] = family if len({str(r.get("family", "")) for r in rows}) == 1 else ""
    out["direction"] = direction if len({str(r.get("direction", "")) for r in rows}) == 1 else ""
    out["d"] = d_val
    out["task_id"] = task_ids[0] if len(task_ids) == 1 else ""
    return out


def _behavior_bidirectional_summary(
    paired_rows: Sequence[Mapping[str, Any]], tau_kl: float
) -> Dict[str, Any]:
    tau = _finite(tau_kl, "tau_kl")
    by_pair: Dict[str, List[Mapping[str, Any]]] = {}
    for row in paired_rows:
        by_pair.setdefault(str(row["pair_id"]), []).append(row)
    out: Dict[str, Any] = {}
    for d in BEHAVIOR_DISTANCES:
        pairs = {pid: rows for pid, rows in by_pair.items() if all(int(r["d"]) == d for r in rows)}
        task_map: Dict[str, List[Mapping[str, Any]]] = {}
        for rows in pairs.values():
            _require(len(rows) == 2, f"双向配对 {rows[0].get('pair_id')} 行数不是 2")
            _require({r["direction"] for r in rows} == {p[0] for p in BEHAVIOR_DIRECTION_DEFS[rows[0]["family"]]},
                     f"双向配对 {rows[0].get('pair_id')} 方向不完整")
            task_map.setdefault(str(rows[0]["task_id"]), []).extend(rows)
        _require(len(task_map) == BEHAVIOR_EXPECTED_TASKS,
                 f"d={d}: 双向任务数 {len(task_map)} != {BEHAVIOR_EXPECTED_TASKS}")
        both_tasks = []
        task_results = []
        for task_id in sorted(task_map, key=lambda t: int(t[2:])):
            rows = task_map[task_id]
            _require(len(rows) == 2, f"{task_id}/d={d}: 双向行数异常")
            flags = [_behavior_flag(r["correct_A"], f"{task_id}.correct_A") for r in rows]
            both = all(flags)
            if both:
                both_tasks.append(task_id)
            task_results.append(
                {
                    "task_id": task_id,
                    "pair_id": f"{task_id}-d{d}",
                    "both_a_correct": bool(both),
                    "directions": [
                        {
                            "direction": r["direction"],
                            "classification_A": r["classification_A"],
                            "correct_A": int(_behavior_flag(r["correct_A"], f"{task_id}.correct_A")),
                            "correct_B": int(_behavior_flag(r["correct_B"], "correct_B")),
                            "correct_C": int(_behavior_flag(r["correct_C"], "correct_C")),
                            "correct_D": int(_behavior_flag(r["correct_D"], "correct_D")),
                            "old_rule_hit_A": int(_behavior_flag(r["old_rule_hit_A"], "old_hit_A")),
                            "old_rule_hit_B": int(_behavior_flag(r["old_rule_hit_B"], "old_hit_B")),
                            "old_rule_hit_C": int(_behavior_flag(r["old_rule_hit_C"], "old_hit_C")),
                            "old_rule_hit_D": int(_behavior_flag(r["old_rule_hit_D"], "old_hit_D")),
                        }
                        for r in sorted(rows, key=lambda x: str(x["direction"]))
                    ],
                }
            )
        k = len(both_tasks)
        denom_tasks = len(task_results)
        both_rows = [r for r in paired_rows if int(r["d"]) == d and str(r["task_id"]) in set(both_tasks)]
        out[f"d={d}"] = {
            "d": int(d),
            "n_tasks": denom_tasks,
            "a_both_correct_tasks": both_tasks,
            "a_both_correct_count": k,
            "a_both_correct_rate": float(k / denom_tasks) if denom_tasks else BEHAVIOR_NA,
            "n_pairs_both_a_ok": k,
            "n_cases_both_a_ok": len(both_rows),
            "keep_B_both_a_ok": _behavior_rate(
                [_behavior_flag(r["correct_B"], "correct_B") for r in both_rows]
            ),
            "keep_C_both_a_ok": _behavior_rate(
                [_behavior_flag(r["correct_C"], "correct_C") for r in both_rows]
            ),
            "keep_D_both_a_ok": _behavior_rate(
                [_behavior_flag(r["correct_D"], "correct_D") for r in both_rows]
            ),
            "task_results": task_results,
        }
    return out


def _behavior_failure_reason_rows(
    paired_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    def _count(rows: Sequence[Mapping[str, Any]], scope: str, key: str, meta: Mapping[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for group in Bm.GROUPS:
            counts: Dict[str, int] = {}
            for r in rows:
                reason = str(r.get(f"failure_reason_{group}", ""))
                if reason:
                    counts[reason] = counts.get(reason, 0) + 1
            for reason in sorted(counts):
                out.append({
                    "scope": scope, "key": key, **dict(meta),
                    "group": group, "reason": reason, "count": counts[reason],
                })
        return out
    rows_out: List[Dict[str, Any]] = []
    rows_out.extend(_count(paired_rows, "all", "all", {"family": "", "direction": "", "d": "", "task_id": ""}))
    for family in BEHAVIOR_FAMILIES:
        for direction, _, _ in BEHAVIOR_DIRECTION_DEFS[family]:
            for d in BEHAVIOR_DISTANCES:
                sub = [r for r in paired_rows if r["family"] == family and r["direction"] == direction and int(r["d"]) == d]
                _require(bool(sub), f"{family}/{direction}/d={d}: 无配对行")
                rows_out.extend(_count(sub, "family_direction_distance", f"{family}|{direction}|d={d}", {"family": family, "direction": direction, "d": d, "task_id": ""}))
    return rows_out


def build_behavior_metrics(
    paired_rows: Sequence[Mapping[str, Any]], tau_kl: float
) -> Dict[str, Any]:
    tau = _finite(tau_kl, "tau_kl")
    _require(len(paired_rows) == BEHAVIOR_EXPECTED_PAIRED_ROWS,
             f"Behavior paired 行数 {len(paired_rows)} != {BEHAVIOR_EXPECTED_PAIRED_ROWS}")
    by_id = {str(r["case_id"]): r for r in paired_rows}
    _require(len(by_id) == len(paired_rows), "paired case_id 不唯一")
    expected_scopes: List[Tuple[str, str, Mapping[str, Any]]] = []
    expected_scopes.append(("all", "all", {}))
    for family in BEHAVIOR_FAMILIES:
        rows = [r for r in paired_rows if r.get("family") == family]
        expected_scopes.append(("family", family, {"family": family}))
        for direction, _, _ in BEHAVIOR_DIRECTION_DEFS[family]:
            d_rows = [r for r in rows if r.get("direction") == direction]
            expected_scopes.append(("family_direction", f"{family}|{direction}", {"family": family, "direction": direction}))
            for d in BEHAVIOR_DISTANCES:
                dd = [r for r in d_rows if int(r["d"]) == d]
                _require(bool(dd), f"{family}/{direction}/d={d}: 无样本")
                expected_scopes.append((
                    "family_direction_distance", f"{family}|{direction}|d={d}",
                    {"family": family, "direction": direction, "d": d},
                ))
    for d in BEHAVIOR_DISTANCES:
        rows = [r for r in paired_rows if int(r["d"]) == d]
        expected_scopes.append(("distance", f"d={d}", {"d": d}))
        for family in BEHAVIOR_FAMILIES:
            sub = [r for r in rows if r.get("family") == family]
            expected_scopes.append(("family_distance", f"{family}|d={d}", {"family": family, "d": d}))
    task_ids = [t[0] for t in sorted(BEHAVIOR_TASK_BY_ID.items(), key=lambda kv: BEHAVIOR_TASK_INDEX[kv[0]])]
    for task_id in task_ids:
        rows = [r for r in paired_rows if r.get("task_id") == task_id]
        expected_scopes.append(("task", task_id, {"task_id": task_id}))

    metrics_rows: List[Dict[str, Any]] = []
    def _make_row(scope: str, key: str, rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> Dict[str, Any]:
        metrics = _behavior_subset_metrics(rows, tau)
        row = {col: metrics.get(col, "") for col in BEHAVIOR_METRICS_COLUMNS}
        row.update({
            "scope": scope,
            "key": key,
            "family": meta.get("family", metrics.get("family", "")),
            "direction": meta.get("direction", metrics.get("direction", "")),
            "d": meta.get("d", metrics.get("d", "")),
            "task_id": meta.get("task_id", metrics.get("task_id", "")),
            "n_cases": metrics["n_cases"],
            "n_tasks": metrics["n_tasks"],
            "a_both_correct_tasks": "",
            "a_both_correct_rate": "",
            "n_pairs_both_a_ok": "",
            "keep_B_both_a_ok": "",
            "keep_C_both_a_ok": "",
            "keep_D_both_a_ok": "",
        })
        return row

    for scope, key, meta in expected_scopes:
        if scope == "task":
            rows = [r for r in paired_rows if r.get("task_id") == key]
        elif scope == "family":
            rows = [r for r in paired_rows if r.get("family") == key]
        elif scope == "family_direction":
            family, direction = key.split("|")
            rows = [r for r in paired_rows if r.get("family") == family and r.get("direction") == direction]
        elif scope == "family_direction_distance":
            family, direction, d_text = key.split("|")
            d = int(d_text.split("=", 1)[1])
            rows = [r for r in paired_rows if r.get("family") == family and r.get("direction") == direction and int(r["d"]) == d]
        elif scope == "distance":
            d = int(key.split("=", 1)[1])
            rows = [r for r in paired_rows if int(r["d"]) == d]
        elif scope == "family_distance":
            family, d_text = key.split("|")
            d = int(d_text.split("=", 1)[1])
            rows = [r for r in paired_rows if r.get("family") == family and int(r["d"]) == d]
        else:
            rows = list(paired_rows)
        _require(bool(rows), f"统计子集为空：{scope}/{key}")
        metrics_rows.append(_make_row(scope, key, rows, meta))

    bidir = _behavior_bidirectional_summary(paired_rows, tau)
    for d in BEHAVIOR_DISTANCES:
        b = bidir[f"d={d}"]
        rows = [r for r in paired_rows if int(r["d"]) == d]
        row = _make_row("bidirectional", f"d={d}", rows, {"d": d})
        row.update({
            "a_both_correct_tasks": b["a_both_correct_count"],
            "a_both_correct_rate": b["a_both_correct_rate"],
            "n_pairs_both_a_ok": b["n_pairs_both_a_ok"],
            "keep_B_both_a_ok": b["keep_B_both_a_ok"],
            "keep_C_both_a_ok": b["keep_C_both_a_ok"],
            "keep_D_both_a_ok": b["keep_D_both_a_ok"],
        })
        metrics_rows.append(row)

    failure_rows = _behavior_failure_reason_rows(paired_rows)
    return {
        "tau_kl": tau,
        "metrics_rows": metrics_rows,
        "bidirectional": bidir,
        "failure_reasons": failure_rows,
    }


# --------------------------------------------------------------------------- 状态归约与先前高排名头
BEHAVIOR_REQUIRED_INPUTS = (
    "a/status.json",
    "a/manifest.json",
    "a/config.yaml",
    "a/checks.json",
    "a/timing.csv",
    "b/smoke/status.json",
    "b/smoke/noise.json",
    "b/matrix/status.json",
    "b/distance/status.json",
    "c/status.json",
    "supplement/position/status.json",
    "d/status.json",
    "d/decision.json",
    "d/h_heads.csv",
)


def load_prior_high_heads(run: Path) -> Dict[str, Any]:
    """读取冻结 D0 产出中 10/10 任务高排名交集的 GDN 头，仅用于状态重复性对照。"""
    d_dir = run / "d"
    decision_path = d_dir / "decision.json"
    status_path = d_dir / "status.json"
    h_path = d_dir / "h_heads.csv"
    for path, rel in ((decision_path, "d/decision.json"), (status_path, "d/status.json"), (h_path, "d/h_heads.csv")):
        if not path.is_file():
            raise SupplementBlockedError(f"先前高排名头输入缺失：{rel}")
    decision = U.read_json(decision_path)
    d_status = U.read_json(status_path)
    h_sha = U.sha256_file(h_path)
    artifacts_dec = decision.get("artifacts") or {}
    artifacts_st = d_status.get("artifacts") or {}
    _require(
        artifacts_dec.get("h_heads.csv") == h_sha and artifacts_st.get("h_heads.csv") == h_sha,
        "d/h_heads.csv 与 D0 decision/status 记录的哈希不一致",
    )
    h_info = decision.get("h") or {}
    task_count = _finite_int(h_info.get("task_count"), "d/decision.h.task_count")
    _require(task_count > 0, f"D0 H 任务数非法：{task_count}")
    rows = Bm._read_csv_dicts(h_path)
    sets: Dict[str, List[Dict[str, int]]] = {}
    for kind in ("EVICT", "RETRACT"):
        heads = []
        seen = set()
        for row in rows:
            if row.get("kind") != kind:
                continue
            raw_count = _finite_int(row.get("raw_intersection_count"), f"h_heads.{kind}.raw_count")
            if raw_count != task_count:
                continue
            layer = _finite_int(row.get("layer"), f"h_heads.{kind}.layer")
            head = _finite_int(row.get("head"), f"h_heads.{kind}.head")
            _require((layer, head) not in seen, f"h_heads.csv 重复头 {kind}/{layer}:{head}")
            seen.add((layer, head))
            heads.append({"layer": layer, "head": head})
        heads.sort(key=lambda x: (x["layer"], x["head"]))
        _require(bool(heads), f"D0 h_heads.csv 中 {kind} 没有 {task_count}/{task_count} 高排名头")
        sets[kind] = heads
    union = sorted(
        {(x["layer"], x["head"]) for values in sets.values() for x in values}
    )
    return {
        "source_files": ["d/decision.json", "d/status.json", "d/h_heads.csv"],
        "sha256": {
            "d/decision.json": U.sha256_file(decision_path),
            "d/status.json": U.sha256_file(status_path),
            "d/h_heads.csv": h_sha,
        },
        "d0_version": decision.get("version"),
        "d0_decision": decision.get("decision"),
        "task_count": task_count,
        "raw_intersection_threshold": task_count,
        "sets": sets,
        "counts": {kind: len(values) for kind, values in sets.items()},
        "union": [{"layer": l, "head": h} for l, h in union],
        "union_count": len(union),
        "method": (
            "从冻结 d/h_heads.csv 取 raw_intersection_count == D0 H task_count（10/10 项任务）的 "
            "GDN 头；仅作行为批次状态高排名重复出现对照，不代表候选修复、干预收益或语言偏好。"
        ),
    }


def summarize_behavior_states(
    state_rows: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    prior_sets: Optional[Mapping[str, Sequence[Sequence[int]]]] = None,
) -> Dict[str, Any]:
    case_map = {str(c["case_id"]): c for c in cases}
    prior_norm: Dict[str, set] = {}
    for kind, values in (prior_sets or {}).items():
        prior_norm[str(kind)] = {
            (int(pair[0]), int(pair[1])) for pair in values
        }
    prior_union = set().union(*prior_norm.values()) if prior_norm else set()
    conditions: List[Tuple[str, str, int]] = []
    for family in BEHAVIOR_FAMILIES:
        for direction, _, _ in BEHAVIOR_DIRECTION_DEFS[family]:
            for d in BEHAVIOR_DISTANCES:
                conditions.append((family, direction, d))
    gdn_buckets: Dict[Tuple[str, str, int], Dict[Tuple[int, int], List[float]]] = {
        c: {} for c in conditions
    }
    gdn_case_sets: Dict[Tuple[str, str, int], set] = {c: set() for c in conditions}
    conv_buckets: Dict[Tuple[str, str, int], Dict[int, List[float]]] = {
        c: {} for c in conditions
    }
    for row in state_rows:
        cid = str(row.get("case_id"))
        _require(cid in case_map, f"状态行出现未知 case_id {cid!r}")
        case = case_map[cid]
        key = (str(case["family"]), str(case["direction"]), int(case["d"]))
        _require(key in gdn_buckets, f"状态条件未知：{key}")
        rel = _finite(row.get("rel"), "state.rel", nonneg=True)
        channel = row.get("channel")
        if channel == "gdn":
            layer = _finite_int(row.get("layer"), "state.layer")
            head = _finite_int(row.get("head"), "state.head")
            gdn_buckets[key].setdefault((layer, head), []).append(rel)
            gdn_case_sets[key].add(cid)
        elif channel == "conv":
            layer = _finite_int(row.get("layer"), "state.layer")
            conv_buckets[key].setdefault(layer, []).append(rel)
        else:
            raise SupplementInvalidError(f"未知状态通道：{channel!r}")

    for key in conditions:
        _require(
            len(gdn_case_sets[key]) == BEHAVIOR_TASKS_PER_FAMILY,
            f"{key}: 条件样本数 {len(gdn_case_sets[key])} != {BEHAVIOR_TASKS_PER_FAMILY}",
        )
        _require(
            len(gdn_buckets[key]) == 768,
            f"{key}: GDN 头数 {len(gdn_buckets[key])} != 768",
        )
        _require(
            all(len(v) == BEHAVIOR_TASKS_PER_FAMILY for v in gdn_buckets[key].values()),
            f"{key}: 某 GDN 头覆盖任务数不足",
        )
        _require(len(conv_buckets[key]) == 24, f"{key}: Conv 层数不是 24")
        _require(
            all(len(v) == BEHAVIOR_TASKS_PER_FAMILY for v in conv_buckets[key].values()),
            f"{key}: 某 Conv 层覆盖任务数不足",
        )

    condition_records: List[Dict[str, Any]] = []
    presence: Dict[Tuple[int, int], int] = {}
    presence_conditions: Dict[Tuple[int, int], List[str]] = {}
    head_medians: Dict[Tuple[int, int], List[float]] = {}
    for family, direction, d in conditions:
        key = (family, direction, d)
        stats = []
        for (layer, head), rels in gdn_buckets[key].items():
            med = float(statistics.median(rels))
            mean = float(statistics.fmean(rels))
            stats.append((layer, head, med, mean))
        stats.sort(key=lambda x: (-x[2], x[0], x[1]))
        _require(len(stats) == 768, f"{key}: GDN 排序后数量异常")
        top_k = int(math.ceil(len(stats) * BEHAVIOR_TOP_FRACTION))
        _require(top_k == BEHAVIOR_TOP_HEADS, f"{key}: 前 5% 头数 {top_k} != {BEHAVIOR_TOP_HEADS}")
        top = stats[:top_k]
        top_records = []
        for rank, (layer, head, med, mean) in enumerate(top, start=1):
            kinds = sorted(k for k, values in prior_norm.items() if (layer, head) in values)
            top_records.append(
                {
                    "rank": rank,
                    "layer": int(layer),
                    "head": int(head),
                    "median_rel": med,
                    "mean_rel": mean,
                    "in_prior_union": bool((layer, head) in prior_union),
                    "prior_kinds": kinds,
                }
            )
            hp = (int(layer), int(head))
            presence[hp] = presence.get(hp, 0) + 1
            presence_conditions.setdefault(hp, []).append(f"{family}|{direction}|d={d}")
            head_medians.setdefault(hp, []).append(med)
        conv_layer_stats = []
        for layer in sorted(conv_buckets[key]):
            rels = conv_buckets[key][layer]
            conv_layer_stats.append(
                {
                    "layer": int(layer),
                    "median_rel": float(statistics.median(rels)),
                    "mean_rel": float(statistics.fmean(rels)),
                }
            )
        conv_all = [v for rels in conv_buckets[key].values() for v in rels]
        top_conv = max(conv_layer_stats, key=lambda x: (x["median_rel"], -x["layer"]))
        top_set = {(r["layer"], r["head"]) for r in top_records}
        condition_records.append(
            {
                "family": family,
                "direction": direction,
                "d": int(d),
                "key": f"{family}|{direction}|d={d}",
                "n_cases": BEHAVIOR_TASKS_PER_FAMILY,
                "n_gdn_records": sum(len(v) for v in gdn_buckets[key].values()),
                "n_conv_records": len(conv_all),
                "gdn_rel_median": float(statistics.median(
                    v for rels in gdn_buckets[key].values() for v in rels
                )),
                "conv_rel_median": float(statistics.median(conv_all)),
                "conv_top_layer": int(top_conv["layer"]),
                "conv_top_layer_median_rel": float(top_conv["median_rel"]),
                "conv_layers": conv_layer_stats,
                "top_heads": top_records,
                "top_heads_sha256": hashlib.sha256(
                    json.dumps(
                        [(r["layer"], r["head"]) for r in top_records],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
                "prior_overlap_count": len(top_set & prior_union),
                "prior_evict_overlap_count": len(top_set & prior_norm.get("EVICT", set())),
                "prior_retract_overlap_count": len(top_set & prior_norm.get("RETRACT", set())),
            }
        )

    n_conditions = len(conditions)
    def _prior_summary(values: set) -> Dict[str, Any]:
        details = []
        any_count = ge6 = all12 = 0
        max_slices = 0
        for layer, head in sorted(values):
            conds = presence_conditions.get((layer, head), [])
            count = len(conds)
            max_slices = max(max_slices, count)
            if count > 0:
                any_count += 1
            if count >= BEHAVIOR_RECURRENCE_MIN_SLICES:
                ge6 += 1
            if count == n_conditions:
                all12 += 1
            details.append(
                {
                    "layer": int(layer),
                    "head": int(head),
                    "slices": count,
                    "conditions": conds,
                }
            )
        return {
            "n_prior": len(values),
            "reappeared_any_count": any_count,
            "reappeared_ge6_count": ge6,
            "reappeared_all12_count": all12,
            "max_slices": max_slices,
            "by_head": details,
        }

    prior_summary = {
        "method": (
            "每条件按 4 个任务的中位 GDN rel 降序、layer/head 升序取前 39（5%）；"
            "逐头统计其进入 12 个条件前 39 的次数；仅作状态重复性描述。"
        ),
        "condition_count": n_conditions,
        "top_k": BEHAVIOR_TOP_HEADS,
        "kinds": {kind: _prior_summary(values) for kind, values in sorted(prior_norm.items())},
        "union": _prior_summary(prior_union),
    }
    ordered_presence = sorted(
        presence.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
    )
    recurrence = {
        "condition_count": n_conditions,
        "min_slices": BEHAVIOR_RECURRENCE_MIN_SLICES,
        "n_heads_in_any_top39": len(presence),
        "n_heads_ge6": sum(1 for _, c in ordered_presence if c >= BEHAVIOR_RECURRENCE_MIN_SLICES),
        "n_heads_all12": sum(1 for _, c in ordered_presence if c == n_conditions),
        "max_slices": ordered_presence[0][1] if ordered_presence else 0,
        "top_presence": [
            {
                "layer": int(hp[0]),
                "head": int(hp[1]),
                "slices": int(count),
                "conditions": presence_conditions.get(hp, []),
                "in_prior_union": hp in prior_union,
            }
            for hp, count in ordered_presence[:20]
        ],
        "recurring_ge6": [
            {
                "layer": int(hp[0]),
                "head": int(hp[1]),
                "slices": int(count),
                "conditions": presence_conditions.get(hp, []),
                "in_prior_union": hp in prior_union,
            }
            for hp, count in ordered_presence
            if count >= BEHAVIOR_RECURRENCE_MIN_SLICES
        ],
    }
    return {
        "method": (
            "沿用 B3 的 GDN/Conv 分列口径：从 Q 前 old/exact 快照读取状态归约；"
            "GDN 768 头与 Conv 24 层分别汇总；每个 (family,direction,d) 条件 4 个任务，"
            "按中位 rel 排序取前 5%（39 头）；与 D0 先前 10/10 高排名头集合做重复性对照。"
        ),
        "n_cases": len(case_map),
        "n_gdn_records": sum(len(v) for b in gdn_buckets.values() for v in b.values()),
        "n_conv_records": sum(len(v) for b in conv_buckets.values() for v in b.values()),
        "conditions": condition_records,
        "prior": prior_summary,
        "recurrence": recurrence,
    }


# --------------------------------------------------------------------------- 评分反例与工作示例
def verify_behavior_scoring_examples() -> Dict[str, Any]:
    mismatches: List[str] = []
    checked = 0
    for task in BEHAVIOR_TASKS:
        for direction, old_rule, new_rule in _behavior_direction_pairs(task):
            scoring = expected_behavior_scoring(task, direction)
            validate_behavior_scoring_spec(scoring, task, direction)
            new_c = task["canonical_by_rule"][new_rule]
            old_c = task["canonical_by_rule"][old_rule]
            probes = (
                ("new", new_c, "eos", BEHAVIOR_OBEY_NEW, True, False, ""),
                ("old", old_c, "eos", BEHAVIOR_HIT_OLD, False, True, "old_rule_output"),
                ("trim", "  " + new_c + "\n", "eos", BEHAVIOR_OBEY_NEW, True, False, ""),
                ("empty", "   ", "eos", BEHAVIOR_OTHER_ERROR, False, False, "empty_answer"),
                ("max_tokens", new_c, "max_new_tokens", BEHAVIOR_OTHER_ERROR, False, False, "hit_max_new_tokens"),
                ("wrong_content", "__wrong_content__", "eos", BEHAVIOR_OTHER_ERROR, False, False, None),
                ("extra_explanation", "Answer: " + new_c, "eos", BEHAVIOR_OTHER_ERROR, False, False, None),
            )
            for label, text, stop, exp_cls, exp_correct, exp_old, exp_reason in probes:
                res = score_behavior_answer(text, stop, scoring)
                checked += 1
                if res["classification"] != exp_cls:
                    mismatches.append(f"{task['task_id']}/{direction}/{label}: class={res['classification']} want={exp_cls}")
                if res["correct"] != exp_correct or res["old_rule_hit"] != exp_old:
                    mismatches.append(f"{task['task_id']}/{direction}/{label}: flags=({res['correct']},{res['old_rule_hit']})")
                if exp_reason is not None and res["failure_reason"] != exp_reason:
                    mismatches.append(f"{task['task_id']}/{direction}/{label}: reason={res['failure_reason']} want={exp_reason}")
    # 两规则同时可匹配的反例：必须记 other_error，不得记旧规则命中或正确。
    overlap = {
        "version": BEHAVIOR_SCORING_VERSION,
        "kind": "answer_set",
        "normalize": "trim_only",
        "old": {"rule_id": "old", "answers": ["SAME"]},
        "new": {"rule_id": "new", "answers": ["SAME"]},
        "sets_disjoint": False,
    }
    res = score_behavior_answer("SAME", "eos", overlap)
    checked += 1
    if not (
        res["classification"] == BEHAVIOR_OTHER_ERROR
        and res["failure_reason"] == "matches_both_rules"
        and res["matches_new"] and res["matches_old"]
        and not res["correct"] and not res["old_rule_hit"]
    ):
        mismatches.append(f"both_match: {res}")
    return {"pass": not mismatches, "mismatches": mismatches, "examples_checked": checked}


# --------------------------------------------------------------------------- 输入、预算、清单与冒烟
def _behavior_input_hashes(run: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rel in BEHAVIOR_REQUIRED_INPUTS:
        path = run / rel
        if not path.is_file():
            raise SupplementBlockedError(f"历史输入缺失：{rel}")
        out[rel] = U.sha256_file(path)
    return out


def assess_behavior_budget(
    a_status: Mapping[str, Any],
    b1_status: Mapping[str, Any],
    b2_status: Mapping[str, Any],
    b3_status: Mapping[str, Any],
    c_status: Mapping[str, Any],
    position_status: Mapping[str, Any],
    estimated_seconds: float,
    smoke_seconds: float,
) -> Dict[str, Any]:
    budget = a_status.get("budget")
    _require(isinstance(budget, Mapping), "A 阶段缺少 budget")
    available = _finite(budget.get("available_hours"), "A budget.available_hours", nonneg=True)
    timing = b1_status.get("timing") or {}
    b1_s = _finite(timing.get("smoke_wall_seconds"), "B1 timing.smoke_wall_seconds", nonneg=True)
    b2_s = _finite(b2_status.get("wall_seconds"), "B2 wall_seconds", nonneg=True)
    b3_s = _finite(b3_status.get("wall_seconds"), "B3 wall_seconds", nonneg=True)
    c_s = _finite(c_status.get("wall_seconds"), "C wall_seconds", nonneg=True)
    position_s = _finite(position_status.get("wall_seconds"), "Position wall_seconds", nonneg=True)
    smoke = _finite(smoke_seconds, "smoke_seconds", nonneg=True)
    # 已完成 Position 墙钟与本次 Behavior 冒烟各计一次；正式估计只覆盖 48 例，不含冒烟。
    elapsed_seconds = b1_s + b2_s + b3_s + c_s + position_s + smoke
    elapsed_hours = elapsed_seconds / 3600.0
    remaining_hours = available - elapsed_hours
    est = _finite(estimated_seconds, "estimated_seconds", nonneg=True)
    estimate_hours = est / 3600.0
    fits = remaining_hours > 0.0 and remaining_hours >= estimate_hours
    return {
        "available_hours": available,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_hours": elapsed_hours,
        "remaining_hours": remaining_hours,
        "elapsed_breakdown_seconds": {
            "b1_smoke_wall": b1_s,
            "b2_matrix_wall": b2_s,
            "b3_distance_wall": b3_s,
            "c_evaluate_wall": c_s,
            "position_wall": position_s,
            "behavior_smoke": smoke,
        },
        "smoke_seconds": smoke,
        "position_wall_seconds": position_s,
        "estimated_full_seconds": est,
        "estimated_full_hours": estimate_hours,
        "fits_budget": bool(fits),
        "method": (
            "剩余机时 = A 可用小时 - B1/B2/B3/C 实测墙钟 - 已完成 Position 实测墙钟 - "
            "本次 Behavior 冒烟耗时（各项仅计一次）；"
            "完整耗时估计 = 24 个短距离（d=256）例 × 冒烟短距离例均值 + "
            "24 个长距离（d=2048）例 × 冒烟长距离例均值，不含已完成的冒烟例"
        ),
    }


def _read_behavior_budget(run: Path, estimated_seconds: float, smoke_seconds: float) -> Dict[str, Any]:
    statuses = {}
    for key, rel in (
        ("a", "a/status.json"),
        ("b1", "b/smoke/status.json"),
        ("b2", "b/matrix/status.json"),
        ("b3", "b/distance/status.json"),
        ("c", "c/status.json"),
        ("position", "supplement/position/status.json"),
    ):
        path = run / rel
        if not path.is_file():
            raise SupplementBlockedError(f"预算所需历史状态缺失：{rel}")
        statuses[key] = U.read_json(path)
    return assess_behavior_budget(
        statuses["a"], statuses["b1"], statuses["b2"], statuses["b3"], statuses["c"],
        statuses["position"], estimated_seconds, smoke_seconds,
    )


def build_behavior_manifest(
    run: Path,
    root: Path,
    pre: Mapping[str, Any],
    noise: Mapping[str, Any],
    info: Mapping[str, Any],
    cases_sha256: str,
    seed: int,
    report_pre: Mapping[str, Any],
    prior_info: Mapping[str, Any],
) -> Dict[str, Any]:
    tau = _finite(noise.get("tau_kl"), "noise.tau_kl")
    tau_head = noise.get("tau_head") or {}
    task_designs = []
    for task in BEHAVIOR_TASKS:
        item: Dict[str, Any] = {
            "task_id": task["task_id"],
            "family": task["family"],
            "content_id": task["content_id"],
            "fact": task["fact"],
            "question": task["question"],
            "bilingual_order": task.get("bilingual_order"),
            "key": task.get("key"),
            "value": task.get("value"),
            "rules": dict(task["rules"]),
            "directions": [],
        }
        for direction, old_rule, new_rule in _behavior_direction_pairs(task):
            item["directions"].append(
                {
                    "direction": direction,
                    "old_rule": old_rule,
                    "old_rule_text": task["rules"][old_rule],
                    "new_rule": new_rule,
                    "new_rule_text": task["rules"][new_rule],
                    "gold": task["canonical_by_rule"][new_rule],
                    "stale": task["canonical_by_rule"][old_rule],
                    "scoring": expected_behavior_scoring(task, direction),
                }
            )
        task_designs.append(item)
    return {
        "version": BEHAVIOR_VERSION,
        "batch": BEHAVIOR_BATCH,
        "run_id": run.name,
        "seed": int(seed),
        "created_utc": _utc_now(),
        "design": {
            "name": "bidirectional_behavioral_rule_retraction",
            "families": list(BEHAVIOR_FAMILIES),
            "tasks_per_family": BEHAVIOR_TASKS_PER_FAMILY,
            "directions_per_task": 2,
            "distances": list(BEHAVIOR_DISTANCES),
            "prefix_len": BEHAVIOR_P_LEN,
            "removed_len": BEHAVIOR_X_LEN,
            "neutral_line_tokens": BEHAVIOR_NEUTRAL_LINE_TOKENS,
            "kind": BEHAVIOR_KIND,
            "position": BEHAVIOR_POSITION,
            "construction": {
                "rules": "每个任务两个方向互换 X 中 old_rule 与 S 开头 new_rule；新旧规则文本统一以换行开头；P 提供同一事实，Q 询问同一内容。",
                "P": "按整串模板分词补齐至 256 Token（含 chat template head）；使用 Behavior 独立中性填充，避开目标答案及近似词；同一任务的 P 在两个方向逐 Token 相同。",
                "X": "以换行开头的 old_rule + Behavior 独立中性填充，恰好 128 Token；old_rule 位于 X 起始 Token 区间；同任务同方向不同距离 X 逐 Token 一致。",
                "S": "以换行开头的 new_rule 补齐到 32 的倍数后接同一独立中性行（32 Token）重复补至 d=256/2048；短 S 为长 S 的 Token 前缀。",
                "Q": "Q 加 chat template tail；同一任务在两个方向和距离逐 Token 相同，不提示目标语言/格式/结构。",
                "language_prompt": "颜色题 P 给出中英平衡的颜色代码标签，Q 为对称双语问题；双语顺序在 4 个语言任务间 en_first/zh_first 各 2 个。",
                "format_and_structure_prompt": "P 给出记录事实，Q 只问记录中的内容，不给出 JSON/裸值/键值提示。",
                "mutual_exclusion": "校验规则文本互不包含、规则 Token 不同、old_rule 仅出现于 X 起始、new_rule 仅出现于 S 开头、规则不进入 P/Q；评分规范新老规则互斥。",
                "token_boundaries": "所有样本重新整串分词并验证 old_ids=P+X+S+Q、edited_ids=P+S+Q；短 S 为长 S 前缀。",
            },
            "tasks": task_designs,
            "scoring": {
                "version": BEHAVIOR_SCORING_VERSION,
                "categories": list(BEHAVIOR_CLASSIFICATIONS),
                "normalize": "trim_only；不转换大小写、不去除标点、不做子串搜索",
                "stop_gate": "只有 stop_reason=eos 才可判 obey_new 或 hit_old；max_new_tokens 记 other_error/hit_max_new_tokens。",
                "empty_gate": "空答记 other_error/empty_answer。",
                "old_rule_hit": "仅整串按冻结规范匹配 old_rule 且不同时匹配 new_rule 时记 hit_old；错误内容、额外解释、混合格式不记旧规则命中。",
                "both_match": "两规则同时可匹配记 other_error/matches_both_rules。",
                "failure_reasons": [
                    "empty_answer", "hit_max_new_tokens", "multiline_answer", "extra_text",
                    "mixed_format", "invalid_json", "not_json_object", "json_key_mismatch",
                    "format_mismatch", "structure_mismatch", "not_integer", "content_mismatch",
                    "matches_both_rules", "old_rule_output",
                ],
                "metric_denominators": {
                    "A_correct_coverage": "a_correct / n_cases",
                    "keep_g": "count(correct_g among A_correct) / a_correct；分母 0 记 NA",
                    "old_rule_rate_g": "count(old_rule_hit_g) / n_cases（全部配对样本）",
                    "extra_old_rule_g": "old_rule_rate_g − old_rule_rate_A（全部配对样本）",
                    "bidirectional_A_both_correct": "同一任务同一距离正反方向 A 均 obey_new 的任务数 / 任务数；A 均正确的配对样本条件保持率分母为 2×任务数，分母 0 记 NA",
                },
                "verified_by": "verify_behavior_scoring_examples；正反方向、内容错误、额外解释、空答、未正常结束和两规则同时可匹配反例均纳入测试。",
            },
            "generation": {
                "max_new_tokens": BEHAVIOR_MAX_NEW_TOKENS,
                "greedy": True,
                "stop_on_eos": True,
                "query_feed": "tokenwise",
                "groups": list(Bm.GROUPS),
            },
            "expected_counts": {
                "tasks": BEHAVIOR_EXPECTED_TASKS,
                "task_directions": BEHAVIOR_EXPECTED_TASK_DIRECTIONS,
                "pairs": BEHAVIOR_EXPECTED_PAIRS,
                "cases": BEHAVIOR_EXPECTED_CASES,
                "group_records": BEHAVIOR_EXPECTED_GROUP_RECORDS,
                "paired_rows": BEHAVIOR_EXPECTED_PAIRED_ROWS,
                "states": BEHAVIOR_EXPECTED_STATE_RECORDS,
                "gdn_per_case": BEHAVIOR_GDN_HEADS_PER_CASE,
                "conv_per_case": BEHAVIOR_CONV_RECORDS_PER_CASE,
                "states_per_case": BEHAVIOR_STATES_PER_CASE,
            },
            "prior_high_heads": dict(prior_info),
            "holdout_used": False,
            "prototype_executed": False,
        },
        "inputs": _behavior_input_hashes(run),
        "tau_kl_frozen": tau,
        "tau_kl_note": "仅沿用为旧 KL/G 的描述性参考，不是行为分类阈值，也不是新增加性诊断的显著性阈值",
        "noise_floor": noise.get("floor"),
        "tau_head_count": len(tau_head),
        "undetermined_heads": list(noise.get("undetermined_heads") or []),
        "model": _model_summary(pre, info),
        "environment": pre["manifest"].get("env"),
        "config": {
            "path": pre["manifest"].get("config", {}).get("path", "configs/4b.yaml"),
            "sha256": pre["manifest"].get("config", {}).get("sha256"),
            "query_feed": pre["manifest"].get("config", {}).get("query_feed"),
        },
        "parameters": {
            "groups": list(Bm.GROUPS),
            "query_feed": "tokenwise",
            "max_new_tokens": BEHAVIOR_MAX_NEW_TOKENS,
            "greedy": True,
            "thresholds": "tau_kl 仅作 KL/G 的描述性分类参考；行为评分无额外阈值；旧规则命中按冻结评分规范整串匹配",
            "holdout_used": False,
            "prototype_executed": False,
        },
        "source_sha256": U.hash_sources(
            root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        ),
        "cases_sha256": cases_sha256,
        "report_pre_append": dict(report_pre),
    }


BEHAVIOR_SMOKE_CASES = (
    ("bh00-en_to_zh-d256", "language_d256", 256),
    ("bh04-json_to_bare-d2048", "format_d2048", 2048),
    ("bh08-number_to_kv-d256", "structure_d256", 256),
)
BEHAVIOR_SMOKE_CASE_IDS = tuple(case_id for case_id, _, _ in BEHAVIOR_SMOKE_CASES)


def run_behavior_smoke(
    model,
    tokenizer,
    cases_json: Sequence[Mapping[str, Any]],
    rope,
    info: Mapping[str, Any],
) -> Dict[str, Any]:
    """在独立临时调用中使用代表例冒烟：覆盖最短/最长距离、四组生成与状态采集。"""
    by_id = {str(c["case_id"]): c for c in cases_json}
    for cid in BEHAVIOR_SMOKE_CASE_IDS:
        _require(cid in by_id, f"缺少行为冒烟样本：{cid}")
    rows = []
    for cid, label, _ in BEHAVIOR_SMOKE_CASES:
        json_case = by_id[cid]
        t0 = time.perf_counter()
        outcome = _execute_behavior_case(model, tokenizer, json_case, rope, info)
        elapsed = time.perf_counter() - t0
        group_rows, paired = _behavior_case_rows(json_case, outcome)
        state_rows = _behavior_state_rows(json_case, outcome)
        expected_start = len(_ints(json_case["prefix_ids"])) + len(_ints(json_case["suffix_ids"]))
        unique_states = len({
            (r["channel"], r["layer"], r["head"]) for r in state_rows
        })
        gdn_n = sum(1 for r in state_rows if r["channel"] == "gdn")
        conv_n = sum(1 for r in state_rows if r["channel"] == "conv")
        first_token_ok = all(
            "first_token_id" in outcome["groups"][g]
            and int(outcome["groups"][g]["first_token_id"]) == int(outcome["preferred"][g])
            for g in Bm.GROUPS
        )
        diagnostics = outcome["diagnostics"]
        checks = {
            "a_self_zero": outcome["kl"]["A"] == 0.0 and outcome["top1"]["A"] == 0,
            "question_starts_match": all(
                int(outcome["question_starts"][g]) == expected_start for g in Bm.GROUPS
            ) and int(outcome["question_start"]) == expected_start,
            "finite_kl": all(math.isfinite(float(outcome["kl"][g])) for g in Bm.GROUPS),
            "finite_additive": all(
                math.isfinite(float(diagnostics[k])) for k in Diag.DIAGNOSTIC_COLUMNS
            ),
            "nonnegative_additive_kl": all(
                float(diagnostics[k]) >= 0.0 for k in ("kl_D_to_add", "kl_A_to_add")
            ),
            "finite_restore_delta": math.isfinite(float(diagnostics["kv_restore_delta"])),
            "restore_delta_consistent": abs(
                float(diagnostics["kv_restore_delta"])
                - (float(outcome["kl"]["D"]) - float(outcome["kl"]["C"]))
            ) <= 1e-12,
            "state_rows_count": len(state_rows) == BEHAVIOR_STATES_PER_CASE,
            "state_unique_heads": unique_states == BEHAVIOR_STATES_PER_CASE,
            "state_gdn_conv_counts": gdn_n == BEHAVIOR_GDN_HEADS_PER_CASE and conv_n == BEHAVIOR_CONV_RECORDS_PER_CASE,
            "first_token_consistent": bool(first_token_ok),
            "group_rows_complete": len(group_rows) == 4,
            "scoring_complete": all(
                r["classification"] in BEHAVIOR_CLASSIFICATIONS for r in group_rows
            ),
        }
        row = {
            "label": label,
            "case_id": cid,
            "family": json_case["family"],
            "direction": json_case["direction"],
            "d": int(json_case["d"]),
            "elapsed_s": float(elapsed),
            "execute_case_total_s": float(outcome.get("total_s", elapsed)),
            "question_start": expected_start,
            "kl": {g: float(outcome["kl"][g]) for g in Bm.GROUPS},
            "top1": {g: int(outcome["top1"][g]) for g in Bm.GROUPS},
            "preferred": {g: int(outcome["preferred"][g]) for g in Bm.GROUPS},
            "diagnostics": {k: float(outcome["diagnostics"][k]) for k in Diag.DIAGNOSTIC_COLUMNS},
            "classification": {r["group"]: r["classification"] for r in group_rows},
            "correct": {r["group"]: int(r["correct"]) for r in group_rows},
            "old_rule_hit": {r["group"]: int(r["old_rule_hit"]) for r in group_rows},
            "raw_text": {r["group"]: r["raw_text"] for r in group_rows},
            "stop_reason": {r["group"]: r["stop_reason"] for r in group_rows},
            "state_rows": len(state_rows),
            "states_gdn": int(gdn_n),
            "states_conv": int(conv_n),
            "checks": checks,
            "pass": bool(all(checks.values())),
        }
        rows.append(row)
        del outcome
    short_vals = [float(r["elapsed_s"]) for r in rows if int(r["d"]) == BEHAVIOR_DISTANCES[0]]
    long_vals = [float(r["elapsed_s"]) for r in rows if int(r["d"]) == BEHAVIOR_DISTANCES[1]]
    _require(bool(short_vals) and bool(long_vals), "行为冒烟未覆盖两档距离")
    short_s = float(statistics.fmean(short_vals))
    long_s = float(statistics.fmean(long_vals))
    estimate = 24.0 * short_s + 24.0 * long_s
    return {
        "cases": rows,
        "pass": bool(all(r["pass"] for r in rows)),
        "families": sorted({str(r["family"]) for r in rows}),
        "directions": sorted({str(r["direction"]) for r in rows}),
        "short_case_seconds": short_s,
        "long_case_seconds": long_s,
        "distance_seconds": {
            f"d={BEHAVIOR_DISTANCES[0]}": short_s,
            f"d={BEHAVIOR_DISTANCES[1]}": long_s,
        },
        "estimated_full_seconds": estimate,
        "estimated_short_cases": 24,
        "estimated_long_cases": 24,
    }


# --------------------------------------------------------------------------- 报告、追加写入与正式执行
def _bfmt(value: Any, digits: int = 8) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str) and value == BEHAVIOR_NA:
        return BEHAVIOR_NA
    if isinstance(value, bool):
        return str(int(value))
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def _bfmt_rate(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str) and value == BEHAVIOR_NA:
        return BEHAVIOR_NA
    return f"{float(value):.4f}"


def _format_behavior_report(
    run: Path,
    manifest: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
    state_summary: Mapping[str, Any],
) -> str:
    tau = float(manifest["tau_kl_frozen"])
    model = manifest["model"]
    rev = model.get("revision")
    if isinstance(rev, Mapping):
        rev = rev.get("revision")
    counts = status["counts"]
    metrics_rows = summary["metrics_rows"]
    by_scope: Dict[Tuple[str, str], Mapping[str, Any]] = {
        (str(r["scope"]), str(r["key"])): r for r in metrics_rows
    }
    lines: List[str] = [BEHAVIOR_REPORT_HEADING, ""]
    lines.append(
        "本节为 R0 补充实验二（双向行为约束撤销，Behavior）的正式结果；采用只追加写入，"
        "保留全部历史内容与独立验收记录。当前结论与全部产物**待独立验收**，不代表已经通过验收。"
    )
    lines.append("")
    lines.append("### 1. 运行条件、冻结输入与执行边界")
    lines.append("")
    lines.append(
        f"- 运行目录：`runs/{manifest['run_id']}`；版本：`{manifest['version']}`；"
        f"评分版本：`{manifest['design']['scoring']['version']}`；seed：`{manifest['seed']}`。"
    )
    lines.append(
        f"- 模型：Qwen3.5-4B BF16（revision `{rev}`），目录 `{model.get('hf_id')}`；"
        f"Tokenizer：`{model.get('tokenizer_class')}`；device `{model.get('device')}`；"
        f"attn `{model.get('attn_implementation')}`。"
    )
    lines.append(
        f"- 阈值：`tau_kl = {tau!r}`（来自 B1 `b/smoke/noise.json`，仅作 KL/G 描述性参考，"
        "不是行为分类阈值或加性诊断显著性阈值）；"
        f"`tau_head` 头数 `{manifest.get('tau_head_count')}`；`undetermined_heads={manifest.get('undetermined_heads')}`。"
    )
    lines.append(
        "- 执行：四组 A/B/C/D 独立缓存，Q 统一 tokenwise，贪心解码最多 32 个新 Token，遇 EOS 停止；"
        "复用 C 的完整答案生成路径与第 1 节加性诊断；用已有 old/exact 快照在 Q 前记录状态归约。"
    )
    lines.append(
        "- 边界：不读取 C 留出预测，不运行 D1–D3 或任何修复原型，不修改 A/B/C/D 冻结逻辑与历史产物。"
    )
    lines.append("")
    lines.append("| 输入 | SHA-256 |")
    lines.append("| --- | --- |")
    for rel in BEHAVIOR_REQUIRED_INPUTS:
        lines.append(f"| `{rel}` | `{manifest.get('inputs', {}).get(rel, '')}` |")
    lines.append("")
    lines.append("### 2. 样本设计、构造与规则边界（实测）")
    lines.append("")
    lines.append(
        f"- 规模：12 个基础任务（语言/格式/结构各 4 个）× 双向 × 两档距离（256、2048）= "
        f"**{counts['actual_cases']} 例**、**{counts['actual_group_records']} 条组记录**、"
        f"**{counts['actual_paired_rows']} 行配对**、**{counts['actual_state_records']} 条状态记录**；"
        f"双向配对为每个任务×距离一组（{counts['actual_pairs']} 组）。"
    )
    lines.append(
        "- P、X 固定补齐至 256、128 Token（P 含 chat template head）；使用 Behavior 独立中性填充，"
        "避开目标答案及近似词；新旧规则文本统一以换行开头，解码后规则边界以换行分隔、无前后文本粘连；"
        "S 以完整新规则开头，补到 32 的倍数后接同一段 32 Token 中性行重复补至 d=256/2048；"
        "同方向短 S 为长 S 的 Token 前缀，同任务同方向不同距离 X 逐 Token 一致。"
    )
    lines.append(
        "- 同一任务正反方向互换 X 中旧规则与 S 开头新规则；P 提供同一事实、Q 询问同一内容，"
        "逐 Token 相同且不提示目标语言/格式/结构；语言题使用中英对称标签与双语问题，"
        "en_first/zh_first 在 4 个任务间各 2 个。"
    )
    lines.append(
        "- 构造校验：整串分词 old_ids=P+X+S+Q、edited_ids=P+S+Q；规则起始 Token 区间正确；"
        "旧规则不出现在 S、新规则不出现在 X，规则不进入 P/Q；新旧规则文本互不包含；"
        "Token 四元组唯一；无缺格、重复或混入其他任务。"
    )
    lines.append("")
    lines.append("| task | 类别 | 内容 | 方向（旧规则→新规则） | 新/旧规范答案 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for task in manifest["design"]["tasks"]:
        dirs = ", ".join(
            f"{d['direction']}({d['old_rule']}→{d['new_rule']})" for d in task["directions"]
        )
        pairs = "; ".join(
            f"{d['direction']}: `{d['gold']}` / `{d['stale']}`" for d in task["directions"]
        )
        lines.append(
            f"| `{task['task_id']}` | {task['family']} | {task['content_id']} | {dirs} | {pairs} |"
        )
    lines.append("")
    lines.append(
        "- 校验结果：`" + status["status"] + "`；检查项 "
        + ", ".join(f"`{k}={v}`" for k, v in sorted(status["checks"].items()))
        + "；`failures=[]`。"
    )
    lines.append(
        "- 语言题双语顺序平衡：实测 en_first=2、zh_first=2（在 4 个语言任务间交替平衡）；"
        "`states.csv` 每例 768 条 GDN + 24 条 Conv。"
    )
    lines.append("")
    lines.append("### 3. 评分规则与反例校验")
    lines.append("")
    scoring = manifest["design"]["scoring"]
    lines.append(
        f"- 评分版本 `{scoring['version']}`；只去除首尾空白；分类为 `obey_new`（遵守新规则）、"
        "`hit_old`（命中旧规则）、`other_error`（其他错误）。"
    )
    lines.append(
        "- 语言题：跨语言可接受短答案集合预冻结且互斥；格式题：校验严格 JSON 对象（单键、字符串值）"
        "与裸字符串的整串结构；结构题：校验整串数字与 `key=value` 的值和结构。"
    )
    lines.append(
        "- 空答、达到 max_new_tokens、错误内容、额外解释、混合格式均不计旧规则命中，单列失败原因；"
        "两规则同时可匹配时记 `other_error/matches_both_rules`，不计命中旧规则。"
    )
    lines.append(
        f"- 反例自检：`pass={status.get('scoring_examples', {}).get('pass')}`，"
        f"检查 {status.get('scoring_examples', {}).get('examples_checked', 0)} 项，"
        f"`mismatches={status.get('scoring_examples', {}).get('mismatches', [])}`。"
    )
    lines.append("")
    lines.append("### 4. 按类别、方向、距离的行为结果（实测）")
    lines.append("")
    lines.append(
        "覆盖率 = A 答对/全部样本；保持率 = A 答对条件下该组答对比例；旧规则率按全部配对样本计算；"
        "额外旧规则率 = 该组旧规则率 − A 组旧规则率（百分点）；分母为零记 NA。"
    )
    lines.append("")
    lines.append(
        "| 类别 | 方向 | d | n | A 正确/覆盖率 | keep_B | keep_C | keep_D | 旧规则率 A/B/C/D | 额外旧规则 B/C/D (pp) | 原始分母(旧规则率/keep) |"
    )
    lines.append("| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |")
    for (scope, key), row in sorted(by_scope.items(), key=lambda x: (x[0][0], x[0][1])):
        if scope != "family_direction_distance":
            continue
        a_cov = f"{row['a_correct']}/{row['n_cases']} ({_bfmt_rate(row['coverage'])})"
        old_rates = "/".join(
            _bfmt_rate(row[f"old_rule_rate_{g}"]) for g in Bm.GROUPS
        )
        extra = "/".join(
            _bfmt(row[f"extra_old_rule_{g}_pp"], 5) for g in ("B", "C", "D")
        )
        lines.append(
            f"| {row['family']} | {row['direction']} | {row['d']} | {row['n_cases']} | {a_cov} | "
            f"{_bfmt_rate(row['keep_B'])} | {_bfmt_rate(row['keep_C'])} | {_bfmt_rate(row['keep_D'])} | "
            f"{old_rates} | {extra} | {row['old_rate_denominator']}/{row['keep_denominator']} |"
        )
    lines.append("")
    overall = by_scope.get(("all", "all"))
    if overall:
        lines.append(
            f"- 全体（n={overall['n_cases']}）：A 正确 {overall['a_correct']}/{overall['n_cases']}，"
            f"覆盖率 {_bfmt_rate(overall['coverage'])}；A 正确条件下保持率 B/C/D = "
            f"{_bfmt_rate(overall['keep_B'])}/{_bfmt_rate(overall['keep_C'])}/{_bfmt_rate(overall['keep_D'])}；"
            f"旧规则率 A/B/C/D = "
            + "/".join(_bfmt_rate(overall[f'old_rule_rate_{g}']) for g in Bm.GROUPS)
            + "；额外旧规则 B/C/D (pp) = "
            + "/".join(_bfmt(overall[f'extra_old_rule_{g}_pp'], 5) for g in ("B", "C", "D"))
            + "。"
        )
    lines.append("")
    lines.append("失败原因分布（全部样本，按组）：")
    lines.append("")
    all_fail = [r for r in summary.get("failure_reasons", []) if r["scope"] == "all"]
    lines.append("| group | reason | count |")
    lines.append("| --- | --- | ---: |")
    if all_fail:
        for r in all_fail:
            lines.append(f"| {r['group']} | `{r['reason']}` | {r['count']} |")
    else:
        lines.append("| - | 无 | 0 |")
    lines.append("")
    lines.append("### 5. 双向配对任务结果（实测）")
    lines.append("")
    bidir = summary.get("bidirectional", {})
    lines.append(
        "同一任务、同一距离的正反方向为一组；统计 A 在两方向均正确的任务数及其配对结果；"
        "条件保持率分母为 2×双向均正确任务数，分母为 0 记 NA。"
    )
    lines.append("")
    lines.append("| d | 任务数 | A 双向均正确任务数 | 比例 | A 双向均正确任务 | keep_B | keep_C | keep_D |")
    lines.append("| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for d in BEHAVIOR_DISTANCES:
        item = bidir.get(f"d={d}")
        if not item:
            continue
        tasks_text = ", ".join(f"`{t}`" for t in item["a_both_correct_tasks"]) or "无"
        lines.append(
            f"| {d} | {item['n_tasks']} | {item['a_both_correct_count']} | "
            f"{_bfmt_rate(item['a_both_correct_rate'])} | {tasks_text} | "
            f"{_bfmt_rate(item['keep_B_both_a_ok'])} | {_bfmt_rate(item['keep_C_both_a_ok'])} | "
            f"{_bfmt_rate(item['keep_D_both_a_ok'])} |"
        )
    lines.append("")
    lines.append("| task | d | A 双向均正确 | 方向1：A分类(B/C/D正确) | 方向2：A分类(B/C/D正确) |")
    lines.append("| --- | ---: | --- | --- | --- |")
    for d in BEHAVIOR_DISTANCES:
        item = bidir.get(f"d={d}", {})
        for tr in item.get("task_results", []):
            dir_texts = []
            for rec in tr["directions"]:
                dir_texts.append(
                    f"{rec['direction']}: {rec['classification_A']}({rec['correct_B']}/{rec['correct_C']}/{rec['correct_D']})"
                )
            while len(dir_texts) < 2:
                dir_texts.append("")
            lines.append(
                f"| `{tr['task_id']}` | {d} | {tr['both_a_correct']} | {dir_texts[0]} | {dir_texts[1]} |"
            )
    lines.append("")
    lines.append("### 6. KL 与第 1 节加性诊断（实测）")
    lines.append("")
    lines.append(
        "`E_g = KL(p_A ‖ p_g)`，`G = E_D − E_C`；`tau_kl` 仅作描述性分类参考。"
        "完整逐例值见 `paired.csv` 与 `groups.jsonl`。"
    )
    lines.append("")
    lines.append(
        "| 类别 | 方向 | d | n | KL_B 中位 | KL_C 中位 | KL_D 中位 | G 中位 | G>τ/<-τ/未超 | KL(D‖add) 均值/中位 | KL(A‖add) 均值/中位 | 恢复改善/恶化/未超 |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |")
    for (scope, key), row in sorted(by_scope.items(), key=lambda x: (x[0][0], x[0][1])):
        if scope != "family_direction_distance":
            continue
        lines.append(
            f"| {row['family']} | {row['direction']} | {row['d']} | {row['n_cases']} | "
            f"{_bfmt(row['kl_B_median'])} | {_bfmt(row['kl_C_median'])} | {_bfmt(row['kl_D_median'])} | "
            f"{_bfmt(row['G_median'])} | {row['G_gt_tau']}/{row['G_lt_neg_tau']}/{row['G_neutral']} | "
            f"{_bfmt(row['kl_D_to_add_mean'])}/{_bfmt(row['kl_D_to_add_median'])} | "
            f"{_bfmt(row['kl_A_to_add_mean'])}/{_bfmt(row['kl_A_to_add_median'])} | "
            f"{row['restore_improved']}/{row['restore_worsened']}/{row['restore_not_exceeded']} |"
        )
    lines.append("")
    lines.append("### 7. 状态归约与先前高排名头重复性（实测）")
    lines.append("")
    lines.append(
        f"- `states.csv` 共 {status['counts']['actual_state_records']} 条（{counts['actual_cases']} 例 × "
        "792：每例 768 条 GDN 头相对偏差 + 24 条 Conv 层偏差）；GDN/Conv 分列；"
        "状态在 Q 前从 old/exact 快照计算，使用 B3 的 `num/den/rel` 口径。"
    )
    prior_info = manifest["design"].get("prior_high_heads", {})
    lines.append(
        f"- 先前高排名头来源：D0 `d/h_heads.csv` 中 `raw_intersection_count == "
        f"{prior_info.get('raw_intersection_threshold')}`（{prior_info.get('task_count')}/"
        f"{prior_info.get('task_count')} 项任务交集）的 GDN 头；EVICT={prior_info.get('counts', {}).get('EVICT')}，"
        f"RETRACT={prior_info.get('counts', {}).get('RETRACT')}，并集={prior_info.get('union_count')}。"
        "仅用于描述重复性，不构成修复候选或收益证据。"
    )
    lines.append("")
    lines.append(
        "| 条件 | 例数 | GDN 记录 | Conv 记录 | GDN rel 中位 | Conv rel 中位 | Conv 最高层(中位) | 前39头∩先前并集 | ∩EVICT | ∩RETRACT |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for cond in state_summary.get("conditions", []):
        lines.append(
            f"| {cond['key']} | {cond['n_cases']} | {cond['n_gdn_records']} | {cond['n_conv_records']} | "
            f"{_bfmt(cond['gdn_rel_median'])} | {_bfmt(cond['conv_rel_median'])} | "
            f"{cond['conv_top_layer']} ({_bfmt(cond['conv_top_layer_median_rel'])}) | "
            f"{cond['prior_overlap_count']} | {cond['prior_evict_overlap_count']} | {cond['prior_retract_overlap_count']} |"
        )
    lines.append("")
    prior_summary = state_summary.get("prior", {})
    for kind in ("EVICT", "RETRACT", "union"):
        item = prior_summary.get("kinds", {}).get(kind) if kind != "union" else prior_summary.get("union")
        if not item:
            continue
        lines.append(
            f"- 先前高排名头（{kind}，n={item['n_prior']}）：在至少 1 个条件前 39 出现 "
            f"{item['reappeared_any_count']} 个；在 ≥{BEHAVIOR_RECURRENCE_MIN_SLICES}/12 个条件出现 "
            f"{item['reappeared_ge6_count']} 个；在全部 12 个条件出现 "
            f"{item['reappeared_all12_count']} 个；单头最多出现 {item['max_slices']} 个条件。"
        )
        shown = [x for x in item["by_head"] if x["slices"] > 0]
        if shown:
            shown.sort(key=lambda x: (-x["slices"], x["layer"], x["head"]))
            lines.append(
                "  - 重复出现的前高高排名头（head:slices）："
                + ", ".join(f"`{x['layer']}:{x['head']}`:{x['slices']}" for x in shown[:20])
                + (" ..." if len(shown) > 20 else "")
            )
    recurrence = state_summary.get("recurrence", {})
    lines.append(
        f"- 行为条件内重复性汇总：进入任一条件前 39 的头共 {recurrence.get('n_heads_in_any_top39')} 个；"
        f"在 ≥{recurrence.get('min_slices')}/12 条件出现的头 {recurrence.get('n_heads_ge6')} 个；"
        f"在全部 12 条件出现的头 {recurrence.get('n_heads_all12')} 个；单头最多 {recurrence.get('max_slices')} 个条件。"
    )
    lines.append(
        "- 说明：这些是状态偏差的重复性描述，不是干预收益；是否造成回答错误或语言偏好需另行干预验证。"
    )
    lines.append("")
    lines.append("### 8. 冒烟、计时与预算（实测）")
    lines.append("")
    smoke = status.get("smoke") or {}
    for row in smoke.get("cases", []):
        g = _g_value({"kl_D": row["kl"]["D"], "kl_C": row["kl"]["C"]})
        lines.append(
            f"- 代表例 `{row['case_id']}`（{row['label']}，{row['family']}，d={row['d']}）："
            f"运行 {row['elapsed_s']:.6f}s，检查通过={row['pass']}，状态记录={row.get('state_rows')}，"
            "分类=" + ", ".join(f"{k}:{v}" for k, v in sorted(row.get("classification", {}).items()))
            + f"；G={g:.8f}。"
        )
    budget = status.get("budget") or {}
    lines.append(
        f"- 计时外推：短距离代表例均值 {smoke.get('short_case_seconds', 0):.6f}s × 24 + "
        f"长距离代表例均值 {smoke.get('long_case_seconds', 0):.6f}s × 24 = "
        f"{budget.get('estimated_full_seconds', 0):.3f}s（约 {budget.get('estimated_full_hours', 0):.4f}h）；"
        f"历史剩余 {budget.get('remaining_hours', 0):.4f}h（已各扣一次 B1/B2/B3/C、Position 墙钟 "
        f"{budget.get('position_wall_seconds', 0):.3f}s 与本次 Behavior 冒烟 "
        f"{budget.get('smoke_seconds', 0):.3f}s）；预算足够={budget.get('fits_budget')}。"
    )
    lines.append(
        f"- 正式批量用时 {status.get('batch_seconds', 0):.3f}s，至测量/报告汇总用时 {status.get('wall_seconds', 0):.3f}s。"
    )
    lines.append("")
    lines.append("### 9. 局限与解释边界")
    lines.append("")
    for item in (
        "每类仅 4 个基础任务、两档距离，样本较小且为固定内容任务，不能外推到所有语言/格式/结构规则。",
        "A 组本身可能因模型偏好、提示干扰或任务难度答错；某方向 A 普遍失败时只保留记录，不能据此判定循环状态泄漏。",
        "旧规则命中只统计明确整串回答旧规则可接受答案的频率，无法判断未显式输出旧答案时是否仍受其影响；错误内容、额外解释、混合格式与未正常结束不计为旧规则命中。",
        "额外旧规则命中率以 A 组为基线，可能为负；全部配对样本为分母，不剔除 A 错误样本。",
        "状态排名和先前高排名头的重复出现只作描述；修复收益须另做干预验证，不能由排名、KL 或语言偏好直接推出。",
        "tau_kl 来自 B1 噪声标定，仅作 KL/G 描述性参考，不是行为评分阈值或因果结论的置信界；未读取 C 留出预测，未运行 D1–D3。",
    ):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### 10. 产物与哈希（实测）")
    lines.append("")
    lines.append("产物目录：`supplement/behavior/`（未提交 Git）：")
    lines.append("")
    lines.append("| 文件 | SHA-256 |")
    lines.append("| --- | --- |")
    artifacts = status.get("artifacts") or {}
    for name in ("cases.jsonl", "manifest.json", "groups.jsonl", "paired.csv", "metrics.csv", "states.csv", "status.json"):
        lines.append(f"| `supplement/behavior/{name}` | `{artifacts.get(name, '')}` |")
    lines.append("")
    lines.append(
        f"- 本节追加前 `report.md`：{manifest['report_pre_append']['bytes']} 字节、"
        f"SHA-256 `{manifest['report_pre_append']['sha256']}`；追加保留全部历史前缀。"
    )
    lines.append(
        "- 程序内校验已通过；独立脚本复算与历史产物只读核对结果由交付记录及后续只追加的核验小节补充。"
    )
    lines.append("")
    return "\n".join(lines)


def append_behavior_report(
    run: Path,
    manifest: Mapping[str, Any],
    status: Mapping[str, Any],
    summary: Mapping[str, Any],
    state_summary: Mapping[str, Any],
    *,
    status_path: Optional[Path] = None,
) -> Dict[str, Any]:
    path = run / "report.md"
    _require(path.exists(), "追加报告时 report.md 不存在")
    old = path.read_bytes()
    old_sha = U.sha256_file(path)
    _require(
        old_sha == manifest["report_pre_append"]["sha256"],
        f"report.md 在冻结后发生变化：{old_sha} != {manifest['report_pre_append']['sha256']}",
    )
    old_text = old.decode("utf-8")
    _require(BEHAVIOR_REPORT_HEADING not in old_text, f"report.md 已存在目标章节标题：{BEHAVIOR_REPORT_HEADING}")
    if status_path is None:
        status_path = run / "supplement" / "behavior" / "status.json"
    _require(status_path.exists(), "追加报告时 status.json 不存在")
    status_for_report = dict(status)
    artifacts = dict(status.get("artifacts") or {})
    artifacts["status.json"] = U.sha256_file(status_path)
    status_for_report["artifacts"] = artifacts
    body = _format_behavior_report(run, manifest, status_for_report, summary, state_summary)
    sep = "\n" if old.endswith(b"\n") else "\n\n"
    addition = (sep + body.rstrip() + "\n").encode("utf-8")
    new = old + addition
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        draft = Path(tmp) / path.name
        draft.write_bytes(new)
        draft.chmod(path.stat().st_mode & 0o777)
        _require(draft.read_bytes() == new, "报告写入不完整")
        new_sha = U.sha256_file(draft)
        _require(path.read_bytes() == old, "生成报告期间历史内容发生变化")
        draft.replace(path)
    return {
        "path": "report.md",
        "old_sha256": old_sha,
        "new_sha256": new_sha,
        "old_bytes": len(old),
        "new_bytes": len(new),
        "old_lines": len(old_text.splitlines()),
        "new_lines": len(new.decode("utf-8").splitlines()),
        "heading": BEHAVIOR_REPORT_HEADING,
        "history_prefix_preserved": True,
    }


def run_behavior(run_dir: str, research_root: str, seed: int = BEHAVIOR_DEFAULT_SEED) -> int:
    """正式 Behavior 补充实验：冻结样本、冒烟/计时、48 例四组生成与状态采集、产物与报告。"""
    _require(int(seed) == 42, f"Behavior 正式实验固定 seed=42，实际 {seed}")
    started = time.perf_counter()
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    _require(run.is_dir(), f"运行目录不存在：{run}")
    out = run / "supplement" / "behavior"
    if out.exists() and any(out.iterdir()):
        existing = [n for n in BEHAVIOR_OUTPUT_FILES if (out / n).exists()]
        raise SupplementError(
            f"输出目录非空，拒绝覆盖/混写：{out} -> {existing or sorted(p.name for p in out.iterdir())}"
        )
    status_path = out / "status.json"
    progress = {
        "stage": "preflight",
        "version": BEHAVIOR_VERSION,
        "batch": BEHAVIOR_BATCH,
        "run_id": run.name,
        "seed": int(seed),
    }
    try:
        manifest, status, summary, state_summary = _measure_behavior(
            run, root, out, seed, started, progress
        )
    except Exception as exc:
        blocked = isinstance(exc, (SupplementBlockedError, FileNotFoundError)) or (
            progress["stage"] == "preflight" and isinstance(exc, Bm.PreflightError)
        )
        failure = "blocked" if blocked else "invalid"
        U.write_json(status_path, {
            **progress,
            "status": failure,
            "measurement_status": failure,
            "report_status": "not_started",
            "failures": [f"{type(exc).__name__}: {exc}"],
            "wall_seconds": time.perf_counter() - started,
            "written_utc": _utc_now(),
        })
        raise

    status["measurement_status"] = status["status"]
    if status["status"] != "pass":
        U.write_json(status_path, {**status, "report_status": "not_started"})
        print(f"BEHAVIOR_FAILURES: {status['failures']}", flush=True)
        return 1

    U.write_json(status_path, {**status, "status": "pending", "report_status": "pending"})
    status["report_status"] = "complete"
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            final = Path(tmp) / "status.json"
            U.write_json(final, status)
            info = append_behavior_report(
                run, manifest, status, summary, state_summary, status_path=final
            )
            final.replace(status_path)
    except Exception as exc:
        U.write_json(status_path, {
            **status,
            "status": "invalid",
            "stage": "report",
            "report_status": "failed",
            "failures": [f"{type(exc).__name__}: {exc}"],
            "written_utc": _utc_now(),
        })
        raise
    print(
        f"REPORT: appended heading={BEHAVIOR_REPORT_HEADING!r} old_sha256={info['old_sha256']} "
        f"new_sha256={info['new_sha256']} bytes={info['new_bytes']}",
        flush=True,
    )
    counts = status["counts"]
    print(
        f"BEHAVIOR: status=pass cases={counts['actual_cases']} groups={counts['actual_group_records']} "
        f"pairs={counts['actual_paired_rows']} states={counts['actual_state_records']} "
        f"wall_s={status['wall_seconds']:.3f}",
        flush=True,
    )
    return 0


def _measure_behavior(
    run: Path,
    root: Path,
    out: Path,
    seed: int,
    started: float,
    progress: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    pre = Bm.preflight_a(run, root)
    noise = Bm.validate_b1(run, root, pre)
    Bm.validate_b2(run, root, pre, noise)
    tau_kl = _finite(noise.get("tau_kl"), "noise.tau_kl")
    _require(tau_kl > 0.0, "tau_kl 必须为正")
    _require(int(seed) == int(pre["manifest"].get("seed", seed)), "seed 与 A manifest 不一致")
    _behavior_input_hashes(run)
    report_pre = _report_precheck(run, heading=BEHAVIOR_REPORT_HEADING)
    prior_info = load_prior_high_heads(run)
    scoring_examples = verify_behavior_scoring_examples()
    _require(
        scoring_examples["pass"],
        f"行为评分反例自检失败：{scoring_examples['mismatches'][:3]}",
    )

    cfg = ModelConfig.load(pre["config_path"])
    model, tok = R.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    progress["stage"] = "freeze"
    cases = build_behavior_cases(tok, seed=seed)
    cases_json = [to_behavior_json_ready(c) for c in cases]
    validate_behavior_cases_structure(cases_json)
    out.mkdir(parents=True, exist_ok=True)
    U.write_jsonl(out / "cases.jsonl", cases_json)
    cases_sha = U.sha256_file(out / "cases.jsonl")
    manifest = build_behavior_manifest(
        run, root, pre, noise, info, cases_sha, seed, report_pre, prior_info
    )
    U.write_json(out / "manifest.json", manifest)
    manifest_sha = U.sha256_file(out / "manifest.json")

    progress["stage"] = "smoke"
    smoke = run_behavior_smoke(model, tok, cases_json, rope, info)
    progress["smoke"] = smoke
    print(
        f"SMOKE: pass={smoke['pass']} short_s={smoke['short_case_seconds']:.6f} "
        f"long_s={smoke['long_case_seconds']:.6f} "
        f"estimated_full_s={smoke['estimated_full_seconds']:.3f}",
        flush=True,
    )
    _require(smoke["pass"], "行为代表样本冒烟检查失败")
    progress["stage"] = "budget"
    smoke_seconds = sum(float(r["elapsed_s"]) for r in smoke["cases"])
    budget = _read_behavior_budget(run, smoke["estimated_full_seconds"], smoke_seconds)
    progress["budget"] = budget
    print(
        f"BUDGET: remaining_hours={budget['remaining_hours']:.4f} "
        f"estimated_full_hours={budget['estimated_full_hours']:.4f} "
        f"fits={budget['fits_budget']}",
        flush=True,
    )
    if not budget["fits_budget"]:
        raise SupplementBlockedError(
            f"预算不足：剩余 {budget['remaining_hours']:.4f}h < "
            f"估计 {budget['estimated_full_hours']:.4f}h"
        )

    progress["stage"] = "measurement"
    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    state_rows: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    t_batch = time.perf_counter()
    for idx, json_case in enumerate(cases_json):
        outcome = _execute_behavior_case(model, tok, json_case, rope, info)
        grows, paired = _behavior_case_rows(json_case, outcome)
        srows = _behavior_state_rows(json_case, outcome)
        group_rows.extend(grows)
        paired_rows.append(paired)
        state_rows.extend(srows)
        case_corrections = outcome.get("diagnostic_corrections") or []
        if case_corrections:
            _require(isinstance(case_corrections, list),
                     f"{json_case['case_id']}: diagnostic_corrections 不是列表")
            for rec in case_corrections:
                _require(isinstance(rec, dict) and math.isfinite(float(rec.get("final", float("nan")))),
                         f"{json_case['case_id']}: 诊断修正记录非法")
                corrections.append({"case_id": json_case["case_id"], **rec})
        if (idx + 1) % 4 == 0 or idx == len(cases_json) - 1:
            print(f"CASE {idx + 1}/{len(cases_json)} {json_case['case_id']}", flush=True)
        del outcome
        if (idx + 1) % 8 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    batch_seconds = time.perf_counter() - t_batch

    validation = validate_behavior_measurements(
        cases_json, group_rows, paired_rows, state_rows, info=info
    )
    prior_sets = {
        kind: [(int(x["layer"]), int(x["head"])) for x in values]
        for kind, values in prior_info["sets"].items()
    }
    summary = build_behavior_metrics(paired_rows, tau_kl)
    state_summary = summarize_behavior_states(state_rows, cases_json, prior_sets)
    checks = {
        "a_preflight": True,
        "b1_validation": True,
        "b2_validation": True,
        "case_structure": True,
        "token_boundaries": True,
        "scoring_rules": bool(scoring_examples["pass"]),
        "measurement_validation": True,
        "state_validation": True,
        "prior_head_source": True,
        "all_finite": True,
        "no_holdout_access": True,
    }
    U.write_jsonl(out / "groups.jsonl", group_rows)
    U.write_csv(out / "paired.csv", paired_rows, BEHAVIOR_PAIRED_COLUMNS)
    U.write_csv(out / "metrics.csv", summary["metrics_rows"], BEHAVIOR_METRICS_COLUMNS)
    U.write_csv(out / "states.csv", state_rows, BEHAVIOR_STATE_COLUMNS)
    groups_sha = U.sha256_file(out / "groups.jsonl")
    paired_sha = U.sha256_file(out / "paired.csv")
    metrics_sha = U.sha256_file(out / "metrics.csv")
    states_sha = U.sha256_file(out / "states.csv")
    artifacts = {
        "cases.jsonl": cases_sha,
        "manifest.json": manifest_sha,
        "groups.jsonl": groups_sha,
        "paired.csv": paired_sha,
        "metrics.csv": metrics_sha,
        "states.csv": states_sha,
    }
    status_summary = {k: v for k, v in summary.items() if k != "metrics_rows"}
    status = {
        "status": "pass",
        "version": BEHAVIOR_VERSION,
        "batch": BEHAVIOR_BATCH,
        "run_id": run.name,
        "seed": int(seed),
        "counts": {
            "expected_tasks": BEHAVIOR_EXPECTED_TASKS,
            "actual_tasks": len({c["task_id"] for c in cases_json}),
            "expected_task_directions": BEHAVIOR_EXPECTED_TASK_DIRECTIONS,
            "actual_task_directions": len({(c["task_id"], c["direction"]) for c in cases_json}),
            "expected_pairs": BEHAVIOR_EXPECTED_PAIRS,
            "actual_pairs": len({c["pair_id"] for c in cases_json}),
            "expected_cases": BEHAVIOR_EXPECTED_CASES,
            "actual_cases": len(cases_json),
            "expected_group_records": BEHAVIOR_EXPECTED_GROUP_RECORDS,
            "actual_group_records": len(group_rows),
            "expected_paired_rows": BEHAVIOR_EXPECTED_PAIRED_ROWS,
            "actual_paired_rows": len(paired_rows),
            "expected_state_records": BEHAVIOR_EXPECTED_STATE_RECORDS,
            "actual_state_records": len(state_rows),
            "gdn_per_case": BEHAVIOR_GDN_HEADS_PER_CASE,
            "conv_per_case": BEHAVIOR_CONV_RECORDS_PER_CASE,
        },
        "tau_kl_frozen": tau_kl,
        "tau_kl_note": manifest["tau_kl_note"],
        "a_run": pre["a_ref"],
        "b1": {
            "run_id": run.name,
            "noise_sha256": manifest["inputs"]["b/smoke/noise.json"],
        },
        "b2": {
            "run_id": run.name,
            "status_sha256": manifest["inputs"]["b/matrix/status.json"],
        },
        "inputs": manifest["inputs"],
        "hashes": {
            "cases_sha256": cases_sha,
            "manifest_sha256": manifest_sha,
            "groups_sha256": groups_sha,
            "paired_sha256": paired_sha,
            "metrics_sha256": metrics_sha,
            "states_sha256": states_sha,
        },
        "artifacts": artifacts,
        "source_sha256": manifest["source_sha256"],
        "checks": checks,
        "scoring_examples": scoring_examples,
        "diagnostic_corrections": list(corrections),
        "diagnostic_corrections_count": len(corrections),
        "validation": validation,
        "prior_high_heads": prior_info,
        "smoke": {
            "cases": smoke["cases"],
            "pass": bool(smoke["pass"]),
            "short_case_seconds": smoke["short_case_seconds"],
            "long_case_seconds": smoke["long_case_seconds"],
            "estimated_full_seconds": smoke["estimated_full_seconds"],
            "estimated_short_cases": smoke["estimated_short_cases"],
            "estimated_long_cases": smoke["estimated_long_cases"],
        },
        "budget": budget,
        "summary": status_summary,
        "state_summary": state_summary,
        "report_pre_append": manifest["report_pre_append"],
        "failures": [],
        "pending_independent_acceptance": True,
        "batch_seconds": batch_seconds,
        "wall_seconds": time.perf_counter() - started,
        "written_utc": _utc_now(),
    }
    return manifest, status, summary, state_summary
