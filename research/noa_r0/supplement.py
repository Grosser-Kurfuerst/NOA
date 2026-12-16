"""R0 补充实验一：旧事实距离与删除长度（docs/r0/supplement.md 第 2 节）。

只取 B2 RETRACT，固定 11 个 (task_id, P 长度) 配对组和五格设计：
前四格为 2×2（Δ=256/1024 × dist=32/192），第五格精确重放原 B2 长距端点，
只用于端点复核，不参与前四格的正交统计与交互效应。
"""
from __future__ import annotations

import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from splitprefill.config import ModelConfig

from . import cases as Bcases
from . import diagnostics as Diag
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


def _report_precheck(run: Path) -> Dict[str, Any]:
    path = run / "report.md"
    if not path.is_file():
        raise SupplementBlockedError("缺少 report.md")
    data = path.read_bytes()
    _require(bool(data.strip()), "report.md 为空")
    old_text = data.decode("utf-8")
    _require(REPORT_HEADING not in old_text, f"report.md 已存在本批章节标题：{REPORT_HEADING}")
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
