"""R0-C 与后续行为约束实验共用的四组完整答案生成路径。

复用既有底层原语（prefill / snapshot / drop_kv_with_stats / group_channels /
restore / probe / head_state_stats），但不像 measure.execute_case 那样在问题
探测后释放缓存：
- 原始历史 P+X+S 与编辑后历史 P+S 各整段预填充一次；
- 四组（A/B/C/D）各自 restore 独立缓存，问题 Q 统一 tokenwise 输入；
- 保存本组首步 FP32 logits 后，直接从该组缓存继续贪心生成（首个新 Token
  直接使用已记录 logits 的 argmax，后续每步只追加刚生成的 Token）；
- 遇 EOS 或达到 max_new_tokens 停止，记录生成文本、停止原因与实际 Token 数；
- 四组就绪后用同一时点 logits 计算原 KL、Top-1、I 与两个加性 KL，
  不重复预填充，不落盘完整 logits。

组别定义与 R0-B 一致：
    A = KV_exact + Rec_exact    B = KV_drop + Rec_exact
    C = KV_exact + Rec_old      D = KV_drop + Rec_old
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from splitprefill.config import ModelConfig

from . import diagnostics as Diag
from . import edit as Bedit
from . import measure as Bm
from . import runtime as R
from . import util as U

GROUPS = ("A", "B", "C", "D")
DEFAULT_MAX_NEW_TOKENS = 32
STOP_REASONS = ("eos", "max_new_tokens")


def eos_token_ids(tokenizer, model=None) -> set:
    """收集分词器与模型生成配置中的全部 EOS Token ID。"""
    ids: set = set()
    for obj in (tokenizer, getattr(model, "generation_config", None)):
        if obj is None:
            continue
        value = getattr(obj, "eos_token_id", None)
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            ids.update(int(x) for x in value if x is not None)
        else:
            ids.add(int(value))
    if not ids:
        raise RuntimeError("无法确定 EOS Token ID")
    return ids


@torch.inference_mode()
def _generate_from_cache(
    model,
    tokenizer,
    cache,
    q_end: int,
    first_logits: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_ids: set,
) -> Dict[str, Any]:
    """从问题末尾缓存继续贪心生成，首个 Token 直接取自已记录的首步 logits。"""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens 必须 >= 1：{max_new_tokens}")
    if R.kv_length(cache) != q_end:
        raise RuntimeError(f"生成前 KV 长度 {R.kv_length(cache)} != 问题末尾 {q_end}")
    if first_logits.ndim != 1 or not torch.isfinite(first_logits).all():
        raise RuntimeError("首步 logits 形状或数值不合法")

    device = R.model_device(model)
    current_logits = first_logits
    generated_ids: List[int] = []
    kv_checkpoints: List[int] = []
    stop_reason: Optional[str] = None
    kv_len = R.kv_length(cache)
    for step in range(max_new_tokens):
        tok = U.top1_token(current_logits)
        if step == 0:
            preferred = U.top1_token(first_logits)
            if tok != preferred:
                raise RuntimeError(f"首个生成 Token {tok} 与首步 argmax {preferred} 不一致")
            if tok < 0 or tok >= int(first_logits.numel()):
                raise RuntimeError(f"生成 Token 超出词表范围：{tok}")
        generated_ids.append(int(tok))
        kv_checkpoints.append(int(kv_len))
        if tok in eos_ids:
            stop_reason = "eos"
            break
        if step == max_new_tokens - 1:
            stop_reason = "max_new_tokens"
            break
        # 后续每步只追加刚生成的 Token（显式逻辑位置，tokenwise 路径）
        token_ids = torch.tensor([tok], dtype=torch.long, device=device)
        before = R.kv_length(cache)
        next_logits, cache = R.continue_tokens(model, cache, token_ids, block_size=1)
        if R.kv_length(cache) != before + 1:
            raise RuntimeError(f"生成续写后 KV 长度 {R.kv_length(cache)} != {before + 1}")
        if not torch.isfinite(next_logits).all():
            raise RuntimeError(f"第 {step + 1} 步生成 logits 含非有限值")
        current_logits = next_logits
        kv_len = R.kv_length(cache)
    if stop_reason not in STOP_REASONS:
        raise RuntimeError(f"未记录停止原因：{stop_reason!r}")

    eos_hit = bool(generated_ids and generated_ids[-1] in eos_ids)
    answer_ids = generated_ids[:-1] if eos_hit else list(generated_ids)
    text = tokenizer.decode(answer_ids, skip_special_tokens=False) if answer_ids else ""
    if not isinstance(text, str):
        raise RuntimeError("生成文本解码失败")
    return {
        "first_token_id": int(generated_ids[0]),
        "generated_ids": [int(t) for t in generated_ids],
        "answer_token_ids": [int(t) for t in answer_ids],
        "generated_tokens": len(generated_ids),
        "answer_tokens": len(answer_ids),
        "eos_hit": eos_hit,
        "stop_reason": stop_reason,
        "text": text,
        "kv_length_after": int(R.kv_length(cache)),
        "kv_checkpoints": kv_checkpoints,
    }


@torch.inference_mode()
def generate_case(
    model,
    tokenizer,
    case: Dict[str, Any],
    rope: R.RopeSpec,
    info: Dict[str, Any],
    *,
    order: Sequence[str] = GROUPS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    want_state_stats: bool = False,
    check_snapshot_immutability: bool = True,
) -> Dict[str, Any]:
    """执行一例的四组独立恢复、问题探测与完整贪心生成。"""
    if sorted(order) != sorted(GROUPS):
        raise ValueError(f"order 必须恰好包含 A/B/C/D：{order}")
    case_id = case["case_id"]
    P, X, S, Q = case["prefix_ids"], case["removed_ids"], case["suffix_ids"], case["query_ids"]
    for name, tensor in (("P", P), ("X", X), ("S", S), ("Q", Q)):
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
            raise ValueError(f"{case_id}: {name} 必须是一维 Token 张量")
    delta = int(X.numel())
    d = int(S.numel())
    expected_start = int(P.numel()) + d
    if int(Q.numel()) < 1:
        raise ValueError(f"{case_id}: 问题 Q 为空")

    timings: Dict[str, float] = {}
    old_ids = torch.cat([P, X, S])
    edited_ids = torch.cat([P, S])

    t0 = time.perf_counter()
    old_live = R.prefill(model, old_ids)
    timings["prefill_old_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    old = R.snapshot(old_live)
    timings["snapshot_old_s"] = time.perf_counter() - t0
    del old_live

    t0 = time.perf_counter()
    exact_live = R.prefill(model, edited_ids)
    timings["prefill_edited_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    exact = R.snapshot(exact_live)
    timings["snapshot_edited_s"] = time.perf_counter() - t0
    del exact_live

    old_ref = Bm.clone_snapshot(old) if check_snapshot_immutability else None
    exact_ref = Bm.clone_snapshot(exact) if check_snapshot_immutability else None

    t0 = time.perf_counter()
    drop, drop_stats = Bedit.drop_kv_with_stats(
        old,
        int(P.numel()),
        int(P.numel()) + delta,
        rope=rope,
        expected_layers=info["attention_layers"],
    )
    timings["drop_s"] = time.perf_counter() - t0
    if int(drop_stats["target_len"]) != expected_start:
        raise RuntimeError(f"{case_id}: drop 后 KV 长度 {drop_stats['target_len']} != {expected_start}")

    stats_rows = Bm.head_state_stats(old, exact, info) if want_state_stats else None

    eos_ids = eos_token_ids(tokenizer, model)
    first_logits: Dict[str, torch.Tensor] = {}
    group_obs: Dict[str, Dict[str, Any]] = {}
    restore_s: Dict[str, float] = {}
    probe_s: Dict[str, float] = {}
    generate_s: Dict[str, float] = {}
    question_starts: Dict[str, int] = {}
    q_len = int(Q.numel())

    for group in order:
        kv_src, rec_src = Bm.group_channels(group, old, drop, exact)
        t0 = time.perf_counter()
        live = R.restore(model, kv_src, rec_src)
        restore_s[group] = time.perf_counter() - t0
        q_start = R.kv_length(live)
        if q_start != expected_start:
            raise RuntimeError(f"{case_id} 组 {group}: 问题起始位置 {q_start} != {expected_start}")
        question_starts[group] = int(q_start)

        t0 = time.perf_counter()
        logits, after = R.probe(model, live, Q, "tokenwise")
        probe_s[group] = time.perf_counter() - t0
        q_end = expected_start + q_len
        if R.kv_length(after) != q_end:
            raise RuntimeError(
                f"{case_id} 组 {group}: 问题续写后 KV 长度 {R.kv_length(after)} != {q_end}"
            )
        if logits.ndim != 1 or not torch.isfinite(logits).all():
            raise RuntimeError(f"{case_id} 组 {group}: 首步 logits 含非有限值或形状不合法")
        first_logits[group] = logits.detach().float().clone()

        t0 = time.perf_counter()
        gen = _generate_from_cache(
            model,
            tokenizer,
            after,
            q_end,
            first_logits[group],
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
        )
        generate_s[group] = time.perf_counter() - t0
        gen["question_start_position"] = int(q_start)
        gen["restore_s"] = restore_s[group]
        gen["probe_s"] = probe_s[group]
        gen["generate_s"] = generate_s[group]
        gen["elapsed_s"] = restore_s[group] + probe_s[group] + generate_s[group]
        group_obs[group] = gen
        # 立即释放本组缓存，避免组间共享或污染
        del live, after

    if check_snapshot_immutability:
        ok_old, reason_old = Bm.snapshots_equal(old, old_ref)
        ok_exact, reason_exact = Bm.snapshots_equal(exact, exact_ref)
        if not (ok_old and ok_exact):
            raise RuntimeError(f"{case_id}: 源快照被修改（old={reason_old}, exact={reason_exact}）")
        del old_ref, exact_ref

    ref_logits = first_logits["A"]
    kl = {g: U.kl_divergence(ref_logits, first_logits[g]) for g in GROUPS}
    top1 = {g: U.top1_mismatch(ref_logits, first_logits[g]) for g in GROUPS}
    preferred = {g: U.top1_token(first_logits[g]) for g in GROUPS}
    if kl["A"] != 0.0 or top1["A"] != 0:
        raise RuntimeError(f"{case_id}: A 组自参照 KL/Top-1 非零")

    diag_corrections: List[Dict[str, Any]] = []
    diag = Diag.additive_diagnostics(
        first_logits["A"],
        first_logits["B"],
        first_logits["C"],
        first_logits["D"],
        corrections=diag_corrections,
    )
    extra = Diag.diagnostic_extra(kl, diag)
    # 记录的首个生成 Token 必须与首步 argmax 一致
    for g in GROUPS:
        if group_obs[g]["first_token_id"] != preferred[g]:
            raise RuntimeError(f"{case_id} 组 {g}: 生成首 Token 与首选 Token 不一致")
        if group_obs[g]["question_start_position"] != expected_start:
            raise RuntimeError(f"{case_id} 组 {g}: 生成记录的问题起点不一致")

    total_s = (
        timings["prefill_old_s"]
        + timings["snapshot_old_s"]
        + timings["prefill_edited_s"]
        + timings["snapshot_edited_s"]
        + timings["drop_s"]
        + sum(restore_s.values())
        + sum(probe_s.values())
        + sum(generate_s.values())
    )
    # 完整 logits 只在内存中保留到诊断完成，不返回、不落盘
    del first_logits

    return {
        "case_id": case_id,
        "question_start": expected_start,
        "kl": kl,
        "top1": top1,
        "preferred": preferred,
        "diagnostics": {k: float(extra[k]) for k in Diag.DIAGNOSTIC_COLUMNS},
        "diagnostic_corrections": diag_corrections,
        "groups": group_obs,
        "restore_s": restore_s,
        "probe_s": probe_s,
        "generate_s": generate_s,
        "question_starts": question_starts,
        "timings": timings,
        "total_s": total_s,
        "drop_stats": drop_stats,
        "state_stats": stats_rows,
        "max_new_tokens": int(max_new_tokens),
    }


# --------------------------------------------------------------------------- 真实模型自检
def _pair_diff(a: Dict[str, float], b: Dict[str, float], keys: Sequence[str]) -> Dict[str, float]:
    return {k: abs(float(a[k]) - float(b[k])) for k in keys}


def _case_from_json(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    for key in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
        out[key] = torch.tensor(row[key], dtype=torch.long)
    return out


def run_selfcheck(
    run_dir: str,
    research_root: str,
    *,
    seed: int = 42,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> int:
    """C 阶段进入候选准备前的真实模型自检（只读 B1，不重写 B1 产物）。

    覆盖：空删除、相同输入重复恢复、B1 的 EVICT 与 RETRACT 各至少一例与
    execute_case 的首步 KL / Top-1 / 问题起点对照、四组顺序交换、首 Token 一致，
    并记录两个加性 KL 的实际观测值。
    """
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    out_dir = run / "c"
    out_path = out_dir / "selfcheck.json"
    if out_path.exists():
        raise Bm.PreflightError(f"自检结果已存在，拒绝覆盖：{out_path}")
    pre = Bm.preflight_a(run, root)
    noise = Bm.validate_b1(run, root, pre)
    model, tok = R.load(pre["config_path"])
    cfg = ModelConfig.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    smoke_dir = run / "b" / "smoke"
    smoke_cases = U.read_jsonl(smoke_dir / "cases.jsonl")
    stored_paired = {r["case_id"]: r for r in Bm._read_csv_dicts(smoke_dir / "paired.csv")}
    stored_groups: Dict[Any, Dict[str, Any]] = {}
    for row in U.read_jsonl(smoke_dir / "groups.jsonl"):
        stored_groups[(row["case_id"], row["group"])] = row
    by_kind: Dict[str, Dict[str, Any]] = {}
    for row in smoke_cases:
        by_kind.setdefault(row["kind"], row)
    if "EVICT" not in by_kind or "RETRACT" not in by_kind:
        raise Bm.PreflightError("B1 冒烟样本缺少 EVICT 或 RETRACT")
    selected = [by_kind["EVICT"], by_kind["RETRACT"]]

    report: Dict[str, Any] = {
        "status": "invalid",
        "run_id": run.name,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "tau_kl_frozen": float(noise["tau_kl"]),
        "note": "本文件为 C 阶段真实模型交叉自检；只读 B1，不修改或重写 B1 产物。",
        "samples": [],
        "empty_deletion": None,
        "repeat_restore": None,
        "order_swap": None,
        "failures": [],
    }
    failures: List[str] = report["failures"]

    # 1) B1 样本：generate_case vs execute_case / 已保存 B1 记录
    cached_generate: Dict[str, Dict[str, Any]] = {}
    for json_row in selected:
        case = _case_from_json(json_row)
        cid = case["case_id"]
        old_out = Bm.execute_case(model, case, rope, info)
        new_out = generate_case(
            model, tok, case, rope, info, max_new_tokens=max_new_tokens, want_state_stats=False
        )
        cached_generate[cid] = new_out
        kl_diff = _pair_diff(new_out["kl"], old_out["kl"], GROUPS)
        top1_equal = all(new_out["top1"][g] == old_out["top1"][g] for g in GROUPS)
        pref_equal = all(new_out["preferred"][g] == old_out["preferred"][g] for g in GROUPS)
        qstart_equal = all(
            new_out["question_starts"][g] == old_out["question_starts"][g] for g in GROUPS
        ) and new_out["question_start"] == old_out["question_start"]
        stored = stored_paired.get(cid)
        stored_kl_diff = None
        stored_top1_equal = None
        stored_pref_equal = None
        stored_qstart_equal = None
        if stored is not None:
            stored_kl_diff = {
                g: abs(new_out["kl"][g] - float(stored[f"kl_{g}"])) for g in GROUPS
            }
            stored_top1_equal = all(
                new_out["top1"][g] == int(stored[f"top1_{g}"]) for g in GROUPS
            )
            stored_pref_equal = all(
                new_out["preferred"][g] == int(stored[f"preferred_token_{g}"]) for g in GROUPS
            )
            stored_qstart_equal = all(
                new_out["groups"][g]["question_start_position"]
                == int(stored_groups[(cid, g)]["question_start_position"])
                for g in GROUPS
            )
        first_token_ok = all(
            new_out["groups"][g]["first_token_id"] == new_out["preferred"][g] for g in GROUPS
        )
        row = {
            "case_id": cid,
            "task_id": case["task_id"],
            "kind": case["kind"],
            "delta": int(case["delta"]),
            "d": int(case["d"]),
            "question_start": int(new_out["question_start"]),
            "kl_generate": {g: float(new_out["kl"][g]) for g in GROUPS},
            "kl_execute": {g: float(old_out["kl"][g]) for g in GROUPS},
            "kl_abs_diff_generate_vs_execute": kl_diff,
            "kl_max_abs_diff_generate_vs_execute": max(kl_diff.values()),
            "top1_equal_generate_vs_execute": bool(top1_equal),
            "preferred_equal_generate_vs_execute": bool(pref_equal),
            "question_start_equal_generate_vs_execute": bool(qstart_equal),
            "top1_generate": {g: int(new_out["top1"][g]) for g in GROUPS},
            "preferred_generate": {g: int(new_out["preferred"][g]) for g in GROUPS},
            "first_token_equals_preferred": bool(first_token_ok),
            "stored_kl_max_abs_diff": None if stored_kl_diff is None else max(stored_kl_diff.values()),
            "stored_top1_equal": stored_top1_equal,
            "stored_preferred_equal": stored_pref_equal,
            "stored_question_start_equal": stored_qstart_equal,
            "diagnostics": dict(new_out["diagnostics"]),
            "generated": {
                g: {
                    "first_token_id": int(new_out["groups"][g]["first_token_id"]),
                    "text": new_out["groups"][g]["text"],
                    "stop_reason": new_out["groups"][g]["stop_reason"],
                    "generated_tokens": int(new_out["groups"][g]["generated_tokens"]),
                    "generated_ids": list(new_out["groups"][g]["generated_ids"]),
                }
                for g in GROUPS
            },
        }
        report["samples"].append(row)
        if row["kl_max_abs_diff_generate_vs_execute"] > 1e-9:
            failures.append(f"{cid}: generate/execute 首步 KL 最大差超过 1e-9")
        if not top1_equal:
            failures.append(f"{cid}: generate/execute Top-1 不一致")
        if not pref_equal:
            failures.append(f"{cid}: generate/execute 首选 Token 不一致")
        if not qstart_equal:
            failures.append(f"{cid}: generate/execute 问题起点不一致")
        if not first_token_ok:
            failures.append(f"{cid}: 生成首 Token 与首选 Token 不一致")
        if stored is not None and row["stored_kl_max_abs_diff"] != 0.0:
            failures.append(f"{cid}: 与已保存 B1 KL 不一致（max={row['stored_kl_max_abs_diff']}）")
        if stored is not None and not (stored_top1_equal and stored_pref_equal and stored_qstart_equal):
            failures.append(f"{cid}: 与已保存 B1 Top-1/首选/问题起点不一致")

    # 2) 四组顺序交换（两个 B1 样本）
    swaps = []
    for json_row in selected:
        case = _case_from_json(json_row)
        cid = case["case_id"]
        base = cached_generate[cid]
        swapped = generate_case(
            model, tok, case, rope, info, order=("D", "C", "B", "A"), max_new_tokens=max_new_tokens
        )
        kl_diff = _pair_diff(base["kl"], swapped["kl"], GROUPS)
        diag_diff = _pair_diff(base["diagnostics"], swapped["diagnostics"], Diag.DIAGNOSTIC_COLUMNS)
        texts_equal = all(base["groups"][g]["text"] == swapped["groups"][g]["text"] for g in GROUPS)
        ids_equal = all(
            base["groups"][g]["generated_ids"] == swapped["groups"][g]["generated_ids"] for g in GROUPS
        )
        top1_equal = all(base["top1"][g] == swapped["top1"][g] for g in GROUPS)
        swaps.append(
            {
                "case_id": cid,
                "order": ["D", "C", "B", "A"],
                "kl_max_abs_diff": max(kl_diff.values()),
                "diagnostics_max_abs_diff": max(diag_diff.values()),
                "top1_equal": bool(top1_equal),
                "texts_equal": bool(texts_equal),
                "generated_ids_equal": bool(ids_equal),
            }
        )
        if max(kl_diff.values()) > 1e-12:
            failures.append(f"{cid}: 交换组顺序后 KL 变化 {max(kl_diff.values())}")
        if not (top1_equal and texts_equal and ids_equal):
            failures.append(f"{cid}: 交换组顺序后 Top-1/生成文本不一致")
    report["order_swap"] = swaps

    # 3) 相同输入重复恢复
    repeat_rows = []
    for json_row in selected:
        case = _case_from_json(json_row)
        cid = case["case_id"]
        base = cached_generate[cid]
        again = generate_case(model, tok, case, rope, info, max_new_tokens=max_new_tokens)
        kl_diff = _pair_diff(base["kl"], again["kl"], GROUPS)
        diag_diff = _pair_diff(base["diagnostics"], again["diagnostics"], Diag.DIAGNOSTIC_COLUMNS)
        same_gen = all(
            base["groups"][g]["generated_ids"] == again["groups"][g]["generated_ids"] for g in GROUPS
        )
        repeat_rows.append(
            {
                "case_id": cid,
                "kl_max_abs_diff": max(kl_diff.values()),
                "diagnostics_max_abs_diff": max(diag_diff.values()),
                "generated_ids_equal": bool(same_gen),
            }
        )
        if max(kl_diff.values()) > 1e-12 or not same_gen:
            failures.append(f"{cid}: 重复恢复结果不一致")
    report["repeat_restore"] = repeat_rows

    # 4) 空删除：从同一 B1 样本去掉 X（Δ=0）
    base_row = selected[0]
    P = torch.tensor(base_row["prefix_ids"], dtype=torch.long)
    S = torch.tensor(base_row["suffix_ids"], dtype=torch.long)
    Q = torch.tensor(base_row["query_ids"], dtype=torch.long)
    empty_case = {
        "case_id": "selfcheck-empty-deletion",
        "task_id": base_row["task_id"],
        "kind": "EVICT",
        "prefix_ids": P,
        "removed_ids": torch.empty(0, dtype=torch.long),
        "suffix_ids": S,
        "query_ids": Q,
        "gold": base_row["gold"],
        "stale": None,
        "source": base_row.get("source", {}),
    }
    empty_out = generate_case(model, tok, empty_case, rope, info, max_new_tokens=max_new_tokens)
    empty_row = {
        "case_id": empty_case["case_id"],
        "kl": {g: float(empty_out["kl"][g]) for g in GROUPS},
        "top1": {g: int(empty_out["top1"][g]) for g in GROUPS},
        "preferred": {g: int(empty_out["preferred"][g]) for g in GROUPS},
        "diagnostics": dict(empty_out["diagnostics"]),
        "texts": {g: empty_out["groups"][g]["text"] for g in GROUPS},
        "generated_ids": {g: list(empty_out["groups"][g]["generated_ids"]) for g in GROUPS},
        "drop_stats": dict(empty_out["drop_stats"]),
    }
    report["empty_deletion"] = empty_row
    if any(empty_out["kl"][g] != 0.0 for g in GROUPS) or any(empty_out["top1"][g] != 0 for g in GROUPS):
        failures.append("空删除四组 KL/Top-1 不一致")
    if not all(empty_row["diagnostics"][k] == 0.0 for k in Diag.DIAGNOSTIC_COLUMNS):
        failures.append("空删除加性诊断非零")
    if len({tuple(v) for v in empty_row["generated_ids"].values()}) != 1:
        failures.append("空删除四组生成 Token 不一致")
    if not (empty_row["drop_stats"]["delta"] == 0 and empty_row["drop_stats"]["rotated"] is False):
        failures.append("空删除仍执行了旋转或 Δ 非零")

    report["status"] = "pass" if not failures else "invalid"
    report["diagnostics_observed"] = {
        "empty_deletion": empty_row["diagnostics"],
        "b1_samples": {r["case_id"]: r["diagnostics"] for r in report["samples"]},
        "note": "τKL 仅作旧 KL 指标描述性参考，不是这两个新指标的显著性阈值。",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    U.write_json(out_path, report)
    print(
        f"SELFCHECK: status={report['status']} samples={len(report['samples'])} "
        f"failures={len(failures)} out={out_path}"
    )
    if failures:
        for msg in failures:
            print(f"FAIL: {msg}")
        return 1
    return 0

