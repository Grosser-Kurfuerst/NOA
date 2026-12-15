"""R0-A 上游复现核对、NOA 带 KV 自检、快照隔离、计时与机时预算。

命令入口：`python -m noa_r0 check --config configs/4b.yaml --run "$RUN" --seed 42`
输出：`a/manifest.json`、`a/checks.json`、`a/timing.csv`、`a/status.json` 与
`$RUN/report.md` 的 A 节。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from splitprefill import datasets as sp_datasets
from splitprefill import model as sp_model
from splitprefill.cache import CacheSnapshot

from . import runtime as R
from . import util as U

RECOVERY_TOL = 1e-4
PERTURB_MIN = 1e-3
PERTURB_FACTOR = 10.0
N_SELFCHECK = 3
CHUNK_CANDIDATES = (64, 256, 1024)
TIMING_LENGTHS = (256, 1024, 1088, 1280, 2048, 4096, 4864)
TIMING_REPEATS = 3
UPSTREAM_TASKS = ("kv_retrieve", "list_index", "language")
UPSTREAM_N = 3
UPSTREAM_MODES = ("full", "kv_only", "rec_only")
UPSTREAM_SWAP_CONDITIONS = ("AA_control", "BB_control", "KV_A__REC_B", "KV_B__REC_A")
UPSTREAM_EXAMPLE_IDS = frozenset(str(i) for i in range(UPSTREAM_N))
# 机时预算假设（写入 status.json，供独立复核）
BUDGET_ASSUMPTIONS = {
    "available_hours": 40.0,
    "reserved_hours": {"smoke_b1": 2.0, "real_trajectories_c": 12.0},
    "note": "可用机时为扣除预留后的 R0 剩余 GPU 时间假设；B1 实测后会重新估算。",
}
OUTPUT_FILES = ("manifest.json", "checks.json", "timing.csv", "status.json")


class CheckFailure(RuntimeError):
    pass


# --------------------------------------------------------------------------- 公共工具
def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hashes_for(checks: Dict[str, Any]) -> Dict[str, str]:
    """对 checks.json 中体积较大的逐例数据做一次摘要，便于手工核对。"""
    blob = json.dumps(checks, ensure_ascii=False, sort_keys=True)
    return {"checks_sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


def existing_conflicts(a_dir: Path) -> List[str]:
    return [name for name in OUTPUT_FILES if (a_dir / name).exists()]


def _refuse_existing(a_dir: Path) -> None:
    existing = existing_conflicts(a_dir)
    if existing:
        raise CheckFailure(f"输出目录已有同名结果，拒绝混写：{existing}（请另建运行目录）")


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check_upstream_combinations(
    rows: Sequence[Dict[str, str]],
    key_fields: Tuple[str, str],
    expected_second: Sequence[str],
    expected_count: int,
    label: str,
) -> None:
    """核对完整组合：样本 ID × 模式/条件，缺失或重复均拒绝。"""
    first, second = key_fields
    combos = [(str(row.get(first)), str(row.get(second))) for row in rows]
    if len(combos) != len(set(combos)):
        raise CheckFailure(f"{label} 存在重复组合（要求唯一）")
    if len(rows) != expected_count:
        raise CheckFailure(f"{label} 记录数 {len(rows)} != 期望 {expected_count}")
    if {a for a, _ in combos} != set(UPSTREAM_EXAMPLE_IDS):
        raise CheckFailure(f"{label} 样本 ID 集合不符：{sorted({a for a, _ in combos})}")
    if {b for _, b in combos} != set(expected_second):
        raise CheckFailure(f"{label} 组合键集合不符：{sorted({b for _, b in combos})}")
    expected_pairs = {(a, b) for a in UPSTREAM_EXAMPLE_IDS for b in expected_second}
    if set(combos) != expected_pairs:
        missing = sorted(expected_pairs - set(combos))
        raise CheckFailure(f"{label} 缺少组合：{missing}")


def read_upstream_outputs(a_dir: Path, cfg_name: str) -> Dict[str, Any]:
    """核对上游 verify / battery / stateswap 产物（完整组合与样本数）。"""
    base = a_dir / cfg_name
    verify_path = base / "verify.csv"
    if not verify_path.exists():
        raise CheckFailure(f"缺少上游 verify 输出：{verify_path}")
    verify_rows = _read_csv_rows(verify_path)
    feeds = [str(row.get("feed")) for row in verify_rows]
    if len(verify_rows) != len(R.FEEDS) or set(feeds) != set(R.FEEDS):
        raise CheckFailure(f"verify.csv 必须恰好包含 feed {sorted(R.FEEDS)}，实际 {feeds}")
    for row in verify_rows:
        try:
            float(row["max_abs_logit_delta"])
        except (KeyError, TypeError, ValueError):
            raise CheckFailure(f"verify.csv 行无法解析 max_abs_logit_delta：{row}")
        if str(row.get("state_applied", "")).strip().lower() not in ("true", "false", "0", "1"):
            raise CheckFailure(f"verify.csv 行无法解析 state_applied：{row}")

    tasks: Dict[str, Any] = {}
    for task in UPSTREAM_TASKS:
        summary_path = base / task / "summary.csv"
        aggregate_path = base / task / "aggregate.csv"
        if not summary_path.exists() or not aggregate_path.exists():
            raise CheckFailure(f"缺少上游 battery 输出：{task}")
        summary = _read_csv_rows(summary_path)
        aggregate = _read_csv_rows(aggregate_path)
        _check_upstream_combinations(
            summary,
            ("example_id", "mode"),
            UPSTREAM_MODES,
            UPSTREAM_N * len(UPSTREAM_MODES),
            f"battery[{task}] summary.csv",
        )
        if len(aggregate) != len(UPSTREAM_MODES) or {row.get("mode") for row in aggregate} != set(UPSTREAM_MODES):
            raise CheckFailure(f"battery[{task}] aggregate.csv 模式不完整：{aggregate}")
        tasks[task] = {
            "examples": UPSTREAM_N,
            "records": len(summary),
            "modes": len(UPSTREAM_MODES),
            "aggregate": aggregate,
        }

    swap_summary_path = base / "stateswap" / "summary.csv"
    swap_aggregate_path = base / "stateswap" / "aggregate.csv"
    if not swap_summary_path.exists() or not swap_aggregate_path.exists():
        raise CheckFailure("缺少上游 stateswap 输出")
    swap_summary = _read_csv_rows(swap_summary_path)
    swap_aggregate = _read_csv_rows(swap_aggregate_path)
    _check_upstream_combinations(
        swap_summary,
        ("example_id", "condition"),
        UPSTREAM_SWAP_CONDITIONS,
        UPSTREAM_N * len(UPSTREAM_SWAP_CONDITIONS),
        "stateswap summary.csv",
    )
    if len(swap_aggregate) != len(UPSTREAM_SWAP_CONDITIONS) or {
        row.get("condition") for row in swap_aggregate
    } != set(UPSTREAM_SWAP_CONDITIONS):
        raise CheckFailure(f"stateswap aggregate.csv 条件不完整：{swap_aggregate}")

    return {
        "verify": verify_rows,
        "battery": tasks,
        "stateswap": {
            "examples": UPSTREAM_N,
            "records": len(swap_summary),
            "conditions": len(UPSTREAM_SWAP_CONDITIONS),
            "aggregate": swap_aggregate,
        },
    }


# --------------------------------------------------------------------------- 带 KV 自检
def _snapshot_tensor_pairs(snap: CacheSnapshot, layer: int) -> List[Tuple[str, torch.Tensor]]:
    pairs: List[Tuple[str, torch.Tensor]] = []
    if layer in snap.kv:
        pairs.append(("keys", snap.kv[layer]["keys"]))
        pairs.append(("values", snap.kv[layer]["values"]))
    if layer in snap.rec:
        pairs.append(("recurrent_states", snap.rec[layer]["recurrent_states"]))
        pairs.append(("conv_states", snap.rec[layer]["conv_states"]))
    return pairs


@torch.inference_mode()
def _snapshot_equal(a: CacheSnapshot, b: CacheSnapshot) -> Tuple[bool, Optional[str]]:
    if set(a.kv) != set(b.kv) or set(a.rec) != set(b.rec):
        return False, "快照层集合不一致"
    for layer in a.kv:
        for name, ta in _snapshot_tensor_pairs(a, layer):
            tb = dict(_snapshot_tensor_pairs(b, layer))[name]
            if ta.shape != tb.shape or not torch.equal(ta, tb):
                return False, f"layer {layer} {name} 内容变化"
    for layer in a.rec:
        for name, ta in _snapshot_tensor_pairs(a, layer):
            tb = dict(_snapshot_tensor_pairs(b, layer))[name]
            if ta is None and tb is None:
                continue
            if ta is None or tb is None or ta.shape != tb.shape or not torch.equal(ta, tb):
                return False, f"layer {layer} {name} 内容变化"
    return True, None


def clone_snapshot(snap: CacheSnapshot) -> CacheSnapshot:
    kv = {
        i: {"keys": e["keys"].clone(), "values": e["values"].clone()}
        for i, e in snap.kv.items()
    }
    rec = {
        i: {
            "recurrent_states": None if e["recurrent_states"] is None else e["recurrent_states"].clone(),
            "conv_states": None if e["conv_states"] is None else e["conv_states"].clone(),
        }
        for i, e in snap.rec.items()
    }
    return CacheSnapshot(kv=kv, rec=rec)


@torch.inference_mode()
def _snapshot_max_abs_diff(a: CacheSnapshot, b: CacheSnapshot) -> float:
    """两份结构相同的快照的最大绝对差（FP32）。"""
    worst = 0.0
    for layer in a.kv:
        for name in ("keys", "values"):
            worst = max(worst, U.max_abs_diff(a.kv[layer][name], b.kv[layer][name]))
    for layer in a.rec:
        for name in ("recurrent_states", "conv_states"):
            ta, tb = a.rec[layer][name], b.rec[layer][name]
            if ta is None and tb is None:
                continue
            if ta is None or tb is None:
                return float("inf")
            worst = max(worst, U.max_abs_diff(ta, tb))
    return worst


@torch.inference_mode()
def selfcheck_with_kv(model, tok, seed: int = 42) -> Dict[str, Any]:
    """对上游 kv_retrieve 前 3 例做带 KV 的恢复与扰动自检（两种 feed）。"""
    examples = sp_datasets.build("kv_retrieve", N_SELFCHECK, seed)
    prepared = []
    for i, ex in enumerate(examples):
        ctx, query = sp_model.chat_split(tok, ex["user_first"], ex["user_second"])
        prefix_ids = R.encode_ids(tok, ctx)
        query_ids = R.encode_ids(tok, query)
        if prefix_ids.numel() < 8 or query_ids.numel() < 1:
            raise CheckFailure(f"kv_retrieve 例 {i}: 前缀或问题为空")
        prepared.append(
            {
                "example": i,
                "gold": ex["correct_answer"],
                "prefix_ids": prefix_ids,
                "query_ids": query_ids,
                "context_sha256": _sha256_text(ctx),
                "query_sha256": _sha256_text(query),
            }
        )

    results: Dict[str, Any] = {"examples": [], "feeds": {}}
    for item in prepared:
        results["examples"].append(
            {
                "example": item["example"],
                "gold": item["gold"],
                "prefix_len": int(item["prefix_ids"].numel()),
                "query_len": int(item["query_ids"].numel()),
                "context_sha256": item["context_sha256"],
                "query_sha256": item["query_sha256"],
            }
        )

    for feed in R.FEEDS:
        rows = []
        for item in prepared:
            prefix_ids, query_ids = item["prefix_ids"], item["query_ids"]
            live = R.prefill(model, prefix_ids)
            snap = R.snapshot(live)
            snap_ref = clone_snapshot(snap)
            ref_logits, _ = R.probe(model, live, query_ids, feed)
            del live

            recovery_deltas: List[float] = []
            restored_logits: List[torch.Tensor] = []
            restore_state_max = 0.0
            for _ in range(2):
                cache = R.restore(model, snap, snap)
                logits, after = R.probe(model, cache, query_ids, feed)
                if R.kv_length(after) != int(prefix_ids.numel()) + int(query_ids.numel()):
                    raise CheckFailure(
                        f"selfcheck 例 {item['example']} feed={feed}: 续写后 KV 长度不符"
                    )
                # 恢复/续写不得修改源快照
                unchanged, reason = _snapshot_equal(snap, snap_ref)
                if not unchanged:
                    raise CheckFailure(
                        f"selfcheck 例 {item['example']} feed={feed}: 源快照被修改 {reason}"
                    )
                delta = U.max_abs_diff(logits, ref_logits)
                if not math.isfinite(delta):
                    raise CheckFailure(f"selfcheck 例 {item['example']} feed={feed}: 非有限 logits 差")
                recovery_deltas.append(delta)
                restored_logits.append(logits)
                del cache, after
            del snap_ref

            base_logits = restored_logits[0]
            perturb_deltas: List[float] = []
            zero_rec = R.zero_recurrent(snap)
            for _ in range(2):
                cache = R.restore(model, snap, zero_rec)
                logits, after = R.probe(model, cache, query_ids, feed)
                delta = U.max_abs_diff(logits, base_logits)
                if not math.isfinite(delta):
                    raise CheckFailure(f"selfcheck 例 {item['example']} feed={feed}: 扰动非有限")
                perturb_deltas.append(delta)
                del cache, after

            recovery_err = max(recovery_deltas)
            threshold = max(PERTURB_MIN, PERTURB_FACTOR * recovery_err)
            row = {
                "feed": feed,
                "example": item["example"],
                "prefix_len": int(prefix_ids.numel()),
                "query_len": int(query_ids.numel()),
                "restore_state_max_abs": restore_state_max,
                "recovery_delta_1": recovery_deltas[0],
                "recovery_delta_2": recovery_deltas[1],
                "recovery_threshold": RECOVERY_TOL,
                "recovery_pass": bool(recovery_err <= RECOVERY_TOL),
                "perturb_delta_1": perturb_deltas[0],
                "perturb_delta_2": perturb_deltas[1],
                "perturb_threshold": threshold,
                "perturb_pass": bool(min(perturb_deltas) > threshold),
            }
            rows.append(row)

        # 以同一缓存副本对照模型默认推导的位置
        position_rows = []
        for item in prepared:
            prefix_ids, query_ids = item["prefix_ids"], item["query_ids"]
            live = R.prefill(model, prefix_ids)
            snap = R.snapshot(live)
            del live
            explicit_cache = R.restore(model, snap, snap)
            default_cache = R.restore(model, snap, snap)
            logits_explicit, _ = R.probe(model, explicit_cache, query_ids, feed, explicit_position=True)
            logits_default, _ = R.probe(model, default_cache, query_ids, feed, explicit_position=False)
            diff = U.max_abs_diff(logits_explicit, logits_default)
            position_rows.append(
                {
                    "example": item["example"],
                    "max_abs_diff": diff,
                    "pass": bool(diff <= RECOVERY_TOL),
                }
            )
            del explicit_cache, default_cache

        recovery_pass = all(r["recovery_pass"] for r in rows)
        perturb_pass = any(r["perturb_pass"] for r in rows)
        position_pass = all(r["pass"] for r in position_rows)
        results["feeds"][feed] = {
            "samples": rows,
            "position_equivalence": position_rows,
            "recovery_pass": bool(recovery_pass),
            "perturbation_pass": bool(perturb_pass),
            "position_equivalence_pass": bool(position_pass),
            "pass": bool(recovery_pass and perturb_pass and position_pass),
        }
    return results


@torch.inference_mode()
def validate_chunk_lengths(
    model,
    prepared_prefix: torch.Tensor,
    query_ids: torch.Tensor,
    chunk_lengths: Sequence[int] = CHUNK_CANDIDATES,
) -> Dict[str, Any]:
    """多 Token 块长对照：活缓存与恢复副本按同一分块续写，检查块末状态与探测输出。"""
    rows = []
    prefix_len = int(prepared_prefix.numel())
    device = R.model_device(model)
    for L in chunk_lengths:
        need = prefix_len + 2 * L + 1
        reps = (need + prefix_len - 1) // prefix_len
        base_ids = torch.cat([prepared_prefix] * reps)[:need].to(device)

        # 活缓存路径：预填充前缀 + 两个多 Token 块 + 单 Token 尾块
        live = R.prefill(model, base_ids[:prefix_len])
        block_states: List[CacheSnapshot] = []
        pos = prefix_len
        for _ in range(2):
            R.forward_chunk(model, live, base_ids[pos : pos + L], start=pos)
            pos += L
            block_states.append(R.snapshot(live))
        R.forward_chunk(model, live, base_ids[pos : pos + 1], start=pos)
        pos += 1
        final_state = R.snapshot(live)
        live_logits, _ = R.probe(model, live, query_ids, "tokenwise")
        del live

        # 恢复副本路径：相同分块
        live0 = R.prefill(model, base_ids[:prefix_len])
        snap0 = R.snapshot(live0)
        del live0
        restored = R.restore(model, snap0, snap0)
        pos = prefix_len
        max_state_diff = 0.0
        for b in range(2):
            R.forward_chunk(model, restored, base_ids[pos : pos + L], start=pos)
            pos += L
            st = R.snapshot(restored)
            max_state_diff = max(max_state_diff, _snapshot_max_abs_diff(st, block_states[b]))
            del st
        R.forward_chunk(model, restored, base_ids[pos : pos + 1], start=pos)
        pos += 1
        st_final = R.snapshot(restored)
        max_state_diff = max(max_state_diff, _snapshot_max_abs_diff(st_final, final_state))
        restored_logits, _ = R.probe(model, restored, query_ids, "tokenwise")
        del restored, st_final, block_states, final_state

        probe_diff = U.max_abs_diff(restored_logits, live_logits)
        ok = bool(max(max_state_diff, probe_diff) <= RECOVERY_TOL)
        rows.append(
            {
                "chunk_len": int(L),
                "blocks": 2,
                "single_token_tail": True,
                "block_end_state_max_abs": float(max_state_diff),
                "probe_max_abs": float(probe_diff),
                "pass": ok,
            }
        )
    validated = [r["chunk_len"] for r in rows if r["pass"]]
    return {"chunk_lengths": rows, "validated": validated}


@torch.inference_mode()
def snapshot_isolation_checks(model, prefix_ids: torch.Tensor, query_ids: torch.Tensor, info: Dict[str, Any]) -> Dict[str, Any]:
    """完整快照结构、双副本隔离、只推进一份，以及漏层 / Conv 为空 / 长度错误识别。"""
    result: Dict[str, Any] = {"failures": []}

    def fail(msg: str) -> None:
        result["failures"].append(msg)

    live = R.prefill(model, prefix_ids)
    snap = R.snapshot(live)
    del live

    n_kv = len(snap.kv)
    n_rec = len(snap.rec)
    rec_nonempty = sum(
        1
        for e in snap.rec.values()
        if e["recurrent_states"] is not None and e["conv_states"] is not None
    )
    result["structure"] = {
        "kv_layers": n_kv,
        "rec_layers": n_rec,
        "rec_nonempty": rec_nonempty,
        "expected_kv_layers": int(info["num_attention_layers"]),
        "expected_rec_layers": int(info["num_recurrent_layers"]),
        "kv_length": int(R._snapshot_kv_length(snap)),
        "gdn_dtype": str(next(iter(snap.rec.values()))["recurrent_states"].dtype),
        "conv_dtype": str(next(iter(snap.rec.values()))["conv_states"].dtype),
    }
    if n_kv != info["num_attention_layers"] or n_kv != 8:
        fail(f"KV 层数 {n_kv} != 8")
    if n_rec != info["num_recurrent_layers"] or n_rec != 24:
        fail(f"循环层数 {n_rec} != 24")
    if rec_nonempty != n_rec:
        fail(f"非空 GDN/Conv 层数 {rec_nonempty} != {n_rec}")

    # 两份副本不共享可写存储
    c1 = R.restore(model, snap, snap)
    c2 = R.restore(model, snap, snap)
    shared = []
    for layer in range(len(c1.layers)):
        l1, l2 = c1.layers[layer], c2.layers[layer]
        for attr in ("keys", "values", "recurrent_states", "conv_states"):
            t1 = getattr(l1, attr, None)
            t2 = getattr(l2, attr, None)
            if t1 is not None and t2 is not None and t1.data_ptr() == t2.data_ptr():
                shared.append(f"layer {layer} {attr}")
    result["copies_share_storage"] = shared
    if shared:
        fail(f"两份恢复副本共享存储：{shared[:4]}")

    # 只推进一份，另一份与源快照不变
    snap_clone = clone_snapshot(snap)
    c2_clone = clone_snapshot(_cache_to_snapshot(c2))
    R.probe(model, c1, query_ids, "tokenwise")
    snap_ok, snap_reason = _snapshot_equal(snap, snap_clone)
    c2_ok, c2_reason = _snapshot_equal(_cache_to_snapshot(c2), c2_clone)
    result["source_snapshot_unchanged"] = bool(snap_ok)
    result["untouched_copy_unchanged"] = bool(c2_ok)
    if not snap_ok:
        fail(f"源快照被修改：{snap_reason}")
    if not c2_ok:
        fail(f"未推进副本被修改：{c2_reason}")
    del c1, c2, snap_clone, c2_clone

    # 失败模拟：必须被识别
    def expect_raise(name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - 记录预期异常
            result.setdefault("negative_checks", {})[name] = {
                "raised": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
            return
        result.setdefault("negative_checks", {})[name] = {"raised": False, "error": None}
        fail(f"负例 {name} 未被识别")

    attn_layers, rec_layers = R._cache_layer_kinds(model)
    missing_attn_layer = attn_layers[0]
    missing_rec_layer = rec_layers[0]
    tcfg = R.text_config(model)

    def drop_attn_layer():
        kv = {i: e for i, e in snap.kv.items() if i != missing_attn_layer}
        R.restore(model, CacheSnapshot(kv=kv, rec=snap.rec), snap)

    def drop_rec_layer():
        rec = {i: e for i, e in snap.rec.items() if i != missing_rec_layer}
        R.restore(model, snap, CacheSnapshot(kv=snap.kv, rec=rec))

    def empty_conv():
        rec = {
            i: {
                "recurrent_states": e["recurrent_states"],
                "conv_states": None if i == missing_rec_layer else e["conv_states"],
            }
            for i, e in snap.rec.items()
        }
        R.restore(model, snap, CacheSnapshot(kv=snap.kv, rec=rec))

    def inconsistent_kv_len():
        kv = {i: {"keys": e["keys"], "values": e["values"]} for i, e in snap.kv.items()}
        first = attn_layers[0]
        kv[first] = {
            "keys": kv[first]["keys"][..., :-1, :],
            "values": kv[first]["values"][..., :-1, :],
        }
        R.restore(model, CacheSnapshot(kv=kv, rec=snap.rec), snap)

    def bad_kv_shape():
        kv = {i: {"keys": e["keys"], "values": e["values"]} for i, e in snap.kv.items()}
        first = attn_layers[0]
        kv[first] = {
            "keys": kv[first]["keys"][..., : int(tcfg.head_dim) - 1],
            "values": kv[first]["values"][..., : int(tcfg.head_dim) - 1],
        }
        R.restore(model, CacheSnapshot(kv=kv, rec=snap.rec), snap)

    def wrong_logical_start():
        cache = R.restore(model, snap, snap)
        ids = query_ids[:1]
        R.forward_chunk(model, cache, ids, start=R.kv_length(cache) + 1)

    expect_raise("missing_attention_layer", drop_attn_layer)
    expect_raise("missing_recurrent_layer", drop_rec_layer)
    expect_raise("empty_conv_states", empty_conv)
    expect_raise("inconsistent_kv_length", inconsistent_kv_len)
    expect_raise("bad_kv_shape", bad_kv_shape)
    expect_raise("wrong_logical_start", wrong_logical_start)

    result["pass"] = not result["failures"]
    return result


@torch.inference_mode()
def _cache_to_snapshot(cache) -> CacheSnapshot:
    return R.snapshot(cache)


# --------------------------------------------------------------------------- 计时
@torch.inference_mode()
def _make_history(prefix_ids: torch.Tensor, length: int, device: torch.device) -> torch.Tensor:
    n = int(prefix_ids.numel())
    reps = (length + n - 1) // n
    return torch.cat([prefix_ids] * reps)[:length].to(device)


@torch.inference_mode()
def measure_timing(
    model,
    prefix_ids: torch.Tensor,
    query_ids: torch.Tensor,
    lengths: Sequence[int] = TIMING_LENGTHS,
    repeats: int = TIMING_REPEATS,
) -> List[Dict[str, Any]]:
    """预热一次、重复三次，GPU 同步后分段计时并记录峰值显存。"""
    device = R.model_device(model)
    rows: List[Dict[str, Any]] = []

    # 预热
    warm = _make_history(prefix_ids, min(lengths), device)
    live = R.prefill(model, warm)
    snap = R.snapshot(live)
    del live
    cache = R.restore(model, snap, snap)
    R.probe(model, cache, query_ids, "tokenwise")
    del cache, snap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for length in lengths:
        hist = _make_history(prefix_ids, length, device)
        timer = U.SegmentTimer()
        for _ in range(repeats):
            timer.reset_peak()
            with timer.time("prefill"):
                live = R.prefill(model, hist)
            with timer.time("snapshot"):
                snap = R.snapshot(live)
            del live
            with timer.time("restore"):
                cache = R.restore(model, snap, snap)
            with timer.time("probe_tokenwise"):
                R.probe(model, cache, query_ids, "tokenwise")
            del cache
            with timer.time("probe_chunked"):
                cache = R.restore(model, snap, snap)
                R.probe(model, cache, query_ids, "chunked")
            del cache, snap
        rows.append(
            {
                "scenario": "history_prefill",
                "history_len": int(length),
                "question_len": int(query_ids.numel()),
                "continued_len": 0,
                "generated_tokens": 0,
                "mode": "tokenwise",
                "prefill_s": timer.median("prefill"),
                "snapshot_s": timer.median("snapshot"),
                "restore_s": timer.median("restore"),
                "continue_s": timer.median("probe_tokenwise"),
                "generate_s": 0.0,
                "chunked_probe_s": timer.median("probe_chunked"),
                "peak_mem_mb": timer.peak_mb,
                "repeats": repeats,
            }
        )

    # C 阶段：带问题和最多 32 个生成 Token 的总长度上限
    cap_len = max(lengths)
    hist = _make_history(prefix_ids, cap_len, device)
    timer = U.SegmentTimer()
    for _ in range(repeats):
        timer.reset_peak()
        with timer.time("prefill"):
            live = R.prefill(model, hist)
        with timer.time("snapshot"):
            snap = R.snapshot(live)
        del live
        with timer.time("restore"):
            cache = R.restore(model, snap, snap)
        with timer.time("probe_tokenwise"):
            logits, cache = R.probe(model, cache, query_ids, "tokenwise")
        with timer.time("generate"):
            for _ in range(32):
                nxt = logits.argmax(dim=-1, keepdim=True).reshape(1, 1).to(device)
                out = R.forward_chunk(model, cache, nxt, start=R.kv_length(cache))
                logits = out.logits[0, -1, :].detach().float()
        del cache, snap
    rows.append(
        {
            "scenario": "c_generate_32",
            "history_len": int(cap_len),
            "question_len": int(query_ids.numel()),
            "continued_len": 0,
            "generated_tokens": 32,
            "mode": "tokenwise",
            "prefill_s": timer.median("prefill"),
            "snapshot_s": timer.median("snapshot"),
            "restore_s": timer.median("restore"),
            "continue_s": timer.median("probe_tokenwise"),
            "generate_s": timer.median("generate"),
            "chunked_probe_s": None,
            "peak_mem_mb": timer.peak_mb,
            "repeats": repeats,
        }
    )

    # D 阶段：按实际历史接续模式估时（不是空缓存预填充吞吐）
    base_len, cont_len = 512, 1024
    hist = _make_history(prefix_ids, base_len, device)
    cont = _make_history(prefix_ids, base_len + cont_len, device)[base_len:]
    for mode, block_size, steps in (
        ("chunked:256", 256, cont_len),
        ("tokenwise", 1, 256),
    ):
        timer = U.SegmentTimer()
        for _ in range(repeats):
            timer.reset_peak()
            with timer.time("prefill"):
                live = R.prefill(model, hist)
            with timer.time("snapshot"):
                snap = R.snapshot(live)
            del live
            with timer.time("restore"):
                cache = R.restore(model, snap, snap)
            with timer.time("continue"):
                R.continue_tokens(model, cache, cont[:steps], block_size=block_size)
            del cache, snap
        rows.append(
            {
                "scenario": "d_continue_history",
                "history_len": int(base_len),
                "question_len": int(query_ids.numel()),
                "continued_len": int(steps),
                "generated_tokens": 0,
                "mode": mode,
                "prefill_s": timer.median("prefill"),
                "snapshot_s": timer.median("snapshot"),
                "restore_s": timer.median("restore"),
                "continue_s": timer.median("continue"),
                "generate_s": 0.0,
                "chunked_probe_s": None,
                "peak_mem_mb": timer.peak_mb,
                "repeats": repeats,
            }
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


# --------------------------------------------------------------------------- 预算
def build_budget(timing_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    hist_rows = {
        int(r["history_len"]): r
        for r in timing_rows
        if r["scenario"] == "history_prefill" and r["mode"] == "tokenwise"
    }
    lengths = sorted(hist_rows)
    if not lengths:
        raise CheckFailure("timing.csv 缺少 history_prefill 计时行")

    def bucket(n: int) -> Dict[str, Any]:
        for L in lengths:
            if L >= n:
                return hist_rows[L]
        raise CheckFailure(f"长度 {n} 超出已测最大范围 {lengths[-1]}，需补测")

    def case_seconds(old_len: int, edited_len: int) -> float:
        b_old, b_edit = bucket(old_len), bucket(edited_len)
        b_probe = bucket(max(old_len, edited_len))
        total = (b_old["prefill_s"] + b_old["snapshot_s"]) + (b_edit["prefill_s"] + b_edit["snapshot_s"])
        total += 4.0 * (b_probe["restore_s"] + b_probe["continue_s"])
        return float(total)

    matrix_specs = [
        (1024 + delta, 1024)
        for _task in range(20)
        for _kind in range(2)
        for delta in (64, 256, 1024)
        for _p_len in (128, 512, 896)
    ]
    matrix_seconds = sum(case_seconds(o, e) for o, e in matrix_specs)

    distance_seconds = 0.0
    for d in (0, 64, 256, 1024, 4096):
        for _ in range(20):
            distance_seconds += case_seconds(512 + 256 + d, 512 + d)

    available = float(BUDGET_ASSUMPTIONS["available_hours"])
    reserved_total = float(sum(BUDGET_ASSUMPTIONS["reserved_hours"].values()))
    remaining = available - reserved_total
    matrix_hours = matrix_seconds / 3600.0
    distance_hours = distance_seconds / 3600.0
    return {
        "assumptions": BUDGET_ASSUMPTIONS,
        "length_buckets_s": {
            str(L): {
                "prefill_s": hist_rows[L]["prefill_s"],
                "snapshot_s": hist_rows[L]["snapshot_s"],
                "restore_s": hist_rows[L]["restore_s"],
                "probe_s": hist_rows[L]["continue_s"],
            }
            for L in lengths
        },
        "matrix": {
            "cases": len(matrix_specs),
            "length_model": "edited=1024, old=1024+Δ (Δ∈{64,256,1024})",
            "N": 20,
            "seconds": matrix_seconds,
            "hours": matrix_hours,
        },
        "distance": {
            "cases": 100,
            "length_model": "P=512, Δ=256, d∈{0,64,256,1024,4096}; edited=512+d, old=768+d",
            "N": 20,
            "seconds": distance_seconds,
            "hours": distance_hours,
        },
        "total_hours": matrix_hours + distance_hours,
        "available_hours": available,
        "reserved_hours": BUDGET_ASSUMPTIONS["reserved_hours"],
        "reserved_total_hours": reserved_total,
        "remaining_after_reserved_hours": remaining,
        "fits_budget": bool(matrix_hours + distance_hours <= remaining),
        "note": "逐头统计共用距离样本，不计额外推理轮次；重建成本不适用（B 阶段无生成）。",
    }


# --------------------------------------------------------------------------- 主入口
def _write_timing_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    cols = [
        "scenario",
        "history_len",
        "question_len",
        "continued_len",
        "generated_tokens",
        "mode",
        "prefill_s",
        "snapshot_s",
        "restore_s",
        "continue_s",
        "generate_s",
        "chunked_probe_s",
        "peak_mem_mb",
        "repeats",
    ]
    U.write_csv(path, rows, cols)


def run_check(config_path: str, run_dir: str, seed: int = 42) -> int:
    run = Path(run_dir).resolve()
    a_dir = run / "a"
    # 已有结果保护：直接拒绝，不创建、不修改任何文件
    conflicts = existing_conflicts(a_dir)
    if conflicts:
        print(
            f"CHECK REFUSED: 输出目录已有同名结果，拒绝覆盖已有实验：{a_dir} -> {conflicts}"
            "（请另建运行目录）",
            file=sys.stderr,
        )
        return 2
    a_dir.mkdir(parents=True, exist_ok=True)
    research_root = Path(__file__).resolve().parents[1]
    status: Dict[str, Any] = {"status": "invalid", "run_id": run.name, "seed": seed}
    checks: Dict[str, Any] = {"run_id": run.name, "seed": seed, "failures": []}

    try:
        cfg_path = Path(config_path)
        if not cfg_path.is_absolute():
            cfg_path = (Path.cwd() / cfg_path).resolve()

        # 上游产物与配置核对
        cfg = sp_model.ModelConfig.load(cfg_path)
        if cfg.query_feed not in R.FEEDS:
            raise CheckFailure(f"query_feed 不支持：{cfg.query_feed}")
        upstream_outputs = read_upstream_outputs(a_dir, cfg.name)
        verify_by_feed = {row["feed"]: row for row in upstream_outputs["verify"]}
        chosen_verify = verify_by_feed.get(cfg.query_feed)
        if chosen_verify is None:
            raise CheckFailure("verify.csv 缺少所选 feed 的行")
        chosen_delta = float(chosen_verify["max_abs_logit_delta"])
        if not (chosen_delta > 0.5) or str(chosen_verify["state_applied"]).lower() not in ("true", "1"):
            raise CheckFailure(f"上游 verify 未通过所选 feed：{chosen_verify}")
        checks["upstream"] = {
            "task": "verify/battery/stateswap",
            "battery_examples_per_task": UPSTREAM_N,
            "battery_tasks": {k: v["examples"] for k, v in upstream_outputs["battery"].items()},
            "stateswap_examples": upstream_outputs["stateswap"]["examples"],
            "stateswap_conditions": upstream_outputs["stateswap"]["conditions"],
            "verify": upstream_outputs["verify"],
            "verify_chosen_feed": cfg.query_feed,
            "verify_chosen_delta": chosen_delta,
            "battery_aggregate": {
                k: v["aggregate"] for k, v in upstream_outputs["battery"].items()
            },
            "stateswap_aggregate": upstream_outputs["stateswap"]["aggregate"],
        }

        # 模型加载（GPU + BF16 + 类名硬校验）
        model, tok = R.load(cfg_path)
        info = R.describe(model, tok, cfg)
        R.rope_spec(model)
        checks["runtime"] = info

        # 环境与源码哈希
        env = U.env_info()
        upstream_dir = Path.cwd() / "upstream" / "split-prefill"
        upstream_sha = U.upstream_sha(upstream_dir)
        recorded_upstream = (a_dir / "upstream.txt").read_text().strip() if (a_dir / "upstream.txt").exists() else None
        if upstream_sha and recorded_upstream and upstream_sha != recorded_upstream:
            raise CheckFailure(f"上游目录 HEAD {upstream_sha} 与 upstream.txt {recorded_upstream} 不一致")
        if upstream_sha is None:
            upstream_sha = recorded_upstream
        model_rev = None
        rev_path = Path("models/qwen35-4b.revision.json")
        if rev_path.exists():
            model_rev = json.loads(rev_path.read_text(encoding="utf-8"))
        source_hashes = U.hash_sources(
            research_root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        )
        config_sha = U.sha256_file(cfg_path)
        run_config_path = a_dir / "config.yaml"
        if not run_config_path.exists():
            raise CheckFailure(f"缺少 {run_config_path}（A4 命令需先复制 configs/4b.yaml）")
        run_config_sha = U.sha256_file(run_config_path)
        if run_config_sha != config_sha:
            raise CheckFailure("configs/4b.yaml 与 $RUN/a/config.yaml 不一致")
        req_path = a_dir / "requirements.txt"
        if not req_path.exists():
            raise CheckFailure("缺少 a/requirements.txt 依赖快照")

        manifest = {
            "run_id": run.name,
            "seed": seed,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": {"path": str(config_path), "sha256": config_sha, "query_feed": cfg.query_feed},
            "env": env,
            "env_notes": (
                (a_dir / "env_notes.txt").read_text(encoding="utf-8").strip()
                if (a_dir / "env_notes.txt").exists()
                else ""
            ),
            "model": {
                "name": cfg.name,
                "hf_id": cfg.hf_id,
                "revision": model_rev,
                "config_json_sha256": _safe_sha(Path("models/qwen35-4b/config.json")),
                "tokenizer_config_sha256": _safe_sha(Path("models/qwen35-4b/tokenizer_config.json")),
                **info,
            },
            "upstream": {"dir": str(upstream_dir), "sha": upstream_sha},
            "requirements": {"path": "a/requirements.txt", "sha256": U.sha256_file(req_path)},
            "source_sha256": source_hashes,
            "shared_source_sha256": U.shared_file_hashes(research_root),
            "thresholds": {
                "recovery_max_abs_logit_diff": RECOVERY_TOL,
                "perturbation_min_max_abs_logit_diff": PERTURB_MIN,
                "perturbation_factor": PERTURB_FACTOR,
                "upstream_verify_min_delta": 0.5,
            },
            "selfcheck": {"n_examples": N_SELFCHECK, "dataset": "kv_retrieve", "feeds": list(R.FEEDS)},
        }
        U.write_json(a_dir / "manifest.json", manifest)

        # 1) 带 KV 自检
        selfcheck = selfcheck_with_kv(model, tok, seed=seed)
        checks["selfcheck"] = selfcheck
        configured = selfcheck["feeds"][cfg.query_feed]
        if not configured["pass"]:
            raise CheckFailure(
                f"所选 feed {cfg.query_feed!r} 的带 KV 自检未通过："
                f"recovery={configured['recovery_pass']} perturb={configured['perturbation_pass']} "
                f"position={configured['position_equivalence_pass']}"
            )

        # 2) chunked 块长对照（仅当 chunked 自检通过）
        chunked_feed = selfcheck["feeds"]["chunked"]
        ex0 = sp_datasets.build("kv_retrieve", 1, seed)[0]
        ctx0, query0 = sp_model.chat_split(tok, ex0["user_first"], ex0["user_second"])
        prefix0 = R.encode_ids(tok, ctx0)
        query0_ids = R.encode_ids(tok, query0)
        if chunked_feed["pass"]:
            chunk_info = validate_chunk_lengths(model, prefix0, query0_ids)
        else:
            chunk_info = {"chunk_lengths": [], "validated": [], "disabled_reason": "chunked 自检未通过"}
        checks["chunked"] = {
            "feed_pass": bool(chunked_feed["pass"]),
            **chunk_info,
        }

        # 3) 快照隔离与负例
        isolation = snapshot_isolation_checks(model, prefix0, query0_ids, info)
        checks["snapshot_isolation"] = isolation
        if not isolation["pass"]:
            raise CheckFailure(f"快照隔离/负例检查失败：{isolation['failures']}")

        # 4) 计时
        timing_rows = measure_timing(model, prefix0, query0_ids)
        _write_timing_csv(a_dir / "timing.csv", timing_rows)
        checks["timing"] = {
            "question_len": int(query0_ids.numel()),
            "lengths": list(TIMING_LENGTHS),
            "repeats": TIMING_REPEATS,
            "peak_mem_mb_max": max(r["peak_mem_mb"] for r in timing_rows),
            "c_total_length_cap": int(max(TIMING_LENGTHS) + query0_ids.numel() + 32),
            "d_continue_modes": [
                r["mode"] for r in timing_rows if r["scenario"] == "d_continue_history"
            ],
        }

        # 5) 预算
        budget = build_budget(timing_rows)
        if not budget["fits_budget"]:
            status = {
                "status": "blocked",
                "run_id": run.name,
                "basis": {"reason": "机时预算不足", "budget": budget},
            }
            U.write_json(a_dir / "status.json", status)
            raise CheckFailure("预算超出扣除预留后的可用机时")

        checks["pass"] = True
        checks["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        U.write_json(a_dir / "checks.json", checks)
        status = {
            "status": "pass",
            "run_id": run.name,
            "basis": {
                "upstream_verify": "pass",
                "selfcheck_tokenwise": "pass",
                "position_equivalence": "pass",
                "snapshot_isolation": "pass",
                "chunked_feed": "pass" if chunked_feed["pass"] else "disabled",
                "chunked_validated_block_lengths": chunk_info["validated"],
                "budget_fits": True,
            },
            "feed": cfg.query_feed,
            "manifest_sha256": U.sha256_file(a_dir / "manifest.json"),
            "checks_sha256": U.sha256_file(a_dir / "checks.json"),
            "budget": budget,
        }
        U.write_json(a_dir / "status.json", status)
        _write_a_report(run, manifest, checks, status)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0
    except CheckFailure as exc:
        checks.setdefault("failures", []).append(str(exc))
        U.write_json(a_dir / "checks.json", checks)
        status = {
            "status": "invalid",
            "run_id": run.name,
            "basis": {"failure": str(exc), "failures": checks["failures"]},
        }
        U.write_json(a_dir / "status.json", status)
        print(f"CHECK FAILED: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - 环境错误记录为 blocked
        import traceback

        tb = traceback.format_exc()
        checks.setdefault("failures", []).append(f"{type(exc).__name__}: {exc}")
        U.write_json(a_dir / "checks.json", checks)
        status = {
            "status": "blocked",
            "run_id": run.name,
            "basis": {"error": f"{type(exc).__name__}: {exc}", "traceback": tb},
        }
        U.write_json(a_dir / "status.json", status)
        print(tb)
        return 1


def _safe_sha(path: Path) -> Optional[str]:
    try:
        return U.sha256_file(path)
    except Exception:
        return None


def _write_a_report(run: Path, manifest: Dict[str, Any], checks: Dict[str, Any], status: Dict[str, Any]) -> None:
    upstream = checks["upstream"]
    lines = [
        "## A · 阶段 A 验收记录",
        "",
        f"- run_id: `{manifest['run_id']}`；seed: {manifest['seed']}；query_feed: `{manifest['config']['query_feed']}`",
        f"- 环境: torch {manifest['env'].get('torch')} (HIP {manifest['env'].get('torch_hip')}), "
        f"transformers {manifest['env'].get('transformers')}, Python {manifest['env'].get('python')}",
        f"- 设备: {manifest['env'].get('gpu')}",
        f"- 模型: {manifest['model']['hf_id']} revision={manifest['model']['revision']}；"
        f"类 {manifest['model']['model_class']} + {manifest['model']['text_model_class']}；"
        f"层 {manifest['model']['num_hidden_layers']}（{manifest['model']['num_attention_layers']} full / "
        f"{manifest['model']['num_recurrent_layers']} GDN），attn={manifest['model']['attn_implementation']}",
        f"- 上游 split-prefill SHA: `{manifest['upstream']['sha']}`",
        f"- 状态: **{status['status']}**",
        "",
        "### 上游最小复现",
        f"- verify: `{upstream['verify']}`",
        f"- battery 每任务 {upstream['battery_examples_per_task']} 例 × 3 模式；聚合：`{json.dumps(upstream['battery_aggregate'], ensure_ascii=False)}`",
        f"- stateswap {upstream['stateswap_examples']} 例 × {upstream['stateswap_conditions']} 条件；聚合：`{json.dumps(upstream['stateswap_aggregate'], ensure_ascii=False)}`",
        "",
        "### NOA 带 KV 自检",
    ]
    for feed, data in checks["selfcheck"]["feeds"].items():
        lines.append(f"- feed={feed}: recovery={data['recovery_pass']} perturb={data['perturbation_pass']} position={data['position_equivalence_pass']}")
        for row in data["samples"]:
            lines.append(
                f"  - 例 {row['example']}: 恢复差 {row['recovery_delta_1']:.3e}/{row['recovery_delta_2']:.3e}，"
                f"扰动差 {row['perturb_delta_1']:.3e}/{row['perturb_delta_2']:.3e}（阈值 {row['perturb_threshold']:.3e}）"
            )
    lines += [
        "",
        "### 快照与块长",
        f"- 结构: {checks['snapshot_isolation']['structure']}",
        f"- 隔离: source_unchanged={checks['snapshot_isolation']['source_snapshot_unchanged']}, "
        f"untouched_copy_unchanged={checks['snapshot_isolation']['untouched_copy_unchanged']}, "
        f"共享存储={checks['snapshot_isolation']['copies_share_storage']}",
        f"- 负例: {list(checks['snapshot_isolation'].get('negative_checks', {}).keys())}",
        f"- chunked 块长: {checks['chunked']}",
        "",
        "### 机时预算",
        f"- B2 矩阵 360 例预计 {status['budget']['matrix']['hours']:.3f} h；"
        f"B3 距离扫描 100 例预计 {status['budget']['distance']['hours']:.3f} h；"
        f"合计 {status['budget']['total_hours']:.3f} h（可用 {status['budget']['available_hours']} h，"
        f"预留 {status['budget']['reserved_total_hours']} h）",
        f"- 最大峰值显存: {checks['timing']['peak_mem_mb_max']:.1f} MB",
    ]
    U.update_report_section(run, "A", "\n".join(lines))
