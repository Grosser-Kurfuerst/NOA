"""R0-D0 单元与集成测试：W/H 筛选、最终选型、预算、输入校验与拒绝覆盖。"""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from noa_r0 import measure as Bm
from noa_r0 import repair as Rp
from noa_r0 import traces as T
from noa_r0 import util as U

from tests import fixtures

REC_LAYERS = list(Rp.H_RECURRENT_LAYERS)
HEADS = 32
BASE_TASKS = [f"t{i:02d}" for i in range(10)]
TAU = 0.01
ALL_HEAD_KEYS = sorted(
    ((layer, head) for layer in REC_LAYERS for head in range(HEADS)),
    key=lambda x: (x[0], x[1]),
)
TARGET = ALL_HEAD_KEYS[100]
OUTSIDE = ALL_HEAD_KEYS[200]
NINE_HEADS = ALL_HEAD_KEYS[100:109]


# --------------------------------------------------------------------------- 纯计算夹具
def _make_w_inputs(
    support: dict,
    *,
    pair_overrides: dict | None = None,
    diag_overrides: dict | None = None,
    tau: float = TAU,
):
    """构造规范化 W 输入：支持时 E_B=2τ, E_D=10τ, E_C=0, E_w=4τ。"""
    pairs, diags = [], []
    for kind in Rp.KINDS:
        for i, task in enumerate(BASE_TASKS):
            cid = f"m{i:02d}-{kind}-dx256-p512"
            pair = {
                "task_id": task,
                "case_id": cid,
                "kind": kind,
                "delta": 256,
                "d": 512,
                "position": "mid",
                "kl_A": 0.0,
                "kl_B": 2.0 * tau,
                "kl_C": 0.0,
                "kl_D": 10.0 * tau,
            }
            if pair_overrides and (kind, task) in pair_overrides:
                pair.update(pair_overrides[(kind, task)])
            pairs.append(pair)
            for w in Rp.WINDOWS:
                supported = task in support.get((kind, w), set())
                diag = {
                    "case_id": cid,
                    "task_id": task,
                    "kind": kind,
                    "delta": 256,
                    "d": 512,
                    "position": "mid",
                    "w": w,
                    "kl": (4.0 * tau) if supported else (9.0 * tau),
                }
                if diag_overrides and (kind, task, w) in diag_overrides:
                    ov = diag_overrides[(kind, task, w)]
                    if isinstance(ov, dict):
                        diag.update(ov)
                    else:
                        diag["kl"] = ov
                diags.append(diag)
    return pairs, diags


def _pair_and_diag(**pair_kw):
    pair = {
        "task_id": "t00",
        "case_id": "m00-EVICT-dx256-p512",
        "kind": "EVICT",
        "delta": 256,
        "d": 512,
        "position": "mid",
        "kl_A": 0.0,
        "kl_B": 2.0 * TAU,
        "kl_C": 0.0,
        "kl_D": 10.0 * TAU,
    }
    pair.update(pair_kw)
    diag = {
        "case_id": pair["case_id"],
        "task_id": pair["task_id"],
        "kind": pair["kind"],
        "delta": pair["delta"],
        "d": pair["d"],
        "position": pair["position"],
        "w": 64,
        "kl": 4.0 * TAU,
    }
    diag.update(pair_kw.pop("diag", {}))
    return pair, diag


def _default_tau_head(tau: float = 0.5, overrides: dict | None = None, missing=()):
    out = {}
    for layer in REC_LAYERS:
        for head in range(HEADS):
            label = f"{layer}:{head}"
            if label in set(missing):
                continue
            entry = {"layer": layer, "head": head, "tau": tau, "undetermined": False}
            if overrides and label in overrides:
                ov = overrides[label]
                if ov == "undetermined":
                    entry = {"layer": layer, "head": head, "tau": None, "undetermined": True}
                elif isinstance(ov, dict):
                    entry.update(ov)
                else:
                    entry["tau"] = ov
            out[label] = entry
    return out


def _head_rows(
    high_heads,
    *,
    base_rel: float = 0.001,
    high_rel: float = 1.0,
    den: float = 2.0,
    rel_overrides: dict | None = None,
    den_overrides: dict | None = None,
    include_conv: bool = False,
):
    high = set(high_heads)
    rows = []
    for layer in REC_LAYERS:
        for head in range(HEADS):
            key = (layer, head)
            rel = high_rel if key in high else base_rel
            d = den
            if rel_overrides and key in rel_overrides:
                rel = rel_overrides[key]
            if den_overrides and key in den_overrides:
                d = den_overrides[key]
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    "rel": rel,
                    "den": d,
                    "num": rel * d,
                    "channel": "gdn",
                }
            )
    if include_conv:
        rows.extend(
            {"layer": l, "head": -1, "rel": 0.2, "den": den, "num": 0.2 * den, "channel": "conv"}
            for l in REC_LAYERS
        )
    return rows


def _make_h_inputs(
    top_sets: dict,
    *,
    tau_head: dict | None = None,
    den_floor: float = 1e-6,
    tau_kl: float = TAU,
    kl_c_overrides: dict | None = None,
    zero_overrides: dict | None = None,
    row_overrides: dict | None = None,
    include_conv: bool = False,
):
    head_groups = {}
    paired_kl_c = {}
    zero_ok = {}
    for kind in Rp.KINDS:
        for task in BASE_TASKS:
            zero_ok[(task, kind)] = True
            for dist in Rp.H_DISTANCES:
                high = top_sets.get((kind, task, dist), set())
                rel_ov, den_ov = {}, {}
                if row_overrides:
                    for (okind, otask, odist, layer, head), ov in row_overrides.items():
                        if (okind, otask, odist) == (kind, task, dist):
                            if "rel" in ov:
                                rel_ov[(layer, head)] = ov["rel"]
                            if "den" in ov:
                                den_ov[(layer, head)] = ov["den"]
                head_groups[(task, kind, dist)] = _head_rows(
                    high,
                    rel_overrides=rel_ov,
                    den_overrides=den_ov,
                    include_conv=include_conv,
                )
                paired_kl_c[(task, kind, dist)] = 0.02
    if kl_c_overrides:
        paired_kl_c.update(kl_c_overrides)
    if zero_overrides:
        zero_ok.update(zero_overrides)
    return (
        head_groups,
        paired_kl_c,
        tau_head if tau_head is not None else _default_tau_head(),
        den_floor,
        zero_ok,
        tau_kl,
    )


def _run_h(top_sets, **kwargs):
    args = _make_h_inputs(top_sets, **kwargs)
    return Rp.evaluate_heads(*args[:-1], tau_kl=args[-1], base_tasks=BASE_TASKS)


def _w_result(kind_scores: dict) -> dict:
    types = {}
    for kind in Rp.KINDS:
        score = int(kind_scores.get(kind, 0))
        tasks = BASE_TASKS[:score]
        types[kind] = {
            "qualifies": score >= 6,
            "score": score,
            "selected_window": 64 if score >= 6 else None,
            "support_task_ids": tasks,
            "support_case_ids": [f"m{i:02d}" for i in range(score)],
        }
    qualifies = any(v["qualifies"] for v in types.values())
    reasons = [] if qualifies else ["W 未达 6/10"]
    return {
        "branch": "W",
        "skipped_by_b2": False,
        "qualifies": qualifies,
        "types": types,
        "elimination_reason": "；".join(reasons) or None,
    }


def _h_result(kind_scores: dict) -> dict:
    types = {}
    for kind in Rp.KINDS:
        score = int(kind_scores.get(kind, 0))
        qualifies = score >= 6
        tasks = BASE_TASKS[:score]
        heads = []
        if qualifies:
            heads.append(
                {
                    "layer": 0,
                    "head": 0,
                    "formal_support_count": score,
                    "support_task_ids": tasks,
                    "candidate_rank": 1,
                }
            )
        types[kind] = {
            "qualifies": qualifies,
            "score": score,
            "formal_max_single_head": score,
            "formal_heads_ge6": 1 if qualifies else 0,
            "candidate_heads": heads,
        }
    qualifies = any(v["qualifies"] for v in types.values())
    reasons = [] if qualifies else ["H 最高单头未达 6/10"]
    return {
        "branch": "H",
        "qualifies": qualifies,
        "types": types,
        "elimination_reason": "；".join(reasons) or None,
    }


def _decision_fixture(w_scores, h_scores, *, budget_fits=True):
    w_res = _w_result(w_scores)
    h_res = _h_result(h_scores)
    budget = {
        "fits_budget": budget_fits,
        "remaining_hours": 10.0 if budget_fits else 0.1,
        "required_hours": 2.0,
    }
    noise_ctx = {
        "tau_kl": TAU,
        "den_floor": 1e-6,
        "floor": {"tau_kl": 1e-7, "tau_h": 1e-7, "den_floor": 1e-6},
        "tau_head": _default_tau_head(),
        "undetermined_heads": [],
    }
    return Rp._decision_doc(
        run_id="synthetic-run",
        seed=42,
        w_result=w_res,
        h_result=h_res,
        c_observation={"role": "external"},
        budget=budget,
        inputs={"b/smoke/noise.json": "0" * 64},
        noise_ctx=noise_ctx,
        source_sha={"noa_r0/repair.py": "1" * 64},
        provisional_plan={"marker": "plan"} if budget_fits else None,
    )


# --------------------------------------------------------------------------- 合成完整运行目录
def _build_full_run(run: Path, root: Path):
    """构造通过 A/B1/B2/B3/C 全部 D0 校验的隔离合成运行目录（不加载模型）。"""
    sources = U.hash_sources(
        root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
    )
    env = U.env_info()
    upstream = U.upstream_sha(Path.cwd() / "upstream" / "split-prefill") or "0" * 40

    # ---- A
    a = run / "a"
    a.mkdir(parents=True)
    (a / "config.yaml").write_text((root / "configs" / "4b.yaml").read_text())
    cfg_sha = U.sha256_file(a / "config.yaml")
    a_manifest = {
        "run_id": run.name,
        "seed": 42,
        "config": {"path": "configs/4b.yaml", "sha256": cfg_sha, "query_feed": "tokenwise"},
        "env": env,
        "model": {
            "name": "qwen35-4b",
            "hf_id": "models/qwen35-4b",
            "model_class": "Qwen3_5ForCausalLM",
            "text_model_class": "Qwen3_5TextModel",
            "dtype": "bfloat16",
            "num_attention_layers": 8,
            "num_recurrent_layers": 24,
        },
        "upstream": {"dir": "upstream/split-prefill", "sha": upstream},
        "shared_source_sha256": U.shared_file_hashes(root),
        "source_sha256": sources,
        "thresholds": {},
    }
    U.write_json(a / "manifest.json", a_manifest)
    a_checks = {"run_id": run.name, "pass": True, "timing": {"question_len": 30}}
    U.write_json(a / "checks.json", a_checks)
    (a / "upstream.txt").write_text(upstream + "\n")
    timing_cols = [
        "scenario", "history_len", "question_len", "continued_len", "generated_tokens",
        "mode", "prefill_s", "snapshot_s", "restore_s", "continue_s", "generate_s",
        "chunked_probe_s", "peak_mem_mb", "repeats",
    ]
    timing_rows = [
        {
            "scenario": "history_prefill", "history_len": length, "question_len": 30,
            "continued_len": 0, "generated_tokens": 0, "mode": "tokenwise",
            "prefill_s": 0.1, "snapshot_s": 0.001, "restore_s": 0.001, "continue_s": 0.1,
            "generate_s": 0.0, "chunked_probe_s": 0.05, "peak_mem_mb": 100.0, "repeats": 3,
        }
        for length in (256, 1024, 1088, 1280, 2048, 4096, 4864)
    ]
    U.write_csv(a / "timing.csv", timing_rows, timing_cols)
    a_status = {
        "status": "pass",
        "run_id": run.name,
        "feed": "tokenwise",
        "manifest_sha256": U.sha256_file(a / "manifest.json"),
        "checks_sha256": U.sha256_file(a / "checks.json"),
        "budget": {
            "matrix": {"hours": 1.0},
            "distance": {"hours": 0.5},
            "total_hours": 1.5,
            "available_hours": 40.0,
            "reserved_total_hours": 14.0,
        },
    }
    U.write_json(a / "status.json", a_status)
    a_ref = {
        "run_id": run.name,
        "status": "pass",
        "config_sha256": cfg_sha,
        "feed": "tokenwise",
        "manifest_sha256": a_status["manifest_sha256"],
        "checks_sha256": a_status["checks_sha256"],
    }

    # ---- B1
    smoke = run / "b" / "smoke"
    smoke.mkdir(parents=True)
    smoke_cases = [{"case_id": f"smoke-{i:02d}", "task_id": f"t{i:02d}"} for i in range(20)]
    U.write_jsonl(smoke / "cases.jsonl", smoke_cases)
    U.write_jsonl(
        smoke / "groups.jsonl",
        [{"case_id": f"smoke-{i:02d}", "group": g} for i in range(20) for g in ("A", "B", "C", "D")],
    )
    U.write_csv(smoke / "paired.csv", smoke_cases, ["case_id", "task_id"])
    raw_head_rows = {"same_text_chunking": [], "no_edit_restore": []}
    for source in ("same_text_chunking", "no_edit_restore"):
        for layer in REC_LAYERS:
            for head in range(HEADS):
                raw_head_rows[source].append(
                    {
                        "case_id": "smoke-00",
                        "source": source,
                        "layer": layer,
                        "head": head,
                        "num": 0.01,
                        "den": 2.0,
                        "rel": 0.005,
                    }
                )
    head_cols = ["case_id", "source", "layer", "head", "num", "den", "rel"]
    U.write_csv(smoke / "noise-heads.csv", raw_head_rows["same_text_chunking"], head_cols)
    U.write_csv(smoke / "noise-heads-no-edit.csv", raw_head_rows["no_edit_restore"], head_cols)
    tau_head, head_errors = Bm.recompute_tau_head(
        raw_head_rows["same_text_chunking"] + raw_head_rows["no_edit_restore"],
        REC_LAYERS,
        HEADS,
    )
    assert not head_errors
    conv_rows = [
        {
            "case_id": "smoke-00", "source": "same_text_chunking", "layer": layer,
            "head": -1, "num": 0.01, "den": 2.0, "rel": 0.005,
        }
        for layer in REC_LAYERS
    ]
    noise = {
        "tau_kl": TAU,
        "tau_head": tau_head,
        "undetermined_heads": [],
        "floor": {"tau_kl": 1e-7, "tau_h": 1e-7, "den_floor": 1e-6},
        "no_edit_observations": [{"case_id": "smoke-00", "kl": 0.0, "max_abs_diff": 0.0, "top1_mismatch": 0}],
        "cross_length_observations": {
            "cases": [{"case_id": "smoke-00", "structural_pass": True}],
            "structural_pass": True,
        },
        "same_text_chunking_observations": [
            {
                "design": "matrix", "case_id": "smoke-00", "kind": "EVICT",
                "kl": 0.0, "max_abs_diff": 0.0, "top1_mismatch": 0,
            }
        ],
        "same_text_chunking_conv": conv_rows,
        "raw_head_observations": [
            {
                "path": "b/smoke/noise-heads.csv",
                "source": "same_text_chunking",
                "rows": len(raw_head_rows["same_text_chunking"]),
                "sha256": U.sha256_file(smoke / "noise-heads.csv"),
            },
            {
                "path": "b/smoke/noise-heads-no-edit.csv",
                "source": "no_edit_restore",
                "rows": len(raw_head_rows["no_edit_restore"]),
                "sha256": U.sha256_file(smoke / "noise-heads-no-edit.csv"),
            },
        ],
        "errors": [],
    }
    U.write_json(smoke / "noise.json", noise)
    zero_cases = [
        {
            "case_id": "smoke-00", "prefix_kv_bitwise_unchanged": True, "no_rotation": True,
            "ab_max_abs": 0.0, "cd_max_abs": 0.0, "pass": True,
        }
    ]
    selfcheck = {
        "zero_distance_fork": {"cases": zero_cases, "pass": True},
        "cross_length": {"cases": [{"case_id": "smoke-00", "structural_pass": True}], "structural_pass": True},
    }
    b1_status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b1_smoke",
        "seed": 42,
        "counts": {
            "expected_cases": 20, "actual_cases": 20,
            "expected_group_records": 80, "actual_group_records": 80,
            "paired_rows": 20,
        },
        "a_run": a_ref,
        "inputs": {"cases_sha256": U.sha256_file(smoke / "cases.jsonl")},
        "hashes": {
            "groups_sha256": U.sha256_file(smoke / "groups.jsonl"),
            "paired_sha256": U.sha256_file(smoke / "paired.csv"),
        },
        "source_sha256": sources,
        "noise": {
            "tau_kl": TAU,
            "tau_head_heads": len(tau_head),
            "undetermined_heads": 0,
            "path": "b/smoke/noise.json",
            "sha256": U.sha256_file(smoke / "noise.json"),
            "raw_head_observations": noise["raw_head_observations"],
            "errors": [],
        },
        "selfcheck": selfcheck,
        "selfcheck_pass": True,
        "noise_pass": True,
        "timing": {"smoke_wall_seconds": 30.0, "smoke_wall_seconds_per_case": 1.5},
        "failures": [],
    }
    U.write_json(smoke / "status.json", b1_status)

    # ---- B2
    matrix = run / "b" / "matrix"
    matrix.mkdir(parents=True)
    mrows = []
    for ti in range(20):
        for kind in Rp.KINDS:
            for delta in (64, 256, 1024):
                for p_len, pos in ((128, "front"), (512, "mid"), (896, "back")):
                    mrows.append(
                        {
                            "task_id": f"t{ti:02d}",
                            "case_id": f"m{ti:02d}-{kind}-dx{delta}-p{p_len}",
                            "kind": kind,
                            "delta": delta,
                            "position": pos,
                            "d": 1024 - p_len,
                            "source": {"evidence": "suffix"},
                        }
                    )
    U.write_jsonl(matrix / "cases.jsonl", mrows)
    U.write_jsonl(
        matrix / "groups.jsonl",
        [{"case_id": c["case_id"], "group": g} for c in mrows for g in ("A", "B", "C", "D")],
    )
    b2_pair_cols = [
        "task_id", "case_id", "kind", "delta", "position", "d", "evidence", "gold", "stale",
        "kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B", "top1_C", "top1_D",
        "preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D",
        "kv_increment", "rec_increment", "joint_increment", "interaction",
    ]
    b2_paired = [
        {
            "task_id": c["task_id"], "case_id": c["case_id"], "kind": c["kind"],
            "delta": c["delta"], "position": c["position"], "d": c["d"],
            "evidence": "suffix", "gold": "1", "stale": "",
            "kl_A": 0.0, "kl_B": 0.001, "kl_C": 0.001, "kl_D": 0.001,
            "top1_A": 0, "top1_B": 0, "top1_C": 0, "top1_D": 0,
            "preferred_token_A": 1, "preferred_token_B": 1, "preferred_token_C": 1, "preferred_token_D": 1,
            "kv_increment": 0.001, "rec_increment": 0.001, "joint_increment": 0.001, "interaction": -0.001,
        }
        for c in mrows
    ]
    U.write_csv(matrix / "paired.csv", b2_paired, b2_pair_cols)
    window_cases = [
        c for c in mrows
        if int(c["task_id"][1:]) < 10 and c["delta"] == 256 and c["d"] == 512
    ]
    window_cols = [
        "case_id", "task_id", "kind", "delta", "d", "position", "w", "kl",
        "top1_mismatch", "preferred_token_id", "elapsed_s",
    ]
    window_rows = [
        {
            "case_id": c["case_id"], "task_id": c["task_id"], "kind": c["kind"],
            "delta": c["delta"], "d": c["d"], "position": c["position"], "w": w,
            "kl": 0.0, "top1_mismatch": 0, "preferred_token_id": 1, "elapsed_s": 0.01,
        }
        for c in window_cases for w in Rp.WINDOWS
    ]
    U.write_csv(matrix / "window-diagnostic.csv", window_rows, window_cols)
    U.write_csv(matrix / "summary.csv", [{"scope": "all"}], ["scope"])
    strata = {}
    for c in mrows:
        key = f"{c['kind']}-dx{c['delta']}-{c['position']}"
        strata[key] = strata.get(key, 0) + 1
    b2_status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b2_matrix",
        "seed": 42,
        "counts": {
            "expected_cases": 360, "actual_cases": 360,
            "expected_group_records": 1440, "actual_group_records": 1440,
            "paired_rows": 360, "window_diagnostic_rows": 40,
        },
        "strata": strata,
        "strata_ok": True,
        "evidence": "suffix",
        "a_run": a_ref,
        "b1": {
            "run_id": run.name,
            "status_sha256": U.sha256_file(smoke / "status.json"),
            "noise_sha256": U.sha256_file(smoke / "noise.json"),
            "cases_sha256": b1_status["inputs"]["cases_sha256"],
        },
        "noise_sha256": U.sha256_file(smoke / "noise.json"),
        "tau_kl_frozen": TAU,
        "inputs": {"cases_sha256": U.sha256_file(matrix / "cases.jsonl")},
        "hashes": {
            "groups_sha256": U.sha256_file(matrix / "groups.jsonl"),
            "paired_sha256": U.sha256_file(matrix / "paired.csv"),
            "window_sha256": U.sha256_file(matrix / "window-diagnostic.csv"),
            "summary_sha256": U.sha256_file(matrix / "summary.csv"),
        },
        "source_sha256": sources,
        "wall_seconds": 60.0,
        "failures": [],
    }
    U.write_json(matrix / "status.json", b2_status)

    # ---- B3
    dist = run / "b" / "distance"
    dist.mkdir(parents=True)
    d_cases = []
    for kind in Rp.KINDS:
        for ti in range(10):
            for d in Bm.Bcases.DISTANCE_DS:
                d_cases.append(
                    {
                        "task_id": f"t{ti:02d}",
                        "case_id": f"dist-t{ti:02d}-{kind}-d{d}",
                        "kind": kind,
                        "delta": 256,
                        "position": "mid",
                        "d": d,
                        "source": {"evidence": "prefix"},
                    }
                )
    U.write_jsonl(dist / "cases.jsonl", d_cases)
    U.write_jsonl(
        dist / "groups.jsonl",
        [{"case_id": c["case_id"], "group": g} for c in d_cases for g in ("A", "B", "C", "D")],
    )
    b3_pair_cols = [
        "task_id", "case_id", "kind", "delta", "position", "d", "evidence", "gold", "stale",
        "kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B", "top1_C", "top1_D",
        "preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D",
        "kv_increment", "rec_increment", "joint_increment", "interaction",
        "cross_len_ab_kl", "cross_len_cd_kl", "cross_len_ab_max_abs", "cross_len_cd_max_abs",
    ]
    b3_paired = [
        {
            "task_id": c["task_id"], "case_id": c["case_id"], "kind": c["kind"],
            "delta": c["delta"], "position": c["position"], "d": c["d"],
            "evidence": "prefix", "gold": "1", "stale": "",
            "kl_A": 0.0, "kl_B": 0.0, "kl_C": 0.0, "kl_D": 0.0,
            "top1_A": 0, "top1_B": 0, "top1_C": 0, "top1_D": 0,
            "preferred_token_A": 1, "preferred_token_B": 1, "preferred_token_C": 1, "preferred_token_D": 1,
            "kv_increment": 0.0, "rec_increment": 0.0, "joint_increment": 0.0, "interaction": 0.0,
            "cross_len_ab_kl": 0.0 if c["d"] == 0 else "",
            "cross_len_cd_kl": 0.0 if c["d"] == 0 else "",
            "cross_len_ab_max_abs": 0.0 if c["d"] == 0 else "",
            "cross_len_cd_max_abs": 0.0 if c["d"] == 0 else "",
        }
        for c in d_cases
    ]
    U.write_csv(dist / "paired.csv", b3_paired, b3_pair_cols)
    state_cols = ["case_id", "task_id", "kind", "distance", "channel", "layer", "head", "num", "den", "rel"]
    with open(dist / "states.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=state_cols)
        writer.writeheader()
        for c in d_cases:
            for layer in REC_LAYERS:
                for head in range(HEADS):
                    rel = 0.001 + ((layer * 32 + head) % 701) / 1000.0
                    writer.writerow(
                        {
                            "case_id": c["case_id"], "task_id": c["task_id"], "kind": c["kind"],
                            "distance": c["d"], "channel": "gdn", "layer": layer, "head": head,
                            "num": rel * 2.0, "den": 2.0, "rel": rel,
                        }
                    )
                writer.writerow(
                    {
                        "case_id": c["case_id"], "task_id": c["task_id"], "kind": c["kind"],
                        "distance": c["d"], "channel": "conv", "layer": layer, "head": -1,
                        "num": 0.4, "den": 2.0, "rel": 0.2,
                    }
                )
    aux = {
        "summary.csv": "scope,subset\nall,all\n",
        "curve.csv": "kind,d\nEVICT,0\n",
        "states-heatmap.csv": "kind,d,layer,head\n",
        "states-ranks.csv": "kind,task_id,layer,head\n",
        "conv-summary.csv": "kind,d,layer\n",
    }
    for name, text in aux.items():
        (dist / name).write_text(text, encoding="utf-8")
    b3_status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b3_distance",
        "seed": 42,
        "distances": list(Bm.Bcases.DISTANCE_DS),
        "per_kind": 10,
        "counts": {
            "expected_cases": 100, "actual_cases": 100,
            "expected_group_records": 400, "actual_group_records": 400,
            "paired_rows": 100, "expected_state_records": 79200, "actual_state_records": 79200,
        },
        "evidence": "prefix",
        "tau_kl_frozen": TAU,
        "a_run": a_ref,
        "b2": {
            "run_id": run.name,
            "status_sha256": U.sha256_file(matrix / "status.json"),
            "cases_sha256": U.sha256_file(matrix / "cases.jsonl"),
            "noise_sha256": U.sha256_file(smoke / "noise.json"),
        },
        "cross_length_d0_affected": [],
        "cross_length_d0_note": "synthetic",
        "noise_sha256": U.sha256_file(smoke / "noise.json"),
        "inputs": {"cases_sha256": U.sha256_file(dist / "cases.jsonl")},
        "hashes": {
            "cases_sha256": U.sha256_file(dist / "cases.jsonl"),
            "groups_sha256": U.sha256_file(dist / "groups.jsonl"),
            "paired_sha256": U.sha256_file(dist / "paired.csv"),
            "summary_sha256": U.sha256_file(dist / "summary.csv"),
            "curve_sha256": U.sha256_file(dist / "curve.csv"),
            "heatmap_sha256": U.sha256_file(dist / "states-heatmap.csv"),
            "ranks_sha256": U.sha256_file(dist / "states-ranks.csv"),
            "conv_summary_sha256": U.sha256_file(dist / "conv-summary.csv"),
            "states_sha256": U.sha256_file(dist / "states.csv"),
        },
        "source_sha256": sources,
        "wall_seconds": 60.0,
        "failures": [],
    }
    U.write_json(dist / "status.json", b3_status)

    # ---- C
    c = run / "c"
    c.mkdir(parents=True)
    precheck = {"run_id": run.name, "seed": 42, "synthetic": True}
    U.write_json(c / "precheck.json", precheck)
    hypotheses_text = "# synthetic hypotheses\n"
    (c / "hypotheses.md").write_text(hypotheses_text, encoding="utf-8")
    U.write_jsonl(c / "labels.jsonl", [{"synthetic": i} for i in range(30)])
    (c / "excluded.csv").write_text("case_id,reason\n", encoding="utf-8")
    explore, holdout = [], []
    classes = [
        ("EVICT", "redundant"),
        ("RETRACT", "clean"),
        ("RETRACT", "coupled"),
    ]
    oi = 0
    for kind, subtype in classes:
        for j in range(8):
            explore.append(
                {
                    "case_id": f"c-ev-{oi:02d}", "task_id": f"task-ev-{oi:02d}",
                    "split": "explore", "kind": kind, "subtype": subtype,
                    "delta": 100, "d": 512, "position": "front",
                }
            )
            oi += 1
        for j in range(2):
            idx = len(holdout)
            holdout.append(
                {
                    "case_id": f"c-hold-{idx:02d}", "task_id": f"task-hold-{idx:02d}",
                    "split": "holdout", "kind": kind, "subtype": subtype,
                    "delta": 100, "d": 512, "position": "front",
                }
            )
    U.write_jsonl(c / "explore.jsonl", explore)
    U.write_jsonl(c / "holdout.jsonl", holdout)
    U.write_jsonl(
        c / "groups.jsonl",
        [{"case_id": row["case_id"], "group": g} for row in explore for g in ("A", "B", "C", "D")],
    )
    c_pair_cols = [
        "task_id", "case_id", "kind", "subtype", "delta", "d", "position",
        "kl_A", "kl_B", "kl_C", "kl_D",
        "correct_A", "correct_B", "correct_C", "correct_D",
        "stale_hit_A", "stale_hit_B", "stale_hit_C", "stale_hit_D",
    ]
    c_paired = [
        {
            "task_id": row["task_id"], "case_id": row["case_id"], "kind": row["kind"],
            "subtype": row["subtype"], "delta": row["delta"], "d": row["d"],
            "position": row["position"],
            "kl_A": 0.0, "kl_B": 0.001, "kl_C": 0.001, "kl_D": 0.002,
            "correct_A": 1, "correct_B": 1, "correct_C": 1, "correct_D": 1,
            "stale_hit_A": "", "stale_hit_B": "", "stale_hit_C": 0, "stale_hit_D": 0,
        }
        for row in explore
    ]
    U.write_csv(c / "paired.csv", c_paired, c_pair_cols)
    U.write_csv(c / "metrics.csv", [{"scope": "all", "subset": "all", "n_cases": 24}], ["scope", "subset", "n_cases"])
    by_class = {
        "EVICT/redundant": {"n": 10, "explore": 8, "holdout": 2},
        "RETRACT/clean": {"n": 10, "explore": 8, "holdout": 2},
        "RETRACT/coupled": {"n": 10, "explore": 8, "holdout": 2},
    }
    c_manifest = {
        "run_id": run.name,
        "seed": 42,
        "counts": {
            "labels_input": 30, "excluded": 0, "valid": 30, "explore": 24, "holdout": 6,
            "by_class": by_class,
        },
        "expected": {
            "explore_cases": 24, "explore_group_records": 96,
            "explore_paired_rows": 24, "holdout_predictions": 0,
        },
        "hashes": {
            "precheck": {"path": "c/precheck.json", "sha256": U.sha256_file(c / "precheck.json")},
            "hypotheses": {"path": "c/hypotheses.md", "sha256": U.sha256_file(c / "hypotheses.md")},
            "hypotheses_text_sha256": T.sha256_text(hypotheses_text),
            "labels": {"path": "c/labels.jsonl", "sha256": U.sha256_file(c / "labels.jsonl")},
            "explore": {"path": "c/explore.jsonl", "sha256": U.sha256_file(c / "explore.jsonl")},
            "holdout": {"path": "c/holdout.jsonl", "sha256": U.sha256_file(c / "holdout.jsonl")},
            "excluded": {"path": "c/excluded.csv", "sha256": U.sha256_file(c / "excluded.csv")},
        },
        "source_sha256": sources,
        "frozen_config": {"max_new_tokens": 32, "prompt_suffix": "只回答值。"},
        "scale": {"default": True, "non_default": False},
    }
    U.write_json(c / "manifest.json", c_manifest)
    c_status = {
        "status": "pass",
        "run_id": run.name,
        "counts": {
            "explore_cases": 24, "group_records": 96, "paired_rows": 24,
            "holdout_cases": 6, "holdout_predictions": 0,
        },
        "max_new_tokens": 32,
        "failures": [],
        "checks": {
            "source_traceability": True,
            "split_no_leakage": True,
            "counts_and_pairing": True,
            "holdout_predictions": 0,
            "diagnostic_columns_present": True,
        },
        "metric_recomputation": {"pass": True, "mismatches": []},
        "scoring_worked_example": {"pass": True},
        "hashes": {
            "manifest": U.sha256_file(c / "manifest.json"),
            "explore": U.sha256_file(c / "explore.jsonl"),
            "holdout": U.sha256_file(c / "holdout.jsonl"),
            "groups": U.sha256_file(c / "groups.jsonl"),
            "paired": U.sha256_file(c / "paired.csv"),
            "metrics": U.sha256_file(c / "metrics.csv"),
        },
        "wall_seconds": 60.0,
    }
    U.write_json(c / "status.json", c_status)

    # ---- report.md
    (run / "report.md").write_text(
        "\n".join(
            [
                "# Synthetic report",
                "<!-- begin:A -->",
                "<!-- begin:B -->",
                "<!-- begin:B2 -->",
                "<!-- begin:B3 -->",
                "<!-- begin:C -->",
                "## C · R0-C 真实轨迹验证",
                "synthetic",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


class TestD0PureLogic(unittest.TestCase):
    def test_w_threshold_6_pass_and_5_fail_strict_conditions(self):
        support = {("EVICT", 64): set(BASE_TASKS[:6]), ("RETRACT", 64): set(BASE_TASKS[:5])}
        pairs, diags = _make_w_inputs(support)
        res = Rp.evaluate_windows(pairs, diags, TAU, base_tasks=BASE_TASKS)
        self.assertTrue(res["types"]["EVICT"]["qualifies"])
        self.assertEqual(res["types"]["EVICT"]["score"], 6)
        self.assertEqual(res["types"]["EVICT"]["selected_window"], 64)
        self.assertEqual(res["types"]["EVICT"]["support_task_ids"], BASE_TASKS[:6])
        self.assertFalse(res["types"]["RETRACT"]["qualifies"])
        self.assertEqual(res["types"]["RETRACT"]["windows"]["64"]["support_count"], 5)

        # 严格大于：等于 τKL 的每一项都不得计票（用二进制可精确表示的 tau=0.25）
        exact_tau = 0.25
        for field, key in (
            ("kl_B", "E_B_gt_tau"),
            ("kl_D", "E_D_gt_tau"),
            ("kl_C", "E_D_minus_E_C_gt_tau"),
        ):
            pair, diag = _pair_and_diag(
                kl_B=0.5, kl_C=0.0, kl_D=2.5, diag={"kl": 1.0}
            )
            if key == "E_D_minus_E_C_gt_tau":
                pair["kl_C"] = 2.25  # E_D - E_C == tau
            else:
                pair[field] = exact_tau
            vote = Rp.evaluate_window_vote(pair, diag, exact_tau)
            self.assertFalse(vote["support"])
            self.assertIn(key, vote["failed_conditions"])

        # E_D - E_w == tau 不得计票；>= E_D/2 等号在其余条件满足时可计票
        pair, diag = _pair_and_diag(kl_B=0.5, kl_C=0.0, kl_D=2.5, diag={"kl": 2.25})
        vote = Rp.evaluate_window_vote(pair, diag, exact_tau)
        self.assertFalse(vote["support"])
        self.assertIn("E_D_minus_E_w_gt_tau", vote["failed_conditions"])
        diag["kl"] = 1.25  # E_D - E_w == E_D/2 = 1.25 > tau
        vote = Rp.evaluate_window_vote(pair, diag, exact_tau)
        self.assertTrue(vote["support"])
        self.assertTrue(vote["conditions"]["E_D_minus_E_w_ge_half_E_D"])

        # d <= w、仅短距偏差、无恢复空间、仅噪声量级改善均不得计票
        pair, diag = _pair_and_diag(d=64)
        diag["w"] = 64
        self.assertIn("d_gt_w", Rp.evaluate_window_vote(pair, diag, TAU)["failed_conditions"])
        pair, diag = _pair_and_diag(kl_B=0.5, kl_C=2.25, kl_D=2.5, diag={"kl": 1.25})
        self.assertIn(
            "E_D_minus_E_C_gt_tau",
            Rp.evaluate_window_vote(pair, diag, exact_tau)["failed_conditions"],
        )
        pair, diag = _pair_and_diag(kl_B=0.5, kl_C=0.0, kl_D=2.5, diag={"kl": 2.4})
        v = Rp.evaluate_window_vote(pair, diag, exact_tau)
        self.assertFalse(v["support"])
        self.assertIn("E_D_minus_E_w_gt_tau", v["failed_conditions"])

    def test_w_both_windows_select_smaller_and_skip(self):
        support = {("EVICT", 64): set(BASE_TASKS[:6]), ("EVICT", 256): set(BASE_TASKS[:7])}
        pairs, diags = _make_w_inputs(support)
        res = Rp.evaluate_windows(pairs, diags, TAU, base_tasks=BASE_TASKS)
        ev = res["types"]["EVICT"]
        self.assertTrue(ev["windows"]["64"]["qualifies_min6"])
        self.assertTrue(ev["windows"]["256"]["qualifies_min6"])
        self.assertEqual(ev["selected_window"], 64)  # 两档都达标取较小 w，即使 256 票更多
        self.assertEqual(ev["score"], 6)
        self.assertEqual(ev["support_task_ids"], BASE_TASKS[:6])
        # 仅 w=256 达标
        support = {("EVICT", 256): set(BASE_TASKS[:6])}
        pairs, diags = _make_w_inputs(support)
        res = Rp.evaluate_windows(pairs, diags, TAU, base_tasks=BASE_TASKS)
        self.assertEqual(res["types"]["EVICT"]["selected_window"], 256)
        self.assertEqual(res["types"]["EVICT"]["score"], 6)
        # B2 主动跳过诊断：W 不参选
        skipped = Rp.evaluate_windows(pairs, diags, TAU, base_tasks=BASE_TASKS, skipped_by_b2=True)
        self.assertTrue(skipped["skipped_by_b2"])
        self.assertFalse(skipped["qualifies"])
        self.assertEqual(skipped["types"], {})
        self.assertTrue(Rp._declared_window_skip({"window_diagnostic_skipped": True}))
        self.assertTrue(
            Rp._declared_window_skip({"window_diagnostic": {"skipped": True}})
        )
        self.assertFalse(
            Rp._declared_window_skip({"counts": {"window_diagnostic_rows": 0}})
        )

    def test_w_duplicate_missing_or_mismatch_rejected(self):
        support = {("EVICT", 64): set(BASE_TASKS[:6])}
        pairs, diags = _make_w_inputs(support)
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.evaluate_windows(pairs, diags[:-1], TAU, base_tasks=BASE_TASKS)
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.evaluate_windows(pairs, diags + [diags[0]], TAU, base_tasks=BASE_TASKS)
        bad = [dict(d) for d in diags]
        bad[0]["task_id"] = "t09"
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.evaluate_windows(pairs, bad, TAU, base_tasks=BASE_TASKS)
        bad = [dict(d) for d in diags]
        bad[0]["delta"] = 64
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.evaluate_windows(pairs, bad, TAU, base_tasks=BASE_TASKS)
        bad_pair = [dict(p) for p in pairs]
        bad_pair[0]["kl_B"] = float("nan")
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.evaluate_windows(bad_pair, diags, TAU, base_tasks=BASE_TASKS)

    def test_h_top39_tie_order_and_conv_excluded(self):
        rows = _head_rows(set(), base_rel=1.0, include_conv=True)
        ordered, k = Rp.rank_top5_heads(rows, "tie")
        self.assertEqual(k, 39)
        self.assertEqual(len(ordered), 768)
        expected_first = sorted(
            ((layer, head) for layer in REC_LAYERS for head in range(HEADS)),
            key=lambda x: (x[0], x[1]),
        )[:39]
        self.assertEqual(
            [(r["layer"], r["head"]) for r in ordered[:39]], expected_first
        )
        self.assertNotIn(-1, [r["head"] for r in ordered])
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.rank_top5_heads([r for r in rows if not (r["layer"] == 0 and r["head"] == 0)], "missing")
        dup = list(rows) + [dict(rows[0])]
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.rank_top5_heads(dup, "dup")

    def test_h_intersection_before_filter_and_filter_boundaries(self):
        target = TARGET
        outside = OUTSIDE
        first39 = ALL_HEAD_KEYS[:39]
        assert target not in first39 and outside not in first39
        high39 = set(first39[:38]) | {target}
        top = {("EVICT", "t00", 1024): high39, ("EVICT", "t00", 4096): high39}
        tau_head = _default_tau_head(0.5)
        # target 在 1024 分母等于下限被排除；outside 相对差 > tauH 但不在交集，不得补足
        row_over = {
            ("EVICT", "t00", 1024, target[0], target[1]): {"den": 1e-6},
            ("EVICT", "t00", 1024, outside[0], outside[1]): {"rel": 0.9},
            ("EVICT", "t00", 4096, outside[0], outside[1]): {"rel": 0.9},
        }
        res = _run_h(top, tau_head=tau_head, row_overrides=row_over)
        details = [d for d in res["types"]["EVICT"]["details"] if d["task_id"] == "t00"]
        target_detail = next(d for d in details if (d["layer"], d["head"]) == target)
        self.assertTrue(target_detail["in_intersection"])
        self.assertFalse(target_detail["filter_pass"])
        self.assertIn("den_1024_gt_floor", target_detail["failed_filter_conditions"])
        self.assertFalse(any((d["layer"], d["head"]) == outside for d in details))
        summary = {(r["layer"], r["head"]): r for r in res["types"]["EVICT"]["head_summary"]}
        self.assertEqual(summary[target]["raw_intersection_count"], 1)
        self.assertEqual(summary[target]["filtered_count"], 0)
        self.assertNotIn(outside, summary)

        # rel == tauH 被排除（严格大于）；den == floor 两档任一等号排除；不可判定噪声排除
        for overrides, expected_fail in (
            ({"rel": 0.5}, "rel_1024_gt_tau"),
            ({"rel": 0.5}, "rel_4096_gt_tau"),
            ({"den": 1e-6}, "den_1024_gt_floor"),
            ({"den": 1e-6}, "den_4096_gt_floor"),
        ):
            task_top = {("EVICT", "t00", 1024): {target}, ("EVICT", "t00", 4096): {target}}
            ro = {}
            if "rel" in overrides:
                ro[("EVICT", "t00", 1024, target[0], target[1])] = {"rel": overrides["rel"]}
                if expected_fail == "rel_4096_gt_tau":
                    ro[("EVICT", "t00", 1024, target[0], target[1])] = {"rel": 1.0}
                    ro[("EVICT", "t00", 4096, target[0], target[1])] = {"rel": overrides["rel"]}
            else:
                ro[("EVICT", "t00", 1024, target[0], target[1])] = {"den": overrides["den"]}
                if expected_fail == "den_4096_gt_floor":
                    ro[("EVICT", "t00", 1024, target[0], target[1])] = {"den": 2.0}
                    ro[("EVICT", "t00", 4096, target[0], target[1])] = {"den": overrides["den"]}
            r = _run_h(task_top, tau_head=tau_head, row_overrides=ro)
            d = next(
                x
                for x in r["types"]["EVICT"]["details"]
                if x["task_id"] == "t00" and (x["layer"], x["head"]) == target
            )
            self.assertFalse(d["filter_pass"])
            self.assertIn(expected_fail, d["failed_filter_conditions"])
        r = _run_h(
            {("EVICT", "t00", 1024): {target}, ("EVICT", "t00", 4096): {target}},
            tau_head=_default_tau_head(overrides={f"{target[0]}:{target[1]}": "undetermined"}),
        )
        d = next(
            x
            for x in r["types"]["EVICT"]["details"]
            if x["task_id"] == "t00" and (x["layer"], x["head"]) == target
        )
        self.assertFalse(d["filter_pass"])
        self.assertIn("noise_determined", d["failed_filter_conditions"])

    def test_h_output_kl_uses_both_kl_c_and_zero_condition(self):
        target = TARGET
        top = {
            ("EVICT", f"t{i:02d}", dist): {target}
            for i in range(5)
            for dist in Rp.H_DISTANCES
        }
        kl_over = {
            ("t00", "EVICT", 1024): 0.02,
            ("t00", "EVICT", 4096): 0.02,
            ("t01", "EVICT", 1024): TAU,  # 等号不超阈
            ("t01", "EVICT", 4096): 0.02,
            ("t02", "EVICT", 1024): 0.02,
            ("t02", "EVICT", 4096): 0.005,  # 单档不超阈
            ("t03", "EVICT", 1024): 0.02,
            ("t03", "EVICT", 4096): 0.02,
            ("t04", "EVICT", 1024): 0.02,
            ("t04", "EVICT", 4096): 0.02,
        }
        res = _run_h(top, kl_c_overrides=kl_over, zero_overrides={("t03", "EVICT"): False})
        summary = next(
            r for r in res["types"]["EVICT"]["head_summary"] if (r["layer"], r["head"]) == target
        )
        self.assertEqual(summary["raw_intersection_count"], 5)
        self.assertEqual(summary["filtered_count"], 5)
        self.assertEqual(summary["formal_support_count"], 2)  # t00 与 t04
        self.assertEqual(summary["support_task_ids"], ["t00", "t04"])
        details = {
            d["task_id"]: d for d in res["types"]["EVICT"]["details"] if (d["layer"], d["head"]) == target
        }
        self.assertFalse(details["t01"]["output_kl_ok"])
        self.assertFalse(details["t02"]["output_kl_ok"])
        self.assertFalse(details["t03"]["zero_distance_ok"])
        self.assertTrue(details["t00"]["formal_vote"])
        self.assertEqual(res["types"]["EVICT"]["formal_max_single_head"], 2)
        self.assertFalse(res["types"]["EVICT"]["qualifies"])

    def test_h_max8_and_score_does_not_merge_heads(self):
        # 9 个头均获 6 个任务支持，只保留按支持数/层/头排序的前 8 个
        nine = NINE_HEADS
        top = {}
        for i in range(6):
            for dist in Rp.H_DISTANCES:
                top[("EVICT", f"t{i:02d}", dist)] = set(nine)
        res = _run_h(top)
        ev = res["types"]["EVICT"]
        self.assertTrue(ev["qualifies"])
        self.assertEqual(ev["score"], 6)
        self.assertEqual(ev["qualifying_heads_total"], 9)
        self.assertEqual(len(ev["candidate_heads"]), 8)
        selected = [(h["layer"], h["head"]) for h in ev["candidate_heads"]]
        self.assertEqual(selected, nine[:8])
        self.assertNotIn(nine[8], selected)
        self.assertEqual(ev["candidate_heads"][0]["candidate_rank"], 1)

        # 两个头各 6 个任务支持，并集 10：分数仍为 6，不合并任务集合
        h1, h2 = nine[0], nine[1]
        top = {}
        for i in range(10):
            for dist in Rp.H_DISTANCES:
                heads = set()
                if i < 6:
                    heads.add(h1)
                if i >= 4:
                    heads.add(h2)
                top[("EVICT", f"t{i:02d}", dist)] = heads
        res = _run_h(top)
        ev = res["types"]["EVICT"]
        self.assertTrue(ev["qualifies"])
        self.assertEqual(ev["score"], 6)
        summary = {(r["layer"], r["head"]): r for r in ev["head_summary"]}
        self.assertEqual(summary[h1]["formal_support_count"], 6)
        self.assertEqual(summary[h2]["formal_support_count"], 6)
        self.assertEqual(len(set(summary[h1]["support_task_ids"]) | set(summary[h2]["support_task_ids"])), 10)
        # 5 个任务支持仍不得入选
        top5 = {
            ("EVICT", f"t{i:02d}", dist): {h1}
            for i in range(5)
            for dist in Rp.H_DISTANCES
        }
        res5 = _run_h(top5)
        self.assertFalse(res5["types"]["EVICT"]["qualifies"])
        self.assertEqual(res5["types"]["EVICT"]["formal_max_single_head"], 5)

    def test_h_missing_threshold_and_state_errors(self):
        target = TARGET
        top = {("EVICT", "t00", 1024): {target}, ("EVICT", "t00", 4096): {target}}
        with self.assertRaises(Rp.RepairInvalidError):
            _run_h(top, tau_head=_default_tau_head(missing=[f"{target[0]}:{target[1]}"]))
        # Conv 混入被排除，仍可正常计算
        res = _run_h(top, include_conv=True)
        self.assertTrue(res["types"]["EVICT"]["head_summary"])
        # 重复/缺失层头在纯计算中拒绝
        rows = _head_rows(set())
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.rank_top5_heads(rows[:-1], "missing")
        with self.assertRaises(Rp.RepairInvalidError):
            Rp.rank_top5_heads(rows + [dict(rows[0])], "dup")

    def test_final_selection_tie_rules_and_provisional_plan(self):
        # H=6 且 W=7：选 W
        best, _ = Rp.choose_selection(_w_result({"EVICT": 7}), _h_result({"EVICT": 6}))
        self.assertEqual((best["branch"], best["kind"], best["score"]), ("W", "EVICT", 7))
        # 同分先 W（即使 H 是 EVICT、W 是 RETRACT）
        best, _ = Rp.choose_selection(_w_result({"RETRACT": 7}), _h_result({"EVICT": 7}))
        self.assertEqual((best["branch"], best["kind"]), ("W", "RETRACT"))
        # 同分支同分按 EVICT 先于 RETRACT
        best, _ = Rp.choose_selection(_w_result({"EVICT": 7, "RETRACT": 7}), _h_result({}))
        self.assertEqual((best["branch"], best["kind"]), ("W", "EVICT"))
        best, _ = Rp.choose_selection(_w_result({}), _h_result({"EVICT": 6, "RETRACT": 6}))
        self.assertEqual((best["branch"], best["kind"]), ("H", "EVICT"))
        # 双线索均不足 6：无候选
        best, ranked = Rp.choose_selection(_w_result({"EVICT": 5}), _h_result({"RETRACT": 5}))
        self.assertIsNone(best)
        self.assertEqual(ranked, [])

        # provisional 决策：不标记 selected/completed、保留计划、prototype_executed=False
        decision, status, best = _decision_fixture({"EVICT": 7}, {"EVICT": 6}, budget_fits=True)
        self.assertEqual(decision["decision"], "provisional")
        self.assertTrue(decision["allows_prototype"])
        self.assertFalse(decision["prototype_executed"])
        self.assertTrue(decision["pending_independent_acceptance"])
        self.assertEqual(status["status"], "provisional")
        self.assertEqual(best["branch"], "W")
        self.assertEqual(decision["provisional_plan"], {"marker": "plan"})
        self.assertNotIn(decision["decision"], ("selected", "completed"))
        self.assertNotIn(status["status"], ("selected", "completed"))

        # 双线索失败 skipped；预算不足 skipped
        decision, status, best = _decision_fixture({"EVICT": 5}, {"RETRACT": 5})
        self.assertEqual(decision["decision"], "skipped")
        self.assertFalse(decision["allows_prototype"])
        self.assertIsNone(best)
        self.assertEqual(status["status"], "skipped")
        self.assertTrue(any("未达 6/10" in r for r in decision["reasons"]))
        decision, status, best = _decision_fixture({"EVICT": 7}, {}, budget_fits=False)
        self.assertEqual(decision["decision"], "skipped")
        self.assertFalse(decision["allows_prototype"])
        self.assertTrue(any("剩余机时不足" in r for r in decision["reasons"]))
        self.assertEqual(status["status"], "skipped")

    def test_provisional_plan_lists_controls_and_budget(self):
        b2_pairs = [
            {
                "task_id": f"t{i:02d}", "case_id": f"m{i:02d}-{kind}-dx256-p{p}",
                "kind": kind, "delta": 256, "d": 1024 - int(p), "position": pos,
            }
            for i in range(20)
            for kind in Rp.KINDS
            for p, pos in ((128, "front"), (512, "mid"), (896, "back"))
        ]
        b3_pairs = [
            {
                "task_id": f"t{i:02d}", "case_id": f"dist-t{i:02d}-{kind}-d{d}",
                "kind": kind, "d": d,
            }
            for i in range(10)
            for kind in Rp.KINDS
            for d in Bm.Bcases.DISTANCE_DS
        ]
        explore = [
            {"task_id": f"task-{i:02d}", "case_id": f"c-{i:02d}",
             "kind": "EVICT" if i < 8 else "RETRACT",
             "subtype": "redundant" if i < 8 else ("clean" if i < 16 else "coupled")}
            for i in range(24)
        ]
        budget = {"fits_budget": True, "minimal_control_cases": 24}
        w_best = {"branch": "W", "kind": "EVICT", "score": 6, "window": 64,
                  "support_task_ids": BASE_TASKS[:6], "support_case_ids": ["m00", "m01"]}
        plan_w = Rp._provisional_plan(w_best, b2_pairs, b3_pairs, explore, 42, budget)
        self.assertEqual(plan_w["controls"][0]["n"], 18)
        self.assertTrue(all(t in {"t10", "t11", "t12"} for t in plan_w["controls"][0]["task_ids"]))
        self.assertEqual(len(plan_w["controls"][0]["case_ids"]), 18)
        self.assertEqual(plan_w["controls"][1]["n"], 6)
        self.assertEqual(plan_w["window"], 64)

        h_best = {
            "branch": "H", "kind": "EVICT", "score": 6,
            "support_task_ids": BASE_TASKS[:6],
            "candidate_heads": [{"layer": 0, "head": 0, "formal_support_count": 6,
                                 "support_task_ids": BASE_TASKS[:6]}],
        }
        plan_h = Rp._provisional_plan(h_best, b2_pairs, b3_pairs, explore, 42, budget)
        self.assertEqual(plan_h["controls"][0]["n"], 30)
        self.assertEqual(plan_h["controls"][0]["task_ids"], ["t00", "t01", "t02"])
        self.assertEqual(len(plan_h["controls"][0]["case_ids"]), 30)
        self.assertEqual(plan_h["heads"][0]["layer"], 0)

    def test_budget_assessment(self):
        a_status = {"budget": {"available_hours": 40.0}}
        b1 = {"timing": {"smoke_wall_seconds": 30.0, "smoke_wall_seconds_per_case": 1.5}}
        b2 = {"wall_seconds": 60.0}
        b3 = {"wall_seconds": 60.0}
        c_status = {"wall_seconds": 60.0}
        b = Rp.assess_budget(a_status, b1, b2, b3, c_status, 24, "W")
        self.assertAlmostEqual(b["remaining_hours"], 40.0 - 210.0 / 3600.0, places=12)
        self.assertEqual(b["minimal_control_cases"], 24)
        self.assertEqual(b["minimal_control_branch_cases"], 18)
        self.assertAlmostEqual(
            b["required_hours"], 24 * max(1.5, 60.0 / 24) * 4 * 3 / 3600.0, places=12
        )
        self.assertTrue(b["fits_budget"])
        bh = Rp.assess_budget(a_status, b1, b2, b3, c_status, 24, "H")
        self.assertEqual(bh["minimal_control_cases"], 36)
        self.assertGreater(bh["required_hours"], b["required_hours"])
        a_low = {"budget": {"available_hours": 0.001}}
        low = Rp.assess_budget(a_low, b1, b2, b3, c_status, 24, "W")
        self.assertFalse(low["fits_budget"])


class TestD0SyntheticRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = fixtures.RESEARCH_ROOT
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name) / "base" / "run"
        _build_full_run(cls.base, cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _copy(self, target: Path) -> Path:
        run = target / "run"
        shutil.copytree(self.base, run)
        return run

    def test_full_select_skipped_outputs_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy(Path(tmp))
            rc = Rp.run_select(str(run), str(self.root), seed=42)
            self.assertEqual(rc, 0)
            d = run / "d"
            for name in Rp.SELECT_OUTPUT_FILES:
                self.assertTrue((d / name).is_file(), name)
            decision = U.read_json(d / "decision.json")
            status = U.read_json(d / "status.json")
            self.assertEqual(decision["decision"], "skipped")
            self.assertEqual(status["status"], "skipped")
            self.assertFalse(decision["allows_prototype"])
            self.assertFalse(decision["prototype_executed"])
            self.assertTrue(decision["pending_independent_acceptance"])
            self.assertFalse(decision["w"]["qualifies"])
            self.assertFalse(decision["h"]["qualifies"])
            self.assertEqual(decision["noise_thresholds"]["tau_kl"], TAU)
            self.assertEqual(decision["noise_thresholds"]["den_floor"], 1e-6)
            for rel in Rp.REQUIRED_INPUTS:
                self.assertIn(rel, decision["inputs"])
                self.assertEqual(
                    decision["inputs"][rel], U.sha256_file(run / rel), rel
                )
            self.assertEqual(status["tau_kl_frozen"], TAU)
            self.assertEqual(decision["artifacts"]["h_tasks.csv"], U.sha256_file(d / "h_tasks.csv"))
            self.assertEqual(status["artifacts"]["decision.json"], U.sha256_file(d / "decision.json"))
            headers = {
                "w_votes.csv": Rp.W_COLUMNS,
                "h_heads.csv": Rp.H_HEAD_COLUMNS,
                "h_details.csv": Rp.H_DETAIL_COLUMNS,
                "h_tasks.csv": Rp.H_TASK_COLUMNS,
            }
            for name, cols in headers.items():
                with open(d / name, encoding="utf-8", newline="") as f:
                    got = next(csv.reader(f))
                self.assertEqual(got, cols, name)
            before = {name: (d / name).read_bytes() for name in Rp.SELECT_OUTPUT_FILES}
            with self.assertRaises(Rp.RepairInvalidError):
                Rp.run_select(str(run), str(self.root), seed=42)
            after = {name: (d / name).read_bytes() for name in Rp.SELECT_OUTPUT_FILES}
            self.assertEqual(before, after)

    def test_full_select_provisional_w_branch_and_c_selection_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy(Path(tmp))
            matrix = run / "b" / "matrix"
            paired_path = matrix / "paired.csv"
            with open(paired_path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                pair_cols = list(reader.fieldnames or [])
                pairs = list(reader)
            for row in pairs:
                ti = int(row["task_id"][1:])
                if (
                    row["kind"] == "EVICT"
                    and int(row["delta"]) == 256
                    and row["position"] == "mid"
                    and ti < 6
                ):
                    row["kl_B"] = "0.02"
                    row["kl_C"] = "0.0"
                    row["kl_D"] = "0.1"
                    row["kv_increment"] = "0.02"
                    row["rec_increment"] = "0.1"
                    row["joint_increment"] = "0.1"
                    row["interaction"] = "-0.02"
            U.write_csv(paired_path, pairs, pair_cols)
            win_path = matrix / "window-diagnostic.csv"
            with open(win_path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                win_cols = list(reader.fieldnames or [])
                win_rows = list(reader)
            for row in win_rows:
                ti = int(row["task_id"][1:])
                if row["kind"] == "EVICT" and int(row["delta"]) == 256 and ti < 6:
                    row["kl"] = "0.04" if int(row["w"]) == 64 else "0.1"
            U.write_csv(win_path, win_rows, win_cols)
            matrix_status_path = matrix / "status.json"
            mstatus = U.read_json(matrix_status_path)
            mstatus["hashes"]["paired_sha256"] = U.sha256_file(paired_path)
            mstatus["hashes"]["window_sha256"] = U.sha256_file(win_path)
            U.write_json(matrix_status_path, mstatus)
            b3_status_path = run / "b" / "distance" / "status.json"
            b3_status = U.read_json(b3_status_path)
            b3_status["b2"]["status_sha256"] = U.sha256_file(matrix_status_path)
            U.write_json(b3_status_path, b3_status)
            self.assertEqual(Rp.run_select(str(run), str(self.root), seed=42), 0)
            d = run / "d"
            decision = U.read_json(d / "decision.json")
            status = U.read_json(d / "status.json")
            self.assertEqual(decision["decision"], "provisional")
            self.assertEqual(status["status"], "provisional")
            self.assertTrue(decision["allows_prototype"])
            self.assertFalse(decision["prototype_executed"])
            self.assertTrue(decision["pending_independent_acceptance"])
            self.assertTrue(decision["w"]["qualifies"])
            self.assertFalse(decision["h"]["qualifies"])
            best = decision["selection"]["selected_candidate"]
            self.assertEqual(best["branch"], "W")
            self.assertEqual(best["kind"], "EVICT")
            self.assertEqual(best["window"], 64)
            self.assertEqual(best["score"], 6)
            plan = decision["provisional_plan"]
            self.assertEqual(plan["controls"][0]["n"], 18)
            self.assertEqual(len(plan["controls"][0]["case_ids"]), 18)
            self.assertEqual(plan["controls"][1]["n"], 6)
            self.assertTrue((d / "w_votes.csv").is_file())
            c_obs = decision["c_observation"]
            self.assertEqual(c_obs["selection_check"]["verdict"], "no_matching_sample")
            evict_w = c_obs["selection_check"]["branches"]["W"]["EVICT"]
            self.assertTrue(evict_w["selected"])
            self.assertEqual(evict_w["verdict"], "no_matching_sample")
            self.assertEqual(evict_w["matching_sample_count"], 0)
            self.assertFalse(
                c_obs["selection_check"]["branches"]["H"]["EVICT"]["selected"]
            )

    def test_b2_declared_skip_makes_w_not_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy(Path(tmp))
            matrix_status_path = run / "b" / "matrix" / "status.json"
            status = U.read_json(matrix_status_path)
            status["window_diagnostic_skipped"] = True
            status["window_diagnostic_skip_reason"] = "synthetic skip"
            status["counts"]["window_diagnostic_rows"] = 0
            U.write_json(matrix_status_path, status)
            (run / "b" / "matrix" / "window-diagnostic.csv").unlink()
            b3_path = run / "b" / "distance" / "status.json"
            b3 = U.read_json(b3_path)
            b3["b2"]["status_sha256"] = U.sha256_file(matrix_status_path)
            U.write_json(b3_path, b3)
            rc = Rp.run_select(str(run), str(self.root), seed=42)
            self.assertEqual(rc, 0)
            decision = U.read_json(run / "d" / "decision.json")
            self.assertTrue(decision["w"]["skipped_by_b2"])
            self.assertFalse(decision["w"]["qualifies"])
            self.assertEqual(decision["decision"], "skipped")
            self.assertIsNone(decision["inputs"]["b/matrix/window-diagnostic.csv"])
            self.assertIn("W 不参选", "；".join(decision["reasons"]))

    def test_input_failures_explicit_and_no_outputs(self):
        cases = [
            ("missing_states", lambda run: (run / "b" / "distance" / "states.csv").unlink()),
            ("missing_report", lambda run: (run / "report.md").unlink()),
            (
                "hash_mismatch_c",
                lambda run: (run / "c" / "paired.csv").write_text(
                    (run / "c" / "paired.csv").read_text() + "\n", encoding="utf-8"
                ),
            ),
            (
                "window_missing_without_declaration",
                lambda run: (run / "b" / "matrix" / "window-diagnostic.csv").unlink(),
            ),
        ]
        for label, mutate in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                run = self._copy(Path(tmp))
                mutate(run)
                with self.assertRaises(Rp.RepairInvalidError):
                    Rp.run_select(str(run), str(self.root), seed=42)
                self.assertFalse((run / "d" / "decision.json").exists())
                self.assertFalse((run / "d" / "status.json").exists())

    def test_b1_zero_selfcheck_and_bad_noise_threshold_rejected(self):
        b1_status = U.read_json(self.base / "b" / "smoke" / "status.json")
        noise = U.read_json(self.base / "b" / "smoke" / "noise.json")
        bad_status = json.loads(json.dumps(b1_status))
        bad_status["selfcheck"]["zero_distance_fork"]["pass"] = False
        with self.assertRaises(Rp.RepairInvalidError):
            Rp._validate_b1_zero_and_noise(
                self.base, bad_status, noise
            )
        bad_noise = json.loads(json.dumps(noise))
        bad_noise["tau_head"]["0:0"]["tau"] = float("nan")
        with self.assertRaises(Rp.RepairInvalidError):
            Rp._validate_b1_zero_and_noise(self.base, b1_status, bad_noise)
        bad_floor = json.loads(json.dumps(noise))
        del bad_floor["floor"]["den_floor"]
        with self.assertRaises(Rp.RepairInvalidError):
            Rp._validate_b1_zero_and_noise(self.base, b1_status, bad_floor)

    def test_repeatable_deterministic_result(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            run1 = self._copy(Path(tmp1))
            run2 = self._copy(Path(tmp2))
            self.assertEqual(Rp.run_select(str(run1), str(self.root), seed=42), 0)
            self.assertEqual(Rp.run_select(str(run2), str(self.root), seed=42), 0)
            d1, d2 = run1 / "d", run2 / "d"
            dec1, dec2 = U.read_json(d1 / "decision.json"), U.read_json(d2 / "decision.json")
            for key in ("decision", "w", "h", "selection", "eliminations", "c_observation", "inputs"):
                self.assertEqual(dec1[key], dec2[key], key)
            for name in ("inputs.json", "w_votes.csv", "h_heads.csv", "h_details.csv", "h_tasks.csv"):
                self.assertEqual(U.sha256_file(d1 / name), U.sha256_file(d2 / name), name)
            # decision.json 仅 created_utc 为墙钟字段；其余内容完全确定
            dec1.pop("created_utc")
            dec2.pop("created_utc")
            self.assertEqual(dec1, dec2)

    def test_c_observation_does_not_change_votes_or_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy(Path(tmp))
            c_pair_path = run / "c" / "paired.csv"
            with open(c_pair_path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            for row in rows:
                row["kl_C"] = "0.5"
                row["kl_D"] = "0.9"
                row["correct_D"] = "0"
                row["stale_hit_D"] = "1"
            U.write_csv(c_pair_path, rows, cols)
            c_status_path = run / "c" / "status.json"
            c_status = U.read_json(c_status_path)
            c_status["hashes"]["paired"] = U.sha256_file(c_pair_path)
            U.write_json(c_status_path, c_status)
            self.assertEqual(Rp.run_select(str(run), str(self.root), seed=42), 0)
            decision = U.read_json(run / "d" / "decision.json")
            self.assertEqual(decision["decision"], "skipped")
            self.assertFalse(decision["w"]["qualifies"])
            self.assertFalse(decision["h"]["qualifies"])
            self.assertGreater(
                decision["c_observation"]["per_kind"]["EVICT"]["output_kl_C_gt_tau"], 0
            )
            self.assertGreater(
                decision["c_observation"]["per_kind"]["RETRACT"]["stale_hit_D"], 0
            )
            self.assertEqual(
                decision["c_observation"]["selection_check"]["verdict"],
                "no_matching_sample",
            )
            self.assertIsNone(
                decision["c_observation"]["selection_check"]["selected_candidate"]
            )


if __name__ == "__main__":
    unittest.main()
