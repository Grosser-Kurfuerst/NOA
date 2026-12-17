"""Offline R1-1B evaluation orchestration and atomic output writer."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import __version__, baseline, report, scoring, summary, validation
from .constants import BATCH_SPECS, EXPECTED_CASE_IDS, EXPECTED_COUNTS, THRESHOLDS_REL
from .errors import (
    EvalBlockedError,
    EvalInvalidError,
    EvalOutputExistsError,
)

GROUPS = ("A", "B", "C", "D")
CST = timezone(timedelta(hours=8))


def _now_pair() -> Dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cst": now.astimezone(CST).strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def _check_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise EvalInvalidError(f"{path}: 输出含非有限浮点：{obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _check_finite(v, f"{path}[{idx}]")


def _json_text(obj: Any) -> str:
    _check_finite(obj)
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvalInvalidError(f"JSON 序列化失败：{exc}") from exc


def _csv_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvalInvalidError(f"CSV 输出含非有限值：{value!r}")
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return value
    raise EvalInvalidError(f"CSV 输出不支持类型：{type(value).__name__}")


SCORING_PAIRED_ADDED_COLUMNS = ["source_batch", "scored", "scoring_kind"]
for _g in GROUPS:
    SCORING_PAIRED_ADDED_COLUMNS.extend([
        f"correct_{_g}",
        f"old_rule_hit_{_g}",
        f"stale_hit_{_g}",
        f"format_fail_{_g}",
        f"other_error_{_g}",
        f"classification_{_g}",
        f"failure_reason_{_g}",
        f"format_reason_{_g}",
        f"c_stale_format_fail_{_g}",
        f"c_stale_format_reason_{_g}",
        f"eos_hit_{_g}",
    ])


def _write_json_file(path: Path, obj: Any) -> None:
    path.write_text(_json_text(obj) + "\n", encoding="utf-8")


def _write_csv_file(
    path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(columns))
    for row in rows:
        writer.writerow([_csv_value(row.get(col)) for col in columns])
    path.write_text(buf.getvalue(), encoding="utf-8")


def _write_jsonl_file(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = []
    for row in rows:
        clean = {k: v for k, v in row.items() if not str(k).startswith("_")}
        lines.append(_json_text(clean))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_out_path(
    run_root: Path, r0_root: Path, out_dir: Path
) -> None:
    validation.reject_holdout_path(out_dir, "out")
    if out_dir.exists() or out_dir.is_symlink():
        raise EvalOutputExistsError(f"输出目录已存在，拒绝覆盖：{out_dir}")
    parent = out_dir.parent
    if not parent.is_dir():
        raise EvalBlockedError(f"输出目录父目录不存在：{parent}")
    out_real = Path(os.path.realpath(out_dir))
    run_real = Path(os.path.realpath(run_root))
    r0_real = Path(os.path.realpath(r0_root))
    if out_real == run_real:
        raise EvalInvalidError("输出目录不得等于 RUN_ROOT")
    if out_real == r0_real or r0_real in out_real.parents:
        raise EvalInvalidError("输出目录不得位于 R0 运行目录内")
    if run_real in out_real.parents and out_real.parent != run_real:
        raise EvalInvalidError(
            "输出目录若位于 RUN_ROOT 内，只能是 RUN_ROOT 的直接子目录"
        )


def _eval_source_sha256() -> str:
    root = Path(__file__).resolve().parent
    entries: List[tuple] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in ("__pycache__", ".git") for part in rel.parts):
            continue
        if p.suffix in (".pyc", ".pyo", ".log", ".tmp"):
            continue
        entries.append((rel.as_posix(), p))
    entries.sort(key=lambda item: item[0])
    manifest = "".join(
        f"{validation.sha256_file(p, rel)}  {rel}\n" for rel, p in entries
    )
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def _load_dataset(run_root: Path, r0_root: Path) -> Dict[str, Any]:
    return validation.load_and_validate_run(run_root, r0_root)


def _build_summary_metrics(
    dataset: Mapping[str, Any],
    scored_outputs: Mapping[str, Any],
    baseline_data: Mapping[str, Any],
    r0_head_sets: Mapping[str, Any],
    *,
    bootstrap_reps: int,
    seed: int,
) -> Dict[str, Any]:
    strata = summary.build_strata(
        scored_outputs["scored_paired"], seed=seed, reps=bootstrap_reps
    )
    layouts = []
    for batch in dataset["batches"]:
        model = batch["manifest"].get("model")
        config = model.get("config") if isinstance(model, Mapping) else None
        layouts.append(
            summary.validate_gdn_head_config(
                config, f"{batch['name']} model.config"
            )
        )
    gdn_layout = layouts[0]
    if any(
        (item["groups"], item["rank"])
        != (gdn_layout["groups"], gdn_layout["rank"])
        for item in layouts[1:]
    ):
        raise EvalInvalidError("各批次模型 GDN 头布局不一致")
    head_rows, head_summary = summary.summarize_state_heads(
        dataset["states"],
        scored_outputs["scored_paired"],
        r0_head_sets,
        head_groups=gdn_layout["groups"],
        head_rank=gdn_layout["rank"],
    )
    plan = dataset["plan"]
    per_batch = []
    for batch in dataset["batches"]:
        per_batch.append({
            "name": batch["name"],
            "cases": len(batch["case_ids"]),
            "groups": len(batch["groups"]),
            "paired_rows": len(batch["paired"]),
            "state_rows": len(batch["states"]),
            "logit_files": len(batch["logits"]),
            "generated_group_rows": batch["groups_summary"]["generated_group_rows"],
            "verify_checks": len(batch["verify"]["checks"]),
            "verify_mismatches": len(batch["verify"]["mismatches"]),
        })
    summary_metrics = {
        "schema_version": __version__,
        "run_id": plan["run_id"],
        "source_sha256": plan["source_sha256"],
        "eval_source_sha256": _eval_source_sha256(),
        "r0_scorer_hashes": scoring.r0_scorer_hashes(),
        "yuuka_commit": plan["yuuka_commit"],
        "parameters": {
            "kv_format": plan["kv_format"],
            "seed": seed,
            "max_new_tokens": plan["max_new_tokens"],
            "share_prefix": plan["share_prefix"],
            "bootstrap_reps": bootstrap_reps,
            "bootstrap_seed": seed,
            "classification_threshold": None,
            "classification_note": (
                "不设 ±tauKL 分类或显著性阈值；保留 G 连续值与正负计数；"
                "配对 95% CI 按 task_id 整簇重采样"
            ),
        },
        "r0_scoring_selfcheck": scored_outputs["r0_scoring_selfcheck"],
        "denominators": {
            **dataset["union"],
            "state_rows_per_case": EXPECTED_COUNTS["state_rows_per_case"],
            "expected_counts": dict(EXPECTED_COUNTS),
            "per_batch": per_batch,
        },
        "behavior": scored_outputs["behavior_summary"],
        "c_cases": scored_outputs["c_summary"],
        "strata": strata,
        "head_mapping": head_summary["head_mapping"],
        "state_heads": head_summary,
        "r0_bf16_baseline": {
            "n_cases": baseline_data["n_cases"],
            "hashes": baseline_data["hashes"],
            "cases": baseline_data["cases"],
        },
        "state_head_rows": head_rows,
        "notes": [
            "Probe 只报告首步分布与状态，不用首步 KL 推算完整答案错误",
            "A 是编辑后精确重算参考，但 A 自身仍可能失败，保留其原始表现",
            "C 两例任务与语义不同，不做差值或语义效应估计",
            "层头排名仅作为线索，不宣称因果",
            "未读取、列举或预测 c/holdout.jsonl 或任何留出集",
        ],
    }
    return summary_metrics


def _write_outputs(
    out_dir: Path,
    *,
    summary_metrics: Mapping[str, Any],
    scored_outputs: Mapping[str, Any],
    baseline_data: Mapping[str, Any],
    dataset: Mapping[str, Any],
    context: Mapping[str, Any],
    require_live_verify: bool,
) -> Dict[str, Any]:
    _validate_out_path(dataset["run_root"], dataset["r0_root"], out_dir)
    if require_live_verify:
        live = context.get("live_verify") or {}
        expected_batches = {b["name"] for b in dataset["batches"]}
        live_batches = live.get("batches") or {}
        if not live.get("used_r1lab_bin") or set(live_batches) != expected_batches:
            raise EvalInvalidError("现场 verify 未完成或未覆盖全部批次，拒绝发布 pass")
        for name, info in live_batches.items():
            if info.get("status") != "pass" or info.get("mismatches") != 0:
                raise EvalInvalidError(f"现场 verify {name} 未通过，拒绝发布 pass")
    parent = out_dir.parent
    staging = Path(tempfile.mkdtemp(prefix=out_dir.name + ".tmp-", dir=str(parent)))
    try:
        state_head_rows = list(summary_metrics["state_head_rows"])
        summary_for_json = dict(summary_metrics)
        summary_for_json.pop("state_head_rows", None)
        summary_for_json["state_heads"]["top_head_rows_file"] = "state_heads.csv"

        scored_groups = list(scored_outputs["scored_groups"])
        scored_paired = list(scored_outputs["scored_paired"])
        original_cols = list(dataset["batches"][0]["paired_columns"])
        paired_cols = original_cols + SCORING_PAIRED_ADDED_COLUMNS
        head_cols = list(state_head_rows[0].keys()) if state_head_rows else []

        files = {
            "scored_groups.jsonl": None,
            "scored_paired.csv": None,
            "summary_metrics.json": None,
            "state_heads.csv": None,
            "eval_report.md": None,
        }
        _write_jsonl_file(staging / "scored_groups.jsonl", scored_groups)
        _write_csv_file(staging / "scored_paired.csv", paired_cols, scored_paired)
        _write_json_file(staging / "summary_metrics.json", summary_for_json)
        _write_csv_file(staging / "state_heads.csv", head_cols, state_head_rows)
        report_text = report.render_report(
            summary_metrics=summary_for_json,
            scored_paired=scored_paired,
            scored_groups=scored_groups,
            baseline=baseline_data,
            context=context,
        )
        (staging / "eval_report.md").write_text(report_text, encoding="utf-8")

        for idx, fname in enumerate(files):
            files[fname] = validation.sha256_file(staging / fname, fname)

        now_end = _now_pair()
        manifest = {
            "schema_version": __version__,
            "run_id": summary_metrics["run_id"],
            "source_sha256": summary_metrics["source_sha256"],
            "eval_source_sha256": summary_metrics["eval_source_sha256"],
            "r0_scorer_hashes": summary_metrics["r0_scorer_hashes"],
            "yuuka_commit": summary_metrics["yuuka_commit"],
            "parameters": summary_metrics["parameters"],
            "r0_scoring_selfcheck": summary_metrics["r0_scoring_selfcheck"],
            "denominators": summary_metrics["denominators"],
            "batch_gates": context["batch_gates"],
            "live_verify": context.get("live_verify"),
            "input_hashes": context["input_hashes"],
            "started_utc": context["started"]["utc"],
            "started_cst": context["started"]["cst"],
            "ended_utc": now_end["utc"],
            "ended_cst": now_end["cst"],
            "outputs": {
                "scored_groups.jsonl": files["scored_groups.jsonl"],
                "scored_paired.csv": files["scored_paired.csv"],
                "summary_metrics.json": files["summary_metrics.json"],
                "state_heads.csv": files["state_heads.csv"],
                "eval_report.md": files["eval_report.md"],
            },
        }
        _write_json_file(staging / "eval_manifest.json", manifest)
        files["eval_manifest.json"] = validation.sha256_file(
            staging / "eval_manifest.json", "eval_manifest.json"
        )
        ended = _now_pair()
        elapsed = int(
            time.mktime(time.strptime(ended["utc"], "%Y-%m-%dT%H:%M:%SZ"))
            - time.mktime(time.strptime(context["started"]["utc"], "%Y-%m-%dT%H:%M:%SZ"))
        )
        status = {
            "schema_version": __version__,
            "status": "pass",
            "pending_independent_acceptance": True,
            "failures": [],
            "run_id": summary_metrics["run_id"],
            "source_sha256": summary_metrics["source_sha256"],
            "eval_source_sha256": summary_metrics["eval_source_sha256"],
            "r0_scorer_hashes": summary_metrics["r0_scorer_hashes"],
            "artifacts": files,
            "started_utc": context["started"]["utc"],
            "started_cst": context["started"]["cst"],
            "ended_utc": ended["utc"],
            "ended_cst": ended["cst"],
            "elapsed_seconds": max(0, elapsed),
        }
        _write_json_file(staging / "status.json", status)
        os.rename(staging, out_dir)
        return {
            "out_dir": out_dir,
            "artifacts": files,
            "status": status,
            "manifest": manifest,
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def _run_live_verify(
    dataset: Mapping[str, Any],
    r1lab_bin: Path,
    model: Path,
    plan: Mapping[str, Any],
) -> Dict[str, Any]:
    run_root = Path(dataset["run_root"])
    r1lab_sha = validation.sha256_file(r1lab_bin, "r1lab")
    checks_by_batch: Dict[str, int] = {}
    batches: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="r1-eval-live-verify-") as td:
        for batch in dataset["batches"]:
            name = str(batch["name"])
            result_path = Path(td) / f"verify-{name}.json"
            cmd = [
                str(r1lab_bin), "verify",
                "--out", str(batch["batch_dir"]),
                "--model", str(model),
                "--thresholds", str(run_root / THRESHOLDS_REL),
                "--replay-case-count", "0",
                "--result-out", str(result_path),
            ]
            env = os.environ.copy()
            env["NOA_R1_SOURCE_SHA256"] = plan["source_sha256"]
            try:
                proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
            except OSError as exc:
                raise EvalInvalidError(f"无法执行 r1lab verify：{exc}") from exc
            if proc.returncode != 0:
                raise EvalInvalidError(
                    f"r1lab verify {name} 失败 rc={proc.returncode}: {proc.stderr[-400:]}"
                )
            obj = validation.read_json(result_path, f"live verify {name}")
            validation.validate_batch_gate(
                {"status": obj.get("status"), "failures": []}, obj, f"live {name}"
            )
            validation.validate_verify_recomputed(
                obj, batch["paired"], batch["case_ids"], name,
                require_replay_consistency=False,
            )
            checks = obj["checks"]
            checks_by_batch[name] = len(checks)
            batches[name] = {
                "status": obj.get("status"),
                "checks": len(checks),
                "mismatches": len(obj.get("mismatches") or []),
                "recomputed_cases": len(obj["recomputed"]),
            }
    return {
        "used_r1lab_bin": True,
        "r1lab_sha256": r1lab_sha,
        "checks_by_batch": checks_by_batch,
        "batches": batches,
    }


def _run_evaluation(
    run_root: Path,
    r0_root: Path,
    out_dir: Path,
    *,
    bootstrap_reps: int = 10000,
    seed: int = 42,
    r1lab_bin: Optional[Path] = None,
    model: Optional[Path] = None,
    require_live_verify: bool,
) -> Dict[str, Any]:
    started = _now_pair()
    run_root = Path(run_root)
    r0_root = Path(r0_root)
    out_dir = Path(out_dir)
    if not isinstance(bootstrap_reps, int) or isinstance(bootstrap_reps, bool) or bootstrap_reps < 1:
        raise EvalInvalidError(f"bootstrap_reps 必须为正整数：{bootstrap_reps!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EvalInvalidError(f"seed 必须为整数：{seed!r}")
    if require_live_verify:
        if r1lab_bin is None or model is None:
            raise EvalInvalidError("正式评估必须提供 --r1lab-bin 与 --model")
    elif r1lab_bin is not None or model is not None:
        raise EvalInvalidError("离线测试模式不得提供 --r1lab-bin 或 --model")
    if r1lab_bin is not None:
        r1lab_bin = Path(r1lab_bin)
        model = Path(model)
        validation.reject_holdout_path(r1lab_bin, "r1lab_bin")
        validation.reject_holdout_path(model, "model")
        if not r1lab_bin.is_file():
            raise EvalInvalidError(f"--r1lab-bin 不存在或不是文件：{r1lab_bin}")
        if not model.is_file():
            raise EvalInvalidError(f"--model 不存在或不是文件：{model}")
        r1lab_bin = r1lab_bin.resolve()
        model = model.resolve()
    validation.reject_holdout_path(run_root, "run_root")
    validation.reject_holdout_path(r0_root, "r0_run_root")
    validation.reject_holdout_path(out_dir, "out")
    _validate_out_path(run_root, r0_root, out_dir)

    # Frozen R0 scorer self-check must run before any scoring.
    scoring_selfcheck = scoring.run_r0_scoring_selfcheck()
    dataset = _load_dataset(run_root, r0_root)
    # All frozen batch gates must pass before live verify or scoring.
    for batch in dataset["batches"]:
        validation.validate_batch_gate(batch["status"], batch["verify"], batch["name"])
    if require_live_verify:
        live_verify = _run_live_verify(
            dataset, Path(r1lab_bin), Path(model), dataset["plan"]
        )
    else:
        live_verify = {
            "used_r1lab_bin": False,
            "r1lab_sha256": None,
            "checks_by_batch": {},
            "batches": {},
        }

    r0_head_sets = summary.load_r0_head_sets(r0_root)
    baseline_data = baseline.load_r0_baseline(r0_root, list(EXPECTED_CASE_IDS))

    scored_outputs = scoring.build_scored_outputs(
        dataset["raw_rows"], dataset["groups"], dataset["paired"]
    )
    scored_outputs["r0_scoring_selfcheck"] = scoring_selfcheck

    summary_metrics = _build_summary_metrics(
        dataset,
        scored_outputs,
        baseline_data,
        r0_head_sets,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
    )

    plan_path = run_root / "r1-1b-frozen-plan.json"
    input_hashes: Dict[str, Any] = {
        "frozen_plan": validation.sha256_file(plan_path, "frozen plan"),
        "raw_sources": dict(dataset["raw_info"]["source_hashes"]),
        "r0_baseline": dict(baseline_data["hashes"]),
        "r0_head_comparison": dict(r0_head_sets["hashes"]),
        "batches": {},
    }
    for batch in dataset["batches"]:
        input_hashes["batches"][batch["name"]] = {
            "manifest_sha256": batch["manifest_sha256"],
            "status_sha256": batch["status_sha256"],
            "verify_sha256": batch["verify_sha256"],
            "cases_sha256": batch["case_sha256"],
            "groups_sha256": batch["groups_sha256"],
            "paired_sha256": batch["paired_sha256"],
            "states_sha256": batch["states_sha256"],
            "logits_index_sha256": batch["logits_index_sha256"],
        }
    context = {
        "started": started,
        "started_cst": started["cst"],
        "batch_gates": [
            {
                "name": b["name"],
                "status": b["status"]["status"],
                "verify_status": b["verify"]["status"],
                "verify_check_count": len(b["verify"]["checks"]),
                "verify_mismatch_count": len(b["verify"]["mismatches"]),
            }
            for b in dataset["batches"]
        ],
        "input_hashes": input_hashes,
        "live_verify": live_verify,
    }
    return _write_outputs(
        out_dir,
        summary_metrics=summary_metrics,
        scored_outputs=scored_outputs,
        baseline_data=baseline_data,
        dataset=dataset,
        context=context,
        require_live_verify=require_live_verify,
    )


def run_evaluation(
    run_root: Path,
    r0_root: Path,
    out_dir: Path,
    *,
    bootstrap_reps: int = 10000,
    seed: int = 42,
    r1lab_bin: Optional[Path] = None,
    model: Optional[Path] = None,
) -> Dict[str, Any]:
    """Formal evaluation; requires live r1lab verify and never publishes pass without it."""
    return _run_evaluation(
        run_root, r0_root, out_dir,
        bootstrap_reps=bootstrap_reps, seed=seed,
        r1lab_bin=r1lab_bin, model=model, require_live_verify=True,
    )


def _run_offline_evaluation_for_tests(
    run_root: Path,
    r0_root: Path,
    out_dir: Path,
    *,
    bootstrap_reps: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Private offline test seam; not exposed by CLI and never used for formal runs."""
    return _run_evaluation(
        run_root, r0_root, out_dir,
        bootstrap_reps=bootstrap_reps, seed=seed,
        r1lab_bin=None, model=None, require_live_verify=False,
    )
