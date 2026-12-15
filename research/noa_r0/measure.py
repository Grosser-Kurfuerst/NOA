"""R0-B 四组执行器、指标统计、自检与三批实验编排（smoke / matrix / distance）。

四组定义：
    A = KV_exact + S_exact      B = KV_drop + S_exact
    C = KV_exact + S_old        D = KV_drop + S_old
循环状态成对恢复 GDN 矩阵与 Conv 历史；问题续写固定 tokenwise。
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from splitprefill.cache import CacheSnapshot
from splitprefill.config import ModelConfig

from . import cases as Bcases
from . import edit as Bedit
from . import runtime as R
from . import util as U

GROUPS = ("A", "B", "C", "D")
RECOVERY_TOL = 1e-4
TAU_KL_FLOOR = 1e-7
TAU_H_FLOOR = 1e-7
DEN_FLOOR = 1e-6
WINDOW_WS = (64, 256)
WINDOW_TASKS = 10
WINDOW_P_LEN = 512
WINDOW_DELTA = 256
WINDOW_PROBES_TOTAL = 40  # 20 例 × 2 档窗口（每档一次独立探测）
DEFAULT_AVAILABLE_HOURS = 40.0
DEFAULT_RESERVED_HOURS = {"smoke_b1": 2.0, "real_trajectories_c": 12.0}

GROUP_COLUMNS = [
    "case_id",
    "task_id",
    "group",
    "preferred_token_id",
    "top1_match",
    "top1_mismatch",
    "kl",
    "question_start_position",
    "elapsed_s",
    "restore_s",
    "probe_s",
    "kind",
    "delta",
    "d",
    "position",
]
PAIRED_COLUMNS = [
    "task_id",
    "case_id",
    "kind",
    "delta",
    "position",
    "d",
    "evidence",
    "gold",
    "stale",
    "kl_A",
    "kl_B",
    "kl_C",
    "kl_D",
    "top1_A",
    "top1_B",
    "top1_C",
    "top1_D",
    "preferred_token_A",
    "preferred_token_B",
    "preferred_token_C",
    "preferred_token_D",
    "kv_increment",
    "rec_increment",
    "joint_increment",
    "interaction",
]
WINDOW_COLUMNS = [
    "case_id",
    "task_id",
    "kind",
    "delta",
    "d",
    "position",
    "w",
    "kl",
    "top1_mismatch",
    "preferred_token_id",
    "elapsed_s",
]
STATE_COLUMNS = [
    "case_id",
    "task_id",
    "kind",
    "distance",
    "channel",
    "layer",
    "head",
    "num",
    "den",
    "rel",
]


class PreflightError(RuntimeError):
    pass


CORE_SOURCE_FILES = (
    "configs/4b.yaml",
    "noa_r0/cases.py",
    "noa_r0/edit.py",
    "noa_r0/measure.py",
    "noa_r0/runtime.py",
    "noa_r0/util.py",
    "pyproject.toml",
)
B1_EXPECTED_CASES = 20
B1_EXPECTED_GROUP_RECORDS = 80
B1_EXPECTED_PAIRED_ROWS = 20
B2_EXPECTED_CASES = 360
B2_EXPECTED_GROUP_RECORDS = 1440
B2_EXPECTED_PAIRED_ROWS = 360
B2_EXPECTED_WINDOW_ROWS = 40
B2_STRATA = 18
B2_CASES_PER_STRATUM = 20


# --------------------------------------------------------------------------- A 阶段前置校验
def _read_timing_rows(run: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(run / "a" / "timing.csv", "r", encoding="utf-8") as f:
        for row in U_csv_reader(f):
            parsed: Dict[str, Any] = dict(row)
            for key in (
                "history_len",
                "question_len",
                "continued_len",
                "generated_tokens",
                "repeats",
            ):
                parsed[key] = int(row[key])
            for key in (
                "prefill_s",
                "snapshot_s",
                "restore_s",
                "continue_s",
                "generate_s",
                "chunked_probe_s",
                "peak_mem_mb",
            ):
                parsed[key] = float(row[key]) if row[key] not in ("", "None") else None
            rows.append(parsed)
    return rows


def U_csv_reader(f):
    import csv

    return csv.DictReader(f)


def preflight_a(run: Path, research_root: Path) -> Dict[str, Any]:
    """核对 A 的配置、版本、feed、模型/上游、源哈希与状态；不匹配立即中止。"""
    a_dir = run / "a"
    for name in ("status.json", "manifest.json", "checks.json", "timing.csv", "config.yaml"):
        if not (a_dir / name).exists():
            raise PreflightError(f"缺少 A 阶段产物：a/{name}")
    a_status = U.read_json(a_dir / "status.json")
    if a_status.get("status") != "pass":
        raise PreflightError(f"A 阶段状态不是 pass：{a_status.get('status')}")
    manifest = U.read_json(a_dir / "manifest.json")
    checks = U.read_json(a_dir / "checks.json")
    if not checks.get("pass"):
        raise PreflightError("A 阶段 checks.json 未通过")

    # 同一轮实验 + manifest/checks 记录哈希
    if a_status.get("run_id") != run.name:
        raise PreflightError(
            f"A status.json 属于其他运行目录：{a_status.get('run_id')} != {run.name}"
        )
    if manifest.get("run_id") != run.name or checks.get("run_id") != run.name:
        raise PreflightError(
            f"A manifest/checks 的 run_id 与当前目录不一致：{manifest.get('run_id')} / {checks.get('run_id')}"
        )
    _verify_recorded_sha(a_dir / "manifest.json", a_status.get("manifest_sha256"), "a/manifest.json")
    _verify_recorded_sha(a_dir / "checks.json", a_status.get("checks_sha256"), "a/checks.json")

    cfg_path = a_dir / "config.yaml"
    cfg_sha = U.sha256_file(cfg_path)
    if cfg_sha != manifest["config"]["sha256"]:
        raise PreflightError("a/config.yaml 与 manifest 的配置哈希不一致")
    local_cfg = research_root / "configs" / "4b.yaml"
    if not local_cfg.exists() or U.sha256_file(local_cfg) != cfg_sha:
        raise PreflightError("configs/4b.yaml 与 A 阶段配置不一致（配置已变化，需重跑 A）")
    cfg = ModelConfig.load(cfg_path)
    if cfg.query_feed != "tokenwise":
        raise PreflightError(f"A 阶段 feed 不是 tokenwise：{cfg.query_feed}")
    if manifest["config"]["query_feed"] != cfg.query_feed:
        raise PreflightError("manifest 记录的 feed 与配置不一致")
    if a_status.get("feed") != cfg.query_feed:
        raise PreflightError(f"A status 的 feed 与配置不一致：{a_status.get('feed')}")

    # 模型与上游版本
    model_info = manifest.get("model", {})
    if model_info.get("hf_id") != cfg.hf_id or model_info.get("name") != cfg.name:
        raise PreflightError(f"A 记录的模型与配置不一致：{model_info.get('hf_id')} / {model_info.get('name')}")
    if (
        model_info.get("model_class") != R.REQUIRED_MODEL_CLASS
        or model_info.get("text_model_class") != R.REQUIRED_TEXT_CLASS
        or model_info.get("dtype") != "bfloat16"
    ):
        raise PreflightError("A 记录的模型类/dtype 与要求不一致")
    if int(model_info.get("num_attention_layers", -1)) != 8 or int(model_info.get("num_recurrent_layers", -1)) != 24:
        raise PreflightError("A 记录的层结构不是 8 注意力 / 24 GDN")
    upstream_recorded = manifest.get("upstream", {}).get("sha")
    if not upstream_recorded:
        raise PreflightError("A manifest 缺少上游 SHA")
    upstream_txt = a_dir / "upstream.txt"
    if upstream_txt.exists() and upstream_txt.read_text().strip() != upstream_recorded:
        raise PreflightError("a/upstream.txt 与 manifest 记录的上游 SHA 不一致")
    current_upstream = U.upstream_sha(Path.cwd() / "upstream" / "split-prefill")
    if current_upstream is not None and current_upstream != upstream_recorded:
        raise PreflightError(
            f"上游 split-prefill 版本与 A 记录不一致：{current_upstream} != {upstream_recorded}"
        )

    # 已通过 A 验证的共享文件不得变化
    shared_recorded = manifest.get("shared_source_sha256", {})
    changed = []
    for rel, recorded in shared_recorded.items():
        path = research_root / rel
        if not path.exists() or U.sha256_file(path) != recorded:
            changed.append(rel)
    if changed:
        raise PreflightError(f"共享源码/配置已变化，需重跑 A 阶段自检：{changed}")

    env = U.env_info()
    for key in ("torch", "torch_hip", "transformers"):
        if manifest["env"].get(key) != env.get(key):
            raise PreflightError(
                f"依赖版本不一致 {key}: 当前 {env.get(key)} != manifest {manifest['env'].get(key)}"
            )
    if not Path(cfg.hf_id).is_dir():
        raise PreflightError(f"模型目录不存在：{cfg.hf_id}")

    a_ref = {
        "run_id": run.name,
        "status": "pass",
        "config_sha256": cfg_sha,
        "feed": cfg.query_feed,
        "manifest_sha256": U.sha256_file(a_dir / "manifest.json"),
        "checks_sha256": U.sha256_file(a_dir / "checks.json"),
    }
    return {
        "a_status": a_status,
        "a_ref": a_ref,
        "manifest": manifest,
        "checks": checks,
        "timing_rows": _read_timing_rows(run),
        "config_path": str(cfg_path),
        "config": cfg,
        "question_len_a": int(checks["timing"]["question_len"]),
    }


def _check_a_ref(recorded: Dict[str, Any], pre: Dict[str, Any], what: str) -> None:
    a_ref = pre["a_ref"]
    for key in ("run_id", "manifest_sha256", "checks_sha256", "config_sha256", "feed"):
        if recorded.get(key) != a_ref[key]:
            raise PreflightError(f"{what} 记录的 A 交接字段 {key} 与当前 A 产物不一致")


def validate_b1(run: Path, research_root: Path, pre: Dict[str, Any]) -> Dict[str, Any]:
    """B1 → B2 交接校验：同轮实验、状态、计数、冻结噪声、样本与核心实现版本。"""
    d = run / "b" / "smoke"
    for name in ("cases.jsonl", "groups.jsonl", "paired.csv", "noise.json", "status.json"):
        _require_file(d / name, f"B1 产物 b/smoke/{name}")
    status = U.read_json(d / "status.json")
    if status.get("status") != "pass":
        raise PreflightError(f"B1 状态不是 pass：{status.get('status')}")
    if status.get("run_id") != run.name:
        raise PreflightError(f"B1 属于其他运行目录：{status.get('run_id')} != {run.name}")
    _check_a_ref(status.get("a_run", {}), pre, "B1")
    counts = status.get("counts", {})
    if (
        counts.get("actual_cases") != B1_EXPECTED_CASES
        or counts.get("actual_group_records") != B1_EXPECTED_GROUP_RECORDS
        or counts.get("paired_rows") != B1_EXPECTED_PAIRED_ROWS
    ):
        raise PreflightError(f"B1 计数不符：{counts}")
    hashes = status.get("hashes", {})
    inputs = status.get("inputs", {})
    _verify_recorded_sha(d / "cases.jsonl", inputs.get("cases_sha256"), "b/smoke/cases.jsonl")
    _verify_recorded_sha(d / "groups.jsonl", hashes.get("groups_sha256"), "b/smoke/groups.jsonl")
    _verify_recorded_sha(d / "paired.csv", hashes.get("paired_sha256"), "b/smoke/paired.csv")
    noise_status = status.get("noise", {})
    _verify_recorded_sha(d / "noise.json", noise_status.get("sha256"), "b/smoke/noise.json")
    noise = U.read_json(d / "noise.json")
    tau_kl = noise.get("tau_kl")
    if (
        noise_status.get("tau_kl") is None
        or tau_kl != noise_status.get("tau_kl")
        or not isinstance(tau_kl, (int, float))
        or not math.isfinite(float(tau_kl))
        or float(tau_kl) < TAU_KL_FLOOR
    ):
        raise PreflightError("B1 冻结噪声 tau_kl 与 status 记录不一致或非有限值")
    # 逐头原始观测文件必选：存在且哈希一致
    raw_entries = noise.get("raw_head_observations") or []
    if not raw_entries:
        raise PreflightError("B1 noise.json 缺少逐头原始观测记录（raw_head_observations）")
    sources_seen = set()
    for raw in raw_entries:
        rel = raw.get("path")
        if not rel or not (run / rel).exists():
            raise PreflightError(f"B1 逐头原始观测缺失：{rel}")
        _verify_recorded_sha(run / rel, raw.get("sha256"), f"{rel}（在 noise.json 中记录）")
        sources_seen.add(raw.get("source"))
    missing_sources = {"same_text_chunking", "no_edit_restore"} - sources_seen
    if missing_sources:
        raise PreflightError(f"B1 逐头原始观测来源不完整：缺少 {sorted(missing_sources)}")
    cases = U.read_jsonl(d / "cases.jsonl")
    if len(cases) != B1_EXPECTED_CASES or len({c.get("case_id") for c in cases}) != B1_EXPECTED_CASES:
        raise PreflightError(f"b/smoke/cases.jsonl 数量或唯一性异常：{len(cases)}")
    group_rows = U.read_jsonl(d / "groups.jsonl")
    gkeys = {(r.get("case_id"), r.get("group")) for r in group_rows}
    if len(group_rows) != B1_EXPECTED_GROUP_RECORDS or len(gkeys) != B1_EXPECTED_GROUP_RECORDS:
        raise PreflightError(f"b/smoke/groups.jsonl 数量或唯一性异常：{len(group_rows)}/{len(gkeys)}")
    paired_rows = _read_csv_dicts(d / "paired.csv")
    pids = {r.get("case_id") for r in paired_rows}
    if len(paired_rows) != B1_EXPECTED_PAIRED_ROWS or len(pids) != B1_EXPECTED_PAIRED_ROWS:
        raise PreflightError(f"b/smoke/paired.csv 数量或唯一性异常：{len(paired_rows)}")
    _check_core_sources(research_root, status.get("source_sha256", {}), "B1")
    return noise


def validate_b2(
    run: Path, research_root: Path, pre: Dict[str, Any], b1_noise: Dict[str, Any]
) -> Dict[str, Any]:
    """B2 → B3 交接校验：同轮实验、完整矩阵产物、冻结噪声与核心实现版本。"""
    d = run / "b" / "matrix"
    for name in ("cases.jsonl", "groups.jsonl", "paired.csv", "window-diagnostic.csv", "status.json"):
        _require_file(d / name, f"B2 产物 b/matrix/{name}")
    status = U.read_json(d / "status.json")
    if status.get("status") != "pass":
        raise PreflightError(f"B2 状态不是 pass：{status.get('status')}")
    if status.get("run_id") != run.name:
        raise PreflightError(f"B2 属于其他运行目录：{status.get('run_id')} != {run.name}")
    _check_a_ref(status.get("a_run", {}), pre, "B2")
    b1_rec = status.get("b1", {})
    smoke_dir = run / "b" / "smoke"
    if b1_rec.get("run_id") != run.name:
        raise PreflightError("B2 记录的 B1 运行 ID 与当前不一致")
    _verify_recorded_sha(
        smoke_dir / "status.json", b1_rec.get("status_sha256"), "b/smoke/status.json（B2 记录）"
    )
    _verify_recorded_sha(
        smoke_dir / "noise.json", b1_rec.get("noise_sha256"), "b/smoke/noise.json（B2 记录）"
    )
    current_noise_sha = U.sha256_file(smoke_dir / "noise.json")
    if status.get("noise_sha256") != current_noise_sha:
        raise PreflightError("B2 冻结噪声哈希与当前 B1 noise.json 不一致")
    if status.get("tau_kl_frozen") != float(b1_noise["tau_kl"]):
        raise PreflightError("B2 冻结 tau_kl 与 B1 noise.json 不一致")
    counts = status.get("counts", {})
    if (
        counts.get("actual_cases") != B2_EXPECTED_CASES
        or counts.get("actual_group_records") != B2_EXPECTED_GROUP_RECORDS
        or counts.get("paired_rows") != B2_EXPECTED_PAIRED_ROWS
        or counts.get("window_diagnostic_rows") != B2_EXPECTED_WINDOW_ROWS
    ):
        raise PreflightError(f"B2 计数不符：{counts}")
    hashes = status.get("hashes", {})
    inputs = status.get("inputs", {})
    _verify_recorded_sha(d / "cases.jsonl", inputs.get("cases_sha256"), "b/matrix/cases.jsonl")
    _verify_recorded_sha(d / "groups.jsonl", hashes.get("groups_sha256"), "b/matrix/groups.jsonl")
    _verify_recorded_sha(d / "paired.csv", hashes.get("paired_sha256"), "b/matrix/paired.csv")
    _verify_recorded_sha(
        d / "window-diagnostic.csv", hashes.get("window_sha256"), "b/matrix/window-diagnostic.csv"
    )
    _validate_matrix_rows(
        U.read_jsonl(d / "cases.jsonl"),
        U.read_jsonl(d / "groups.jsonl"),
        _read_csv_dicts(d / "paired.csv"),
        _read_csv_dicts(d / "window-diagnostic.csv"),
        raise_error=PreflightError,
    )
    _check_core_sources(research_root, status.get("source_sha256", {}), "B2")
    return status


def _verify_recorded_sha(path: Path, expected: Optional[str], what: str) -> None:
    if not expected:
        raise PreflightError(f"{what} 缺少记录哈希")
    actual = U.sha256_file(path)
    if actual != expected:
        raise PreflightError(
            f"{what} 与记录哈希不一致：当前 {actual} != 记录 {expected}（文件被修改或来自其他运行）"
        )


def _check_core_sources(research_root: Path, recorded: Dict[str, str], what: str) -> None:
    changed = [
        rel
        for rel in CORE_SOURCE_FILES
        if not (research_root / rel).exists()
        or U.sha256_file(research_root / rel) != recorded.get(rel)
    ]
    if changed:
        raise PreflightError(
            f"{what} 后核心实验实现/样本生成逻辑已变化：{changed}（需重跑受影响的阶段）"
        )


def _require_file(path: Path, what: str) -> Path:
    if not path.exists():
        raise PreflightError(f"{what} 缺失：{path}")
    return path


def _read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(U_csv_reader(f))


def _refuse_existing(batch_dir: Path, names: Sequence[str]) -> None:
    existing = [n for n in names if (batch_dir / n).exists()]
    if existing:
        raise PreflightError(f"输出目录已有同名结果，拒绝混写：{batch_dir} -> {existing}")


# --------------------------------------------------------------------------- 快照差异工具
def clone_snapshot(snap: CacheSnapshot) -> CacheSnapshot:
    return CacheSnapshot(
        kv={i: {"keys": e["keys"].clone(), "values": e["values"].clone()} for i, e in snap.kv.items()},
        rec={
            i: {
                "recurrent_states": None if e["recurrent_states"] is None else e["recurrent_states"].clone(),
                "conv_states": None if e["conv_states"] is None else e["conv_states"].clone(),
            }
            for i, e in snap.rec.items()
        },
    )


def snapshots_equal(a: CacheSnapshot, b: CacheSnapshot) -> Tuple[bool, Optional[str]]:
    if set(a.kv) != set(b.kv) or set(a.rec) != set(b.rec):
        return False, "层集合不一致"
    for layer, entry in a.kv.items():
        for name in ("keys", "values"):
            ta, tb = entry[name], b.kv[layer][name]
            if ta is None or tb is None or ta.shape != tb.shape or not torch.equal(ta, tb):
                return False, f"layer {layer} {name} 变化"
    for layer, entry in a.rec.items():
        for name in ("recurrent_states", "conv_states"):
            ta, tb = entry[name], b.rec[layer][name]
            if ta is None and tb is None:
                continue
            if ta is None or tb is None or ta.shape != tb.shape or not torch.equal(ta, tb):
                return False, f"layer {layer} {name} 变化"
    return True, None


# --------------------------------------------------------------------------- 四组执行
def group_channels(group: str, old: CacheSnapshot, drop: CacheSnapshot, exact: CacheSnapshot):
    """A=KV_exact+S_exact, B=KV_drop+S_exact, C=KV_exact+S_old, D=KV_drop+S_old。"""
    if group == "A":
        return exact, exact
    if group == "B":
        return drop, exact
    if group == "C":
        return exact, old
    if group == "D":
        return drop, old
    raise ValueError(f"未知组别：{group!r}")


@torch.inference_mode()
def head_state_stats(old: CacheSnapshot, exact: CacheSnapshot, info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """逐层、逐 GDN 头与 Conv 状态相对偏差（FP32，保存分子/分母/相对值）。"""
    rec_layers = list(info["recurrent_layers"])
    if len(rec_layers) != 24:
        raise RuntimeError(f"GDN 层数 {len(rec_layers)} != 24")
    rows: List[Dict[str, Any]] = []
    for layer in rec_layers:
        r_old = old.rec[layer]["recurrent_states"]
        r_exact = exact.rec[layer]["recurrent_states"]
        if r_old is None or r_exact is None:
            raise RuntimeError(f"layer {layer}: GDN 状态缺失")
        if r_old.ndim != 4 or r_old.shape[1] != 32:
            raise RuntimeError(f"layer {layer}: GDN 形状 {tuple(r_old.shape)} 不含 32 个 Value 头")
        if r_old.shape != r_exact.shape:
            raise RuntimeError(f"layer {layer}: GDN 形状不一致 {tuple(r_old.shape)} vs {tuple(r_exact.shape)}")
        for head in range(r_old.shape[1]):
            rel = U.relative_frobenius(r_old[0, head], r_exact[0, head], floor=1e-8)
            rows.append(
                {
                    "channel": "gdn",
                    "layer": int(layer),
                    "head": int(head),
                    "num": rel["num"],
                    "den": rel["den"],
                    "rel": rel["rel"],
                }
            )
        c_old = old.rec[layer]["conv_states"]
        c_exact = exact.rec[layer]["conv_states"]
        if c_old is None or c_exact is None:
            raise RuntimeError(f"layer {layer}: Conv 状态缺失")
        rel_c = U.relative_frobenius(c_old, c_exact, floor=1e-8)
        rows.append(
            {
                "channel": "conv",
                "layer": int(layer),
                "head": -1,
                "num": rel_c["num"],
                "den": rel_c["den"],
                "rel": rel_c["rel"],
            }
        )
    return rows


def _clone_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits.detach().clone()


@torch.inference_mode()
def execute_case(
    model,
    case: Dict[str, Any],
    rope: R.RopeSpec,
    info: Dict[str, Any],
    *,
    order: Sequence[str] = GROUPS,
    want_state_stats: bool = False,
    want_no_edit_heads: bool = False,
    window_ws: Sequence[int] = (),
    no_edit_live: bool = False,
    check_snapshot_immutability: bool = True,
) -> Dict[str, Any]:
    """执行一例的四组独立恢复与问题探测，并（可选）收集状态偏差与窗口诊断。"""
    case_id = case["case_id"]
    P, X, S, Q = case["prefix_ids"], case["removed_ids"], case["suffix_ids"], case["query_ids"]
    if P.ndim != 1 or X.ndim != 1 or S.ndim != 1 or Q.ndim != 1:
        raise ValueError(f"{case_id}: P/X/S/Q 必须是一维 Token 序列")
    delta = int(X.numel())
    d = int(S.numel())
    expected_start = int(P.numel()) + d
    timings: Dict[str, float] = {}

    old_ids = torch.cat([P, X, S])
    edited_ids = torch.cat([P, S])

    t0 = time.perf_counter()
    old_live = R.prefill(model, old_ids)
    t_prefill_old = time.perf_counter() - t0
    t0 = time.perf_counter()
    old = R.snapshot(old_live)
    t_snap_old = time.perf_counter() - t0
    del old_live

    t0 = time.perf_counter()
    exact_live = R.prefill(model, edited_ids)
    t_prefill_edit = time.perf_counter() - t0
    t0 = time.perf_counter()
    exact = R.snapshot(exact_live)
    t_snap_edit = time.perf_counter() - t0
    no_edit_logits = None
    if no_edit_live:
        no_edit_logits, _ = R.probe(model, exact_live, Q, "tokenwise")
    del exact_live
    timings.update(
        {
            "prefill_old_s": t_prefill_old,
            "snapshot_old_s": t_snap_old,
            "prefill_edited_s": t_prefill_edit,
            "snapshot_edited_s": t_snap_edit,
        }
    )

    old_ref = clone_snapshot(old) if check_snapshot_immutability else None
    exact_ref = clone_snapshot(exact) if check_snapshot_immutability else None

    drop, drop_stats = Bedit.drop_kv_with_stats(
        old,
        int(P.numel()),
        int(P.numel()) + delta,
        rope=rope,
        expected_layers=info["attention_layers"],
    )
    if int(drop_stats["target_len"]) != expected_start:
        raise RuntimeError(f"{case_id}: drop 后 KV 长度 {drop_stats['target_len']} != {expected_start}")

    stats_rows = head_state_stats(old, exact, info) if want_state_stats else None

    logits_by_group: Dict[str, torch.Tensor] = {}
    restore_s: Dict[str, float] = {}
    probe_s: Dict[str, float] = {}
    question_starts: Dict[str, int] = {}
    no_edit_head_stats: Optional[List[Dict[str, Any]]] = None
    for group in order:
        kv_src, rec_src = group_channels(group, old, drop, exact)
        t0 = time.perf_counter()
        live = R.restore(model, kv_src, rec_src)
        restore_s[group] = time.perf_counter() - t0
        q_start = R.kv_length(live)
        if q_start != expected_start:
            raise RuntimeError(f"{case_id} 组 {group}: 问题起始位置 {q_start} != {expected_start}")
        if want_no_edit_heads and group == "A" and no_edit_head_stats is None:
            # 无编辑恢复的实际逐头比较：A 组恢复后的 GDN 状态 vs exact 快照（无需额外前向）
            restored_snap = R.snapshot(live)
            rows = head_state_stats(restored_snap, exact, info)
            no_edit_head_stats = [
                {
                    "case_id": case_id,
                    "source": "no_edit_restore",
                    "layer": row["layer"],
                    "head": row["head"],
                    "num": row["num"],
                    "den": row["den"],
                    "rel": row["rel"],
                }
                for row in rows
                if row["channel"] == "gdn"
            ]
            del restored_snap
        t0 = time.perf_counter()
        logits, after = R.probe(model, live, Q, "tokenwise")
        probe_s[group] = time.perf_counter() - t0
        if R.kv_length(after) != expected_start + int(Q.numel()):
            raise RuntimeError(f"{case_id} 组 {group}: 问题续写后 KV 长度不符")
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{case_id} 组 {group}: logits 含非有限值")
        logits_by_group[group] = logits
        question_starts[group] = q_start
        del live, after

    ref_logits = logits_by_group["A"]
    kl = {g: U.kl_divergence(ref_logits, logits_by_group[g]) for g in GROUPS}
    top1 = {g: U.top1_mismatch(ref_logits, logits_by_group[g]) for g in GROUPS}
    preferred = {g: U.top1_token(logits_by_group[g]) for g in GROUPS}
    if kl["A"] != 0.0 or top1["A"] != 0:
        raise RuntimeError(f"{case_id}: A 组自参照 KL/Top-1 非零")

    windows: List[Dict[str, Any]] = []
    for w in window_ws:
        if w > d:
            raise ValueError(f"{case_id}: 窗口 {w} 超过后缀长度 {d}")
        mod_kv = {
            i: {"keys": e["keys"].clone(), "values": e["values"].clone()}
            for i, e in drop.kv.items()
        }
        start, end = int(P.numel()), int(P.numel()) + int(w)
        for i, e in mod_kv.items():
            e["keys"][..., start:end, :] = exact.kv[i]["keys"][..., start:end, :]
            e["values"][..., start:end, :] = exact.kv[i]["values"][..., start:end, :]
        mod_snap = CacheSnapshot(kv=mod_kv, rec={})
        t0 = time.perf_counter()
        live = R.restore(model, mod_snap, old)
        lg, after = R.probe(model, live, Q, "tokenwise")
        elapsed = time.perf_counter() - t0
        windows.append(
            {
                "case_id": case_id,
                "task_id": case["task_id"],
                "kind": case["kind"],
                "delta": case["delta"],
                "d": case["d"],
                "position": case["position"],
                "w": int(w),
                "kl": U.kl_divergence(ref_logits, lg),
                "top1_mismatch": U.top1_mismatch(ref_logits, lg),
                "preferred_token_id": U.top1_token(lg),
                "elapsed_s": elapsed,
            }
        )
        del live, after, mod_snap, mod_kv

    if check_snapshot_immutability:
        ok_old, reason_old = snapshots_equal(old, old_ref)
        ok_exact, reason_exact = snapshots_equal(exact, exact_ref)
        if not (ok_old and ok_exact):
            raise RuntimeError(f"{case_id}: 源快照被修改（old={reason_old}, exact={reason_exact}）")
        del old_ref, exact_ref

    no_edit = None
    if no_edit_live:
        no_edit = {
            "kl_vs_A": U.kl_divergence(no_edit_logits, ref_logits),
            "max_abs_diff": U.max_abs_diff(no_edit_logits, ref_logits),
            "top1_mismatch": U.top1_mismatch(no_edit_logits, ref_logits),
        }

    total_s = (
        timings["prefill_old_s"]
        + timings["snapshot_old_s"]
        + timings["prefill_edited_s"]
        + timings["snapshot_edited_s"]
        + sum(restore_s.values())
        + sum(probe_s.values())
    )
    return {
        "case_id": case_id,
        "question_start": expected_start,
        "logits": logits_by_group,
        "kl": kl,
        "top1": top1,
        "preferred": preferred,
        "restore_s": restore_s,
        "probe_s": probe_s,
        "question_starts": question_starts,
        "timings": timings,
        "total_s": total_s,
        "drop_stats": drop_stats,
        "state_stats": stats_rows,
        "no_edit_head_stats": no_edit_head_stats,
        "window": windows,
        "no_edit": no_edit,
    }


def make_group_rows(case: Dict[str, Any], outcome: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for group in GROUPS:
        rows.append(
            {
                "case_id": case["case_id"],
                "task_id": case["task_id"],
                "group": group,
                "preferred_token_id": outcome["preferred"][group],
                "top1_match": int(outcome["top1"][group] == 0),
                "top1_mismatch": outcome["top1"][group],
                "kl": outcome["kl"][group],
                "question_start_position": outcome["question_starts"][group],
                "elapsed_s": outcome["restore_s"][group] + outcome["probe_s"][group],
                "restore_s": outcome["restore_s"][group],
                "probe_s": outcome["probe_s"][group],
                "kind": case["kind"],
                "delta": case["delta"],
                "d": case["d"],
                "position": case["position"],
            }
        )
    return rows


def make_paired_row(
    case: Dict[str, Any],
    outcome: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    kl, top1 = outcome["kl"], outcome["top1"]
    row = {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "kind": case["kind"],
        "delta": case["delta"],
        "position": case["position"],
        "d": case["d"],
        "evidence": case["source"].get("evidence", ""),
        "gold": case["gold"],
        "stale": "" if case["stale"] is None else case["stale"],
        "kl_A": kl["A"],
        "kl_B": kl["B"],
        "kl_C": kl["C"],
        "kl_D": kl["D"],
        "top1_A": top1["A"],
        "top1_B": top1["B"],
        "top1_C": top1["C"],
        "top1_D": top1["D"],
        "preferred_token_A": outcome["preferred"]["A"],
        "preferred_token_B": outcome["preferred"]["B"],
        "preferred_token_C": outcome["preferred"]["C"],
        "preferred_token_D": outcome["preferred"]["D"],
        "kv_increment": kl["B"] - kl["A"],
        "rec_increment": kl["C"] - kl["A"],
        "joint_increment": kl["D"] - kl["A"],
        "interaction": U.interaction_effect(kl["A"], kl["B"], kl["C"], kl["D"]),
    }
    if extra:
        row.update(extra)
    return row


# --------------------------------------------------------------------------- 冒烟自检
@torch.inference_mode()
def check_empty_deletion(
    model,
    smoke: Sequence[Dict[str, Any]],
    rope: R.RopeSpec,
    info: Dict[str, Any],
) -> Dict[str, Any]:
    """空删除（Δ=0）：不旋转、逐位复制，四组输出一致。"""
    rows = []
    for json_case in smoke[:3]:
        case = Bcases.from_json_row(json_case)
        P, S, Q = case["prefix_ids"], case["suffix_ids"], case["query_ids"]
        edited_ids = torch.cat([P, S])
        live = R.prefill(model, edited_ids)
        snap = R.snapshot(live)
        del live
        start = int(P.numel())
        dropped, stats = Bedit.drop_kv_with_stats(
            snap, start, start, rope=rope, expected_layers=info["attention_layers"]
        )
        bitwise = all(
            torch.equal(dropped.kv[i]["keys"], snap.kv[i]["keys"])
            and torch.equal(dropped.kv[i]["values"], snap.kv[i]["values"])
            for i in snap.kv
        )
        no_rotation = stats["delta"] == 0 and stats["rotated"] is False
        logits = {}
        for group in GROUPS:
            kv_src, rec_src = group_channels(group, snap, dropped, snap)
            cache = R.restore(model, kv_src, rec_src)
            lg, after = R.probe(model, cache, Q, "tokenwise")
            logits[group] = lg
            del cache, after
        pairwise = max(
            U.max_abs_diff(logits[a], logits[b])
            for i, a in enumerate(GROUPS)
            for b in GROUPS[i + 1 :]
        )
        ok = bool(bitwise and no_rotation and pairwise <= RECOVERY_TOL)
        rows.append(
            {
                "case_id": case["case_id"],
                "drop_bitwise_identical": bool(bitwise),
                "no_rotation": bool(no_rotation),
                "max_pairwise_logit_diff": pairwise,
                "pass": ok,
            }
        )
    return {"cases": rows, "pass": all(r["pass"] for r in rows)}


@torch.inference_mode()
def check_zero_distance_fork(
    model,
    all_cases: Sequence[Dict[str, Any]],
    rope: R.RopeSpec,
    info: Dict[str, Any],
    chunk_lengths: Sequence[int],
) -> Dict[str, Any]:
    """零距离同源分叉：从同一 P 快照续写 X 得 old 再删 X，前缀 K/V 必须逐位不变且不旋转。"""
    rows = []
    block = max(chunk_lengths) if chunk_lengths else 1
    for json_case in Bcases.representative_cross_length_cases(all_cases):
        case = Bcases.from_json_row(json_case)
        P, X, Q = case["prefix_ids"], case["removed_ids"], case["query_ids"]
        p_len, delta = int(P.numel()), int(X.numel())
        base_live = R.prefill(model, P)
        exact = R.snapshot(base_live)
        del base_live
        fork_live = R.restore(model, exact, exact)
        R.continue_tokens(model, fork_live, X, block_size=block if chunk_lengths else 1)
        old = R.snapshot(fork_live)
        del fork_live
        dropped, stats = Bedit.drop_kv_with_stats(
            old, p_len, p_len + delta, rope=rope, expected_layers=info["attention_layers"]
        )
        prefix_bitwise = all(
            torch.equal(dropped.kv[i]["keys"], exact.kv[i]["keys"])
            and torch.equal(dropped.kv[i]["values"], exact.kv[i]["values"])
            for i in exact.kv
        )
        no_rotation = stats["rotated"] is False and stats["delta"] == delta and stats["suffix_len"] == 0
        logits = {}
        for group in GROUPS:
            kv_src, rec_src = group_channels(group, old, dropped, exact)
            cache = R.restore(model, kv_src, rec_src)
            lg, after = R.probe(model, cache, Q, "tokenwise")
            logits[group] = lg
            del cache, after
        ab = U.max_abs_diff(logits["A"], logits["B"])
        cd = U.max_abs_diff(logits["C"], logits["D"])
        ac_info = U.max_abs_diff(logits["A"], logits["C"])
        ok = bool(prefix_bitwise and no_rotation and ab <= RECOVERY_TOL and cd <= RECOVERY_TOL)
        rows.append(
            {
                "case_id": case["case_id"],
                "kind": case["kind"],
                "delta": delta,
                "p_len": p_len,
                "continuation_block": int(block if chunk_lengths else 1),
                "prefix_kv_bitwise_unchanged": bool(prefix_bitwise),
                "no_rotation": bool(no_rotation),
                "ab_max_abs": ab,
                "cd_max_abs": cd,
                "ac_info_max_abs": ac_info,
                "pass": ok,
            }
        )
    return {"cases": rows, "pass": all(r["pass"] for r in rows)}


@torch.inference_mode()
def check_cross_length(
    model,
    all_cases: Sequence[Dict[str, Any]],
    rope: R.RopeSpec,
    info: Dict[str, Any],
) -> Dict[str, Any]:
    """跨长度标定：空后缀下整段预填充 P+X 与 P，记录 A/B、C/D 的 KL 与 Top-1 翻转。"""
    rows = []
    for json_case in Bcases.representative_cross_length_cases(all_cases):
        case = Bcases.from_json_row(json_case)
        P, X, Q = case["prefix_ids"], case["removed_ids"], case["query_ids"]
        p_len, delta = int(P.numel()), int(X.numel())
        live_old = R.prefill(model, torch.cat([P, X]))
        old = R.snapshot(live_old)
        del live_old
        live_exact = R.prefill(model, P)
        exact = R.snapshot(live_exact)
        del live_exact
        dropped, stats = Bedit.drop_kv_with_stats(
            old, p_len, p_len + delta, rope=rope, expected_layers=info["attention_layers"]
        )
        retained_ok = all(
            torch.equal(dropped.kv[i]["keys"], old.kv[i]["keys"][..., :p_len, :])
            and torch.equal(dropped.kv[i]["values"], old.kv[i]["values"][..., :p_len, :])
            for i in old.kv
        )
        positions_ok = (
            stats["target_len"] == p_len and stats["suffix_len"] == 0 and stats["rotated"] is False
        )
        logits = {}
        for group in GROUPS:
            kv_src, rec_src = group_channels(group, old, dropped, exact)
            cache = R.restore(model, kv_src, rec_src)
            lg, after = R.probe(model, cache, Q, "tokenwise")
            logits[group] = lg
            del cache, after
        rows.append(
            {
                "case_id": case["case_id"],
                "kind": case["kind"],
                "delta": delta,
                "p_len": p_len,
                "d": 0,
                "retained_kv_bitwise_equal_old_slice": bool(retained_ok),
                "no_rotation": bool(stats["rotated"] is False),
                "positions_ok": bool(positions_ok),
                "ab_kl": U.kl_divergence(logits["A"], logits["B"]),
                "ab_max_abs": U.max_abs_diff(logits["A"], logits["B"]),
                "ab_top1_flip": U.top1_mismatch(logits["A"], logits["B"]),
                "cd_kl": U.kl_divergence(logits["C"], logits["D"]),
                "cd_max_abs": U.max_abs_diff(logits["C"], logits["D"]),
                "cd_top1_flip": U.top1_mismatch(logits["C"], logits["D"]),
                "structural_pass": bool(retained_ok and stats["rotated"] is False and positions_ok),
            }
        )
    return {"cases": rows, "structural_pass": all(r["structural_pass"] for r in rows)}


@torch.inference_mode()
def check_same_text_chunking(
    model,
    all_matrix: Sequence[Dict[str, Any]],
    all_distance: Sequence[Dict[str, Any]],
    rope: R.RopeSpec,
    info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """相同文本分块对照：整段计算 vs 留最后 1 个 Token 单步接续。"""
    by_id = {c["case_id"]: c for c in all_matrix}
    dist_by_id = {c["case_id"]: c for c in all_distance}
    samples: List[Tuple[str, Dict[str, Any]]] = []
    for task_idx in (0, 1):
        for kind in Bcases.MATRIX_KINDS:
            samples.append(("matrix", by_id[f"m{task_idx:02d}-{kind}-dx256-p512"]))
            samples.append(("distance", dist_by_id[f"dist-t{task_idx:02d}-{kind}-d4096"]))
    obs: List[Dict[str, Any]] = []
    for design, json_case in samples:
        case = Bcases.from_json_row(json_case)
        P, S, Q = case["prefix_ids"], case["suffix_ids"], case["query_ids"]
        hist = torch.cat([P, S])
        live_w = R.prefill(model, hist)
        snap_w = R.snapshot(live_w)
        del live_w
        cache = R.restore(model, snap_w, snap_w)
        logits_w, after = R.probe(model, cache, Q, "tokenwise")
        del cache, after

        live_p = R.prefill(model, hist[:-1])
        snap_p = R.snapshot(live_p)
        R.continue_tokens(model, live_p, hist[-1:], block_size=1)
        snap_tail = R.snapshot(live_p)
        del live_p, snap_p
        cache = R.restore(model, snap_tail, snap_tail)
        logits_t, after = R.probe(model, cache, Q, "tokenwise")
        del cache, after

        state_rows = head_state_stats(snap_tail, snap_w, info)
        obs.append(
            {
                "design": design,
                "case_id": json_case["case_id"],
                "kind": json_case["kind"],
                "history_len": int(hist.numel()),
                "kl": U.kl_divergence(logits_w, logits_t),
                "max_abs_diff": U.max_abs_diff(logits_w, logits_t),
                "top1_mismatch": U.top1_mismatch(logits_w, logits_t),
                "state_rows": state_rows,
            }
        )
        del snap_w, snap_tail
    return obs


@torch.inference_mode()
def check_order_swap(
    model,
    smoke: Sequence[Dict[str, Any]],
    outcomes: Dict[str, Dict[str, Any]],
    rope: R.RopeSpec,
    info: Dict[str, Any],
) -> Dict[str, Any]:
    """交换执行顺序（D,C,B,A）重跑，比较各组输出并检查源快照不变。"""
    rows = []
    for json_case in smoke:
        case = Bcases.from_json_row(json_case)
        out = execute_case(
            model,
            case,
            rope,
            info,
            order=("D", "C", "B", "A"),
            check_snapshot_immutability=True,
        )
        orig = outcomes[case["case_id"]]
        diffs = {
            group: U.max_abs_diff(out["logits"][group], orig["logits"][group]) for group in GROUPS
        }
        max_diff = max(diffs.values())
        ok = bool(max_diff <= RECOVERY_TOL)
        rows.append(
            {
                "case_id": case["case_id"],
                "max_abs_diff": max_diff,
                "group_diffs": diffs,
                "pass": ok,
            }
        )
    return {"cases": rows, "pass": all(r["pass"] for r in rows)}


@torch.inference_mode()
def measure_state_stats_seconds(
    model, smoke: Sequence[Dict[str, Any]], rope: R.RopeSpec, info: Dict[str, Any], repeats: int = 3
) -> float:
    """测量单例逐层逐头统计耗时（用于 B3 预算）。"""
    case = Bcases.from_json_row(smoke[0])
    P, X, S = case["prefix_ids"], case["removed_ids"], case["suffix_ids"]
    live_old = R.prefill(model, torch.cat([P, X, S]))
    old = R.snapshot(live_old)
    del live_old
    live_exact = R.prefill(model, torch.cat([P, S]))
    exact = R.snapshot(live_exact)
    del live_exact
    times = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        head_state_stats(old, exact, info)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times))


@torch.inference_mode()
def measure_window_probe_seconds(
    model,
    case: Dict[str, Any],
    rope: R.RopeSpec,
    info: Dict[str, Any],
    ws: Sequence[int] = WINDOW_WS,
    repeats: int = 3,
) -> List[Dict[str, float]]:
    """测量窗口探测的“KV 切片替换 + 恢复 + 问题续写”耗时（不含历史预填充）。"""
    P, X, S, Q = case["prefix_ids"], case["removed_ids"], case["suffix_ids"], case["query_ids"]
    p_len, delta, d = int(P.numel()), int(X.numel()), int(S.numel())
    live_old = R.prefill(model, torch.cat([P, X, S]))
    old = R.snapshot(live_old)
    del live_old
    live_exact = R.prefill(model, torch.cat([P, S]))
    exact = R.snapshot(live_exact)
    del live_exact
    drop, _ = Bedit.drop_kv_with_stats(old, p_len, p_len + delta, rope=rope, expected_layers=info["attention_layers"])

    def run_once(w: int) -> Dict[str, float]:
        start, end = p_len, p_len + int(w)
        timer = U.SegmentTimer()
        with timer.time("replace"):
            mod_kv = {
                i: {"keys": e["keys"].clone(), "values": e["values"].clone()}
                for i, e in drop.kv.items()
            }
            for i, e in mod_kv.items():
                e["keys"][..., start:end, :] = exact.kv[i]["keys"][..., start:end, :]
                e["values"][..., start:end, :] = exact.kv[i]["values"][..., start:end, :]
        mod_snap = CacheSnapshot(kv=mod_kv, rec={})
        with timer.time("restore"):
            live = R.restore(model, mod_snap, old)
        with timer.time("probe"):
            R.probe(model, live, Q, "tokenwise")
        del live, mod_kv, mod_snap
        replace_s = timer.segments["replace"][-1]
        restore_s = timer.segments["restore"][-1]
        probe_s = timer.segments["probe"][-1]
        return {
            "w": int(w),
            "replace_s": replace_s,
            "restore_s": restore_s,
            "probe_s": probe_s,
            "total_s": replace_s + restore_s + probe_s,
        }

    rows: List[Dict[str, float]] = []
    for w in ws:
        if int(w) > d:
            raise ValueError(f"窗口 {w} 超过后缀长度 {d}")
        run_once(int(w))  # 预热一次
        samples = [run_once(int(w)) for _ in range(repeats)]
        rows.append(
            {
                "w": int(w),
                "replace_s": statistics.median(s["replace_s"] for s in samples),
                "restore_s": statistics.median(s["restore_s"] for s in samples),
                "probe_s": statistics.median(s["probe_s"] for s in samples),
                "total_s": statistics.median(s["total_s"] for s in samples),
                "repeats": repeats,
            }
        )
    return rows


# --------------------------------------------------------------------------- 噪声标定
CHUNK_CONTROL_CASES = 8
HEAD_NOISE_COLUMNS = ["case_id", "source", "layer", "head", "num", "den", "rel"]


def _finite(*values: Any) -> bool:
    return all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        for v in values
    )


def recompute_tau_head(
    head_rows: Sequence[Dict[str, Any]], rec_layers: Sequence[int], n_heads: int
) -> Tuple[Dict[str, Any], List[str]]:
    """从逐头原始观测复算 τH（含不可判定标记）；返回 (tau_head, errors)。"""
    errors: List[str] = []
    expected = {(int(layer), head) for layer in rec_layers for head in range(n_heads)}
    grouped: Dict[Tuple[str, str], Dict[Tuple[int, int], Dict[str, Any]]] = {}
    rels: Dict[Tuple[int, int], List[float]] = {k: [] for k in expected}
    dens: Dict[Tuple[int, int], List[float]] = {k: [] for k in expected}
    for row in head_rows:
        source = str(row.get("source", ""))
        case_id = str(row.get("case_id", ""))
        try:
            layer, head = int(row.get("layer", -1)), int(row.get("head", -1))
            num, den, rel = float(row.get("num")), float(row.get("den")), float(row.get("rel"))
        except (TypeError, ValueError):
            errors.append(f"逐头观测无法解析：{source}/{case_id} {row}")
            continue
        if not _finite(num, den, rel) or num < 0 or den < 0 or rel < 0:
            errors.append(
                f"逐头观测含非有限或异常值：{source}/{case_id} layer={layer} head={head} num={num} den={den} rel={rel}"
            )
            continue
        key = (layer, head)
        if key not in expected:
            errors.append(f"逐头观测出现未预期层/头：{source}/{case_id} layer={layer} head={head}")
            continue
        bucket = grouped.setdefault((source, case_id), {})
        if key in bucket:
            errors.append(f"逐头观测重复：{source}/{case_id} layer={layer} head={head}")
            continue
        bucket[key] = row
        rels[key].append(rel)
        dens[key].append(den)
    for (source, case_id), bucket in grouped.items():
        missing = expected - set(bucket)
        if missing:
            errors.append(
                f"逐头观测缺头：{source}/{case_id} 缺失 {len(missing)} 个（如 {sorted(missing)[:5]}）"
            )
    tau_head: Dict[str, Any] = {}
    undetermined: List[str] = []
    for layer, head in sorted(expected):
        label = f"{layer}:{head}"
        values = rels[(layer, head)]
        dmax = max(dens[(layer, head)], default=0.0)
        if not values:
            errors.append(f"层 {layer} 头 {head} 缺少任何逐头观测")
            tau_head[label] = {
                "layer": layer,
                "head": head,
                "tau": None,
                "undetermined": True,
                "max_den": dmax,
                "observations": 0,
            }
            undetermined.append(label)
            continue
        entry: Dict[str, Any] = {
            "layer": layer,
            "head": head,
            "undetermined": bool(dmax < DEN_FLOOR),
            "max_den": dmax,
            "observations": len(values),
        }
        if entry["undetermined"]:
            entry["tau"] = None
            undetermined.append(label)
        else:
            entry["tau"] = max(max(values), TAU_H_FLOOR)
        tau_head[label] = entry
    return tau_head, errors


def _validate_conv_rows(
    conv_rows: Sequence[Dict[str, Any]], rec_layers: Sequence[int], chunk_cases: Optional[Sequence[str]] = None
) -> List[str]:
    errors: List[str] = []
    expected_layers = {int(layer) for layer in rec_layers}
    seen: Dict[str, set] = {}
    for row in conv_rows:
        case_id = str(row.get("case_id", ""))
        layer = int(row.get("layer", -1))
        try:
            num, den, rel = float(row.get("num")), float(row.get("den")), float(row.get("rel"))
        except (TypeError, ValueError):
            errors.append(f"Conv 观测无法解析：{case_id} layer={layer}")
            continue
        if not _finite(num, den, rel) or num < 0 or den < 0 or rel < 0:
            errors.append(f"Conv 观测非有限或异常：{case_id} layer={layer}")
            continue
        if layer not in expected_layers:
            errors.append(f"Conv 观测出现未预期层：{case_id} layer={layer}")
            continue
        bucket = seen.setdefault(case_id, set())
        if layer in bucket:
            errors.append(f"Conv 观测重复：{case_id} layer={layer}")
            continue
        bucket.add(layer)
    for case_id, layers in seen.items():
        if layers != expected_layers:
            errors.append(f"Conv 观测缺层：{case_id} 缺失 {sorted(expected_layers - layers)}")
    if chunk_cases is not None:
        if set(seen) != set(chunk_cases):
            errors.append(f"Conv 观测案例集合不符：{sorted(seen)} != {sorted(chunk_cases)}")
    return errors


def validate_noise_artifact(
    noise: Dict[str, Any],
    head_rows: Sequence[Dict[str, Any]],
    rec_layers: Sequence[int],
    n_heads: int,
    *,
    expected_chunk_cases: Optional[int] = CHUNK_CONTROL_CASES,
    expected_no_edit_cases: Optional[int] = None,
    conv_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[str]:
    """校验冻结 noise 的结构、有限性与原始观测复算一致性（可离线执行）。"""
    errors: List[str] = []
    tau_kl = noise.get("tau_kl")
    if not _finite(tau_kl) or float(tau_kl) < TAU_KL_FLOOR:
        errors.append(f"tau_kl 非有限或低于下限：{tau_kl}")
    recomputed, head_errors = recompute_tau_head(head_rows, rec_layers, n_heads)
    errors.extend(head_errors)
    saved = noise.get("tau_head", {})
    if set(saved) != set(recomputed):
        errors.append(f"tau_head 头集合不完整：saved={len(saved)} recomputed={len(recomputed)}")
    else:
        for label, rec in recomputed.items():
            got = saved[label]
            if bool(got.get("undetermined")) != bool(rec["undetermined"]):
                errors.append(f"{label} 不可判定标记与原始观测复算不一致")
            if rec["tau"] is None:
                if got.get("tau") is not None:
                    errors.append(f"{label} 应为不可判定，但保存了 tau={got.get('tau')}")
            elif not _finite(got.get("tau")) or abs(float(got["tau"]) - float(rec["tau"])) > 1e-12:
                errors.append(f"{label} tau={got.get('tau')} 与原始观测复算 {rec['tau']} 不一致")
    saved_undetermined = sorted(k for k, v in saved.items() if v.get("undetermined"))
    if sorted(noise.get("undetermined_heads", [])) != saved_undetermined:
        errors.append("undetermined_heads 与 tau_head 标记不一致")
    chunk_rows = [r for r in head_rows if r.get("source") == "same_text_chunking"]
    chunk_cases = {str(r.get("case_id")) for r in chunk_rows}
    if expected_chunk_cases is not None:
        if len(chunk_cases) != expected_chunk_cases:
            errors.append(f"同文本分块对照案例数 {len(chunk_cases)} != {expected_chunk_cases}")
        expected_rows = expected_chunk_cases * len(rec_layers) * n_heads
        if len(chunk_rows) != expected_rows:
            errors.append(f"同文本分块逐头观测行数 {len(chunk_rows)} != {expected_rows}")
    no_edit_rows = [r for r in head_rows if r.get("source") == "no_edit_restore"]
    if expected_no_edit_cases is not None:
        no_edit_cases = {str(r.get("case_id")) for r in no_edit_rows}
        if len(no_edit_cases) != expected_no_edit_cases:
            errors.append(f"无编辑恢复观测案例数 {len(no_edit_cases)} != {expected_no_edit_cases}")
        expected_rows = expected_no_edit_cases * len(rec_layers) * n_heads
        if len(no_edit_rows) != expected_rows:
            errors.append(f"无编辑恢复观测行数 {len(no_edit_rows)} != {expected_rows}")
    if conv_rows is not None:
        errors.extend(_validate_conv_rows(conv_rows, rec_layers, chunk_cases or None))
    return errors


def build_noise(
    no_edit_observations: Sequence[Dict[str, Any]],
    cross_checks: Dict[str, Any],
    chunking_observations: Sequence[Dict[str, Any]],
    head_rows: Sequence[Dict[str, Any]],
    conv_rows: Sequence[Dict[str, Any]],
    rec_layers: Sequence[int],
    n_heads: int = 32,
    *,
    expected_chunk_cases: int = CHUNK_CONTROL_CASES,
    expected_no_edit_cases: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """冻结 τKL 与逐头 τH；保留逐头原始观测并校验有限值/结构。返回 (noise, errors)。"""
    errors: List[str] = []
    kl_values: List[float] = [TAU_KL_FLOOR]

    def add_kl(value: Any, label: str) -> None:
        if not _finite(value):
            errors.append(f"{label} KL 非有限：{value}")
            return
        value = float(value)
        if value < 0:
            errors.append(f"{label} KL 为负：{value}")
            return
        kl_values.append(value)

    for row in no_edit_observations:
        add_kl(row["kl"] if "kl" in row else row["kl_vs_A"], f"no_edit:{row.get('case_id')}")
    for row in cross_checks.get("cases", []):
        add_kl(row.get("ab_kl"), f"cross_ab:{row.get('case_id')}")
        add_kl(row.get("cd_kl"), f"cross_cd:{row.get('case_id')}")
    for row in chunking_observations:
        add_kl(row.get("kl"), f"same_text_chunking:{row.get('case_id')}")
    tau_kl = max(kl_values)

    tau_head, head_errors = recompute_tau_head(head_rows, rec_layers, n_heads)
    errors.extend(head_errors)
    errors.extend(_validate_conv_rows(conv_rows, rec_layers))
    undetermined = sorted(k for k, v in tau_head.items() if v["undetermined"])

    noise: Dict[str, Any] = {
        "tau_kl": tau_kl,
        "tau_head": tau_head,
        "undetermined_heads": undetermined,
        "floor": {"tau_kl": TAU_KL_FLOOR, "tau_h": TAU_H_FLOOR, "den_floor": DEN_FLOOR},
        "sources": {
            "tau_kl": ["no_edit_replay", "cross_length", "same_text_chunking"],
            "tau_head": ["no_edit_restore", "same_text_chunking"],
        },
        "no_edit_observations": list(no_edit_observations),
        "cross_length_observations": cross_checks,
        "same_text_chunking_observations": list(chunking_observations),
        "same_text_chunking_conv": list(conv_rows),
        "raw_head_observations": [],
        "errors": [],
    }
    errors.extend(
        validate_noise_artifact(
            noise,
            head_rows,
            rec_layers,
            n_heads,
            expected_chunk_cases=expected_chunk_cases,
            expected_no_edit_cases=expected_no_edit_cases,
            conv_rows=conv_rows,
        )
    )
    # 去重保持顺序
    noise["errors"] = list(dict.fromkeys(errors))
    return noise, noise["errors"]


# --------------------------------------------------------------------------- 预算（B 侧）
def _timing_bucket(timing_rows: Sequence[Dict[str, Any]]):
    hist = {
        int(r["history_len"]): r
        for r in timing_rows
        if r["scenario"] == "history_prefill" and r["mode"] == "tokenwise"
    }
    lengths = sorted(hist)

    def bucket(n: int) -> Dict[str, Any]:
        for length in lengths:
            if length >= n:
                return hist[length]
        raise PreflightError(f"长度 {n} 超过 A 阶段实测最大长度 {lengths[-1]}")

    return bucket


def update_budget_from_smoke(
    smoke_times: Sequence[Dict[str, Any]],
    a_timing_rows: Sequence[Dict[str, Any]],
    question_len_b: int,
    question_len_a: int,
    state_stats_s: float,
    available_hours: float = DEFAULT_AVAILABLE_HOURS,
    reserved_hours: Optional[Dict[str, float]] = None,
    window_probe_seconds: float = 0.0,
) -> Dict[str, Any]:
    """用 B1 实测单例耗时与长度分布重新估算正式矩阵（含窗口诊断探测）和距离扫描机时。"""
    reserved = dict(reserved_hours or DEFAULT_RESERVED_HOURS)
    stratum: Dict[Tuple[int, int], List[float]] = {}
    for row in smoke_times:
        key = (int(row["delta"]), int(row["p_len"]))
        stratum.setdefault(key, []).append(float(row["total_s"]))
    strata_median = {k: float(statistics.median(v)) for k, v in stratum.items()}
    if len(strata_median) < 9:
        raise PreflightError(f"冒烟分层不足 9 个（Δ×P 长），实际 {len(strata_median)}")
    # 每个 (Δ, P 长) 分层在正式矩阵中有 20 任务 × 2 语义 = 40 例
    matrix_inference_seconds = 40.0 * sum(strata_median.values())
    # B2 额外 40 次窗口诊断探测（恢复 + 状态替换 + 问题续写，不含历史预填充）
    window_diagnostic_seconds = float(WINDOW_PROBES_TOTAL) * float(window_probe_seconds)
    matrix_seconds = matrix_inference_seconds + window_diagnostic_seconds

    bucket = _timing_bucket(a_timing_rows)
    q_scale = question_len_b / max(question_len_a, 1)

    def case_seconds(old_len: int, edited_len: int) -> float:
        b_old, b_edit = bucket(old_len), bucket(edited_len)
        b_probe = bucket(max(old_len, edited_len))
        probe = b_probe["continue_s"] * q_scale
        total = (b_old["prefill_s"] + b_old["snapshot_s"]) + (b_edit["prefill_s"] + b_edit["snapshot_s"])
        total += 4.0 * (b_probe["restore_s"] + probe)
        return float(total)

    distance_inference_seconds = 0.0
    for d in Bcases.DISTANCE_DS:
        for _ in range(20):
            distance_inference_seconds += case_seconds(512 + 256 + d, 512 + d)
    distance_seconds = distance_inference_seconds + 100.0 * state_stats_s

    matrix_hours = matrix_seconds / 3600.0
    distance_hours = distance_seconds / 3600.0
    reserved_total = float(sum(reserved.values()))
    remaining = available_hours - reserved_total
    return {
        "method": "B1 实测分层单例耗时（矩阵推理）+ 实测窗口探测耗时×40 + A 计时分档按问题长度缩放（距离）+ 逐头统计实测开销",
        "strata_measured_seconds": {f"dx{d}-p{p}": v for (d, p), v in sorted(strata_median.items())},
        "matrix": {
            "cases": 360,
            "inference_seconds": matrix_inference_seconds,
            "window_diagnostic_probes": WINDOW_PROBES_TOTAL,
            "window_probe_seconds": float(window_probe_seconds),
            "window_diagnostic_seconds": window_diagnostic_seconds,
            "seconds": matrix_seconds,
            "hours": matrix_hours,
        },
        "distance": {
            "cases": 100,
            "inference_seconds": distance_inference_seconds,
            "state_stats_seconds": 100.0 * state_stats_s,
            "seconds": distance_seconds,
            "hours": distance_hours,
        },
        "total_hours": matrix_hours + distance_hours,
        "available_hours": available_hours,
        "reserved_hours": reserved,
        "reserved_total_hours": reserved_total,
        "remaining_after_reserved_hours": remaining,
        "fits_budget": bool(matrix_hours + distance_hours <= remaining),
    }


def _bc_counts(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """用未舍入的 KL 比较 B、C，平局单列。"""
    pairs = [(float(r["kl_B"]), float(r["kl_C"])) for r in rows]
    return {
        "b_gt_c_count": sum(b > c for b, c in pairs),
        "c_gt_b_count": sum(c > b for b, c in pairs),
        "b_eq_c_count": sum(b == c for b, c in pairs),
    }


def _summarize_paired(paired_rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """按语义汇总样本数、均值、中位数与反例计数；并按 (任务, Δ, 位置) 配对比较两类语义。"""
    columns = [
        "slice",
        "n",
        "kl_B_mean",
        "kl_B_median",
        "kl_C_mean",
        "kl_C_median",
        "kl_D_mean",
        "kl_D_median",
        "kv_increment_median",
        "rec_increment_median",
        "joint_increment_median",
        "interaction_mean",
        "interaction_median",
        "b_gt_c_count",
        "c_gt_b_count",
        "b_eq_c_count",
        "interaction_pos_count",
        "interaction_neg_count",
        "paired_retract_minus_evict_median",
        "paired_retract_gt_evict_count",
        "paired_evict_gt_retract_count",
    ]
    rows: List[Dict[str, Any]] = []
    for kind in Bcases.MATRIX_KINDS:
        sub = [r for r in paired_rows if r["kind"] == kind]
        if not sub:
            continue
        vals = lambda key: [float(r[key]) for r in sub]
        rows.append(
            {
                "slice": f"kind={kind}",
                "n": len(sub),
                "kl_B_mean": statistics.fmean(vals("kl_B")),
                "kl_B_median": statistics.median(vals("kl_B")),
                "kl_C_mean": statistics.fmean(vals("kl_C")),
                "kl_C_median": statistics.median(vals("kl_C")),
                "kl_D_mean": statistics.fmean(vals("kl_D")),
                "kl_D_median": statistics.median(vals("kl_D")),
                "kv_increment_median": statistics.median(vals("kv_increment")),
                "rec_increment_median": statistics.median(vals("rec_increment")),
                "joint_increment_median": statistics.median(vals("joint_increment")),
                "interaction_mean": statistics.fmean(vals("interaction")),
                "interaction_median": statistics.median(vals("interaction")),
                **_bc_counts(sub),
                "interaction_pos_count": sum(1 for r in sub if float(r["interaction"]) > 0),
                "interaction_neg_count": sum(1 for r in sub if float(r["interaction"]) < 0),
                "paired_retract_minus_evict_median": "",
                "paired_retract_gt_evict_count": "",
                "paired_evict_gt_retract_count": "",
            }
        )
    # 同类任务变体配对：RETRACT 与 EVICT 在同一 (task, Δ, position) 下比较
    buckets: Dict[Tuple[str, str, str, str], Dict[str, Dict[str, Any]]] = {}
    for r in paired_rows:
        key = (str(r["task_id"]), str(r["delta"]), str(r["position"]), str(r["d"]))
        buckets.setdefault(key, {})[r["kind"]] = r
    pairs = [v for v in buckets.values() if "EVICT" in v and "RETRACT" in v]
    if pairs:
        diffs = {
            metric: [float(p["RETRACT"][metric]) - float(p["EVICT"][metric]) for p in pairs]
            for metric in ("kl_B", "kl_C", "kl_D", "interaction")
        }
        row = {c: "" for c in columns}
        row.update(
            {
                "slice": "paired_retract_minus_evict",
                "n": len(pairs),
                "kl_B_median": statistics.median(diffs["kl_B"]),
                "kl_C_median": statistics.median(diffs["kl_C"]),
                "kl_D_median": statistics.median(diffs["kl_D"]),
                "interaction_median": statistics.median(diffs["interaction"]),
                "paired_retract_minus_evict_median": statistics.median(diffs["kl_D"]),
                "paired_retract_gt_evict_count": sum(1 for x in diffs["kl_D"] if x > 0),
                "paired_evict_gt_retract_count": sum(1 for x in diffs["kl_D"] if x < 0),
            }
        )
        rows.append(row)
    return columns, rows


CURVE_COLUMNS = [
    "kind",
    "distance",
    "n_cases",
    "n_tasks",
    "kl_B_median",
    "kl_C_median",
    "kl_D_median",
    "gdn_rel_median",
    "gdn_rel_mean",
    "conv_rel_median",
]
HEATMAP_COLUMNS = [
    "kind",
    "distance",
    "layer",
    "head",
    "n_tasks",
    "median_num",
    "median_den",
    "median_rel",
    "mean_rel",
]
RANKS_COLUMNS = [
    "kind",
    "distance",
    "task_id",
    "case_id",
    "layer",
    "head",
    "rank",
    "rel",
    "den",
]
CONV_SUMMARY_COLUMNS = [
    "kind",
    "distance",
    "layer",
    "n_tasks",
    "median_num",
    "median_den",
    "median_rel",
    "mean_rel",
]


def _summarize_distance_states(
    state_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    distances: Sequence[int],
) -> Dict[str, Tuple[List[str], List[Dict[str, Any]]]]:
    """B3 汇总：按语义与距离输出曲线表、层头热力图、各任务排名与 Conv 分层统计。"""
    kind_order = {k: i for i, k in enumerate(Bcases.MATRIX_KINDS)}
    dist_order = {int(d): i for i, d in enumerate(distances)}
    gdn = [r for r in state_rows if r.get("channel") == "gdn"]
    conv = [r for r in state_rows if r.get("channel") == "conv"]

    buckets: Dict[Tuple[str, int, int, int], List[Dict[str, Any]]] = {}
    for r in gdn:
        buckets.setdefault((r["kind"], int(r["distance"]), int(r["layer"]), int(r["head"])), []).append(r)
    heatmap: List[Dict[str, Any]] = []
    for kind, dist, layer, head in sorted(
        buckets, key=lambda k: (kind_order.get(k[0], 99), dist_order.get(k[1], 99), k[2], k[3])
    ):
        items = buckets[(kind, dist, layer, head)]
        rels = [float(x["rel"]) for x in items]
        heatmap.append(
            {
                "kind": kind,
                "distance": dist,
                "layer": layer,
                "head": head,
                "n_tasks": len({x["task_id"] for x in items}),
                "median_num": statistics.median(float(x["num"]) for x in items),
                "median_den": statistics.median(float(x["den"]) for x in items),
                "median_rel": statistics.median(rels),
                "mean_rel": statistics.fmean(rels),
            }
        )

    per_case: Dict[Tuple[str, int, str, str], List[Dict[str, Any]]] = {}
    for r in gdn:
        per_case.setdefault((r["kind"], int(r["distance"]), r["task_id"], r["case_id"]), []).append(r)
    ranks: List[Dict[str, Any]] = []
    for key in sorted(
        per_case, key=lambda k: (kind_order.get(k[0], 99), dist_order.get(k[1], 99), k[2], k[3])
    ):
        kind, dist, task_id, case_id = key
        items = sorted(
            per_case[key], key=lambda x: (-float(x["rel"]), int(x["layer"]), int(x["head"]))
        )
        for rank, r in enumerate(items, start=1):
            ranks.append(
                {
                    "kind": kind,
                    "distance": dist,
                    "task_id": task_id,
                    "case_id": case_id,
                    "layer": int(r["layer"]),
                    "head": int(r["head"]),
                    "rank": rank,
                    "rel": float(r["rel"]),
                    "den": float(r["den"]),
                }
            )

    cbuckets: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    for r in conv:
        cbuckets.setdefault((r["kind"], int(r["distance"]), int(r["layer"])), []).append(r)
    conv_summary: List[Dict[str, Any]] = []
    for kind, dist, layer in sorted(
        cbuckets, key=lambda k: (kind_order.get(k[0], 99), dist_order.get(k[1], 99), k[2])
    ):
        items = cbuckets[(kind, dist, layer)]
        rels = [float(x["rel"]) for x in items]
        conv_summary.append(
            {
                "kind": kind,
                "distance": dist,
                "layer": layer,
                "n_tasks": len({x["task_id"] for x in items}),
                "median_num": statistics.median(float(x["num"]) for x in items),
                "median_den": statistics.median(float(x["den"]) for x in items),
                "median_rel": statistics.median(rels),
                "mean_rel": statistics.fmean(rels),
            }
        )

    curve: List[Dict[str, Any]] = []
    for kind in Bcases.MATRIX_KINDS:
        for dist in sorted(int(d) for d in distances):
            g_items = [r for r in gdn if r["kind"] == kind and int(r["distance"]) == dist]
            c_items = [r for r in conv if r["kind"] == kind and int(r["distance"]) == dist]
            p_items = [r for r in paired_rows if r["kind"] == kind and int(r["d"]) == dist]
            if not p_items and not g_items:
                continue
            g_rels = [float(r["rel"]) for r in g_items]
            c_rels = [float(r["rel"]) for r in c_items]
            curve.append(
                {
                    "kind": kind,
                    "distance": dist,
                    "n_cases": len({r["case_id"] for r in p_items}),
                    "n_tasks": len({r["task_id"] for r in p_items}),
                    "kl_B_median": statistics.median(float(r["kl_B"]) for r in p_items) if p_items else "",
                    "kl_C_median": statistics.median(float(r["kl_C"]) for r in p_items) if p_items else "",
                    "kl_D_median": statistics.median(float(r["kl_D"]) for r in p_items) if p_items else "",
                    "gdn_rel_median": statistics.median(g_rels) if g_rels else "",
                    "gdn_rel_mean": statistics.fmean(g_rels) if g_rels else "",
                    "conv_rel_median": statistics.median(c_rels) if c_rels else "",
                }
            )
    return {
        "curve": (CURVE_COLUMNS, curve),
        "heatmap": (HEATMAP_COLUMNS, heatmap),
        "ranks": (RANKS_COLUMNS, ranks),
        "conv_summary": (CONV_SUMMARY_COLUMNS, conv_summary),
    }


# --------------------------------------------------------------------------- 批量写出
def _validate_matrix_rows(
    cases: Sequence[Dict[str, Any]],
    group_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    window_rows: Sequence[Dict[str, Any]],
    *,
    raise_error: type = RuntimeError,
) -> Dict[str, int]:
    """矩阵批次完整性校验：360 样本 / 18 分层×20 / 1440 四组 / 360 配对 / 40 窗口行。"""
    case_ids = [c.get("case_id") for c in cases]
    if len(cases) != B2_EXPECTED_CASES or len(set(case_ids)) != B2_EXPECTED_CASES:
        raise raise_error(
            f"矩阵样本须为 {B2_EXPECTED_CASES} 个唯一 case_id，实际 {len(cases)}（唯一 {len(set(case_ids))}）"
        )
    strata: Dict[str, int] = {}
    for case in cases:
        if case.get("source", {}).get("evidence") != "suffix":
            raise raise_error(f"{case.get('case_id')}: 矩阵样本 evidence 不是 suffix")
        key = f"{case.get('kind')}-dx{case.get('delta')}-{case.get('position')}"
        strata[key] = strata.get(key, 0) + 1
    if len(strata) != B2_STRATA or any(v != B2_CASES_PER_STRATUM for v in strata.values()):
        raise raise_error(f"矩阵分层不符：需 {B2_STRATA} 层×{B2_CASES_PER_STRATUM}，实际 {strata}")
    gkeys = [(r.get("case_id"), r.get("group")) for r in group_rows]
    if len(group_rows) != B2_EXPECTED_GROUP_RECORDS or len(set(gkeys)) != B2_EXPECTED_GROUP_RECORDS:
        raise raise_error(
            f"矩阵四组记录须为 {B2_EXPECTED_GROUP_RECORDS} 条唯一 (case_id,group)，实际 {len(group_rows)}"
        )
    by_case: Dict[Any, set] = {}
    for cid, grp in gkeys:
        by_case.setdefault(cid, set()).add(grp)
    if set(by_case) != set(case_ids) or any(v != set(GROUPS) for v in by_case.values()):
        raise raise_error("矩阵分组记录未覆盖每例四组 A/B/C/D")
    pids = [r.get("case_id") for r in paired_rows]
    if (
        len(paired_rows) != B2_EXPECTED_PAIRED_ROWS
        or len(set(pids)) != B2_EXPECTED_PAIRED_ROWS
        or set(pids) != set(case_ids)
    ):
        raise raise_error(f"矩阵配对记录须为 {B2_EXPECTED_PAIRED_ROWS} 条且与 case_id 一致，实际 {len(paired_rows)}")
    wkeys = [(r.get("case_id"), str(r.get("w"))) for r in window_rows]
    if len(window_rows) != B2_EXPECTED_WINDOW_ROWS or len(set(wkeys)) != B2_EXPECTED_WINDOW_ROWS:
        raise raise_error(
            f"窗口诊断须为 {B2_EXPECTED_WINDOW_ROWS} 条唯一 (case_id,w)，实际 {len(window_rows)}"
        )
    return strata


def _validate_distance_rows(
    cases: Sequence[Dict[str, Any]],
    group_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    state_rows: Sequence[Dict[str, Any]],
    *,
    raise_error: type = RuntimeError,
) -> int:
    """独立于命令行参数，核对正式 B3 的任务、语义和距离组合。"""
    expected = {
        (kind, d, f"t{i:02d}")
        for kind in Bcases.MATRIX_KINDS
        for d in Bcases.DISTANCE_DS
        for i in range(Bcases.DISTANCE_TASKS)
    }
    n_expected = len(expected)
    case_ids = [c.get("case_id") for c in cases]
    if len(cases) != n_expected or len(set(case_ids)) != n_expected:
        raise raise_error(f"距离样本须为 {n_expected} 个唯一 case_id，实际 {len(cases)}")
    for case in cases:
        if case.get("source", {}).get("evidence") != "prefix":
            raise raise_error(f"{case.get('case_id')}: 距离样本 evidence 不是 prefix")
    actual = {(c.get("kind"), c.get("d"), c.get("task_id")) for c in cases}
    if actual != expected:
        raise raise_error(f"B3 距离样本缺少正式组合（语义、距离、任务）：{sorted(expected - actual)[:3]}")
    gkeys = {(r.get("case_id"), r.get("group")) for r in group_rows}
    if len(group_rows) != 4 * n_expected or gkeys != {(cid, g) for cid in case_ids for g in GROUPS}:
        raise raise_error(f"距离四组记录须为每例各一条 A/B/C/D，实际 {len(group_rows)} 条")
    pids = [r.get("case_id") for r in paired_rows]
    if len(paired_rows) != n_expected or len(set(pids)) != n_expected or set(pids) != set(case_ids):
        raise raise_error(f"距离配对记录须为 {n_expected} 条且与 case_id 一致，实际 {len(paired_rows)}")
    skeys = [
        (r.get("case_id"), r.get("channel"), r.get("layer"), r.get("head")) for r in state_rows
    ]
    expected_states = n_expected * (24 * 32 + 24)
    if len(state_rows) != expected_states or len(set(skeys)) != expected_states:
        raise raise_error(
            f"状态记录须为 {expected_states} 条唯一 (case_id,channel,layer,head)，实际 {len(state_rows)}"
        )
    return n_expected


def _write_batch_tables(
    batch_dir: Path,
    cases: Sequence[Dict[str, Any]],
    group_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    extra_paired_columns: Sequence[str] = (),
) -> Dict[str, Any]:
    # 主键唯一性校验
    case_ids = [c["case_id"] for c in cases]
    if len(case_ids) != len(set(case_ids)):
        raise RuntimeError("cases 中存在重复 case_id")
    group_keys = [(r["case_id"], r["group"]) for r in group_rows]
    if len(group_keys) != len(set(group_keys)):
        raise RuntimeError("groups 中存在重复 (case_id, group)")
    paired_ids = [r["case_id"] for r in paired_rows]
    if len(paired_ids) != len(set(paired_ids)):
        raise RuntimeError("paired 中存在重复 case_id")
    if set(paired_ids) != set(case_ids):
        raise RuntimeError("paired 的 case_id 集合与 cases 不一致")
    if not set(k[0] for k in group_keys).issubset(set(case_ids)):
        raise RuntimeError("groups 含未知 case_id")

    U.write_jsonl(batch_dir / "cases.jsonl", [Bcases.to_json_ready(c) for c in cases])
    # groups.jsonl 为每例每组一行的 JSONL
    U.write_jsonl(batch_dir / "groups.jsonl", group_rows)
    U.write_csv(batch_dir / "paired.csv", paired_rows, PAIRED_COLUMNS + list(extra_paired_columns))
    return {
        "cases_sha256": U.sha256_file(batch_dir / "cases.jsonl"),
        "groups_sha256": U.sha256_file(batch_dir / "groups.jsonl"),
        "paired_sha256": U.sha256_file(batch_dir / "paired.csv"),
    }


# --------------------------------------------------------------------------- smoke
def run_smoke(run_dir: str, research_root: str, seed: int = 42) -> int:
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    smoke_dir = run / "b" / "smoke"
    _refuse_existing(smoke_dir, ["cases.jsonl", "groups.jsonl", "paired.csv", "summary.csv", "noise.json", "status.json"])
    pre = preflight_a(run, root)
    cfg = ModelConfig.load(pre["config_path"])
    model, tok = R.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    smoke_dir.mkdir(parents=True, exist_ok=True)
    all_cases = Bcases.matrix_cases(tok, seed=seed)
    if len(all_cases) != 360:
        raise RuntimeError(f"矩阵样本数 {len(all_cases)} != 360")
    smoke = Bcases.smoke_cases(all_cases)
    U.write_jsonl(smoke_dir / "cases.jsonl", [Bcases.to_json_ready(c) for c in smoke])
    cases_sha = U.sha256_file(smoke_dir / "cases.jsonl")

    outcomes: Dict[str, Dict[str, Any]] = {}
    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    smoke_times: List[Dict[str, Any]] = []
    no_edit_obs: List[Dict[str, Any]] = []
    no_edit_head_rows: List[Dict[str, Any]] = []
    t_batch = time.perf_counter()
    for json_case in smoke:
        case = Bcases.from_json_row(json_case)
        outcome = execute_case(
            model,
            case,
            rope,
            info,
            no_edit_live=True,
            want_no_edit_heads=True,
            check_snapshot_immutability=True,
        )
        outcomes[case["case_id"]] = outcome
        if not outcome["no_edit_head_stats"]:
            raise RuntimeError(f"{case['case_id']}: 缺少无编辑恢复逐头观测")
        no_edit_head_rows.extend(outcome["no_edit_head_stats"])
        group_rows.extend(make_group_rows(json_case, outcome))
        paired_rows.append(make_paired_row(json_case, outcome))
        smoke_times.append(
            {
                "case_id": case["case_id"],
                "task_id": case["task_id"],
                "kind": case["kind"],
                "delta": case["delta"],
                "p_len": int(case["prefix_ids"].numel()),
                "d": case["d"],
                "total_s": outcome["total_s"],
            }
        )
        no_edit_obs.append(
            {
                "case_id": case["case_id"],
                "kl": outcome["no_edit"]["kl_vs_A"],
                "max_abs_diff": outcome["no_edit"]["max_abs_diff"],
                "top1_mismatch": outcome["no_edit"]["top1_mismatch"],
            }
        )
    smoke_seconds = time.perf_counter() - t_batch

    if len(group_rows) != 80 or len({(r["case_id"], r["group"]) for r in group_rows}) != 80:
        raise RuntimeError("冒烟应产生 80 条唯一四组记录")

    # 自检（另存，不混入正式样本）
    rope_report = Bedit.rope_selfcheck(model, seed=seed)
    empty_checks = check_empty_deletion(model, smoke, rope, info)
    chunk_lengths = pre["checks"].get("chunked", {}).get("validated", [])
    fork_checks = check_zero_distance_fork(model, all_cases, rope, info, chunk_lengths)
    cross_checks = check_cross_length(model, all_cases, rope, info)
    distance_seed_cases = Bcases.distance_cases(tok, seed=seed)
    chunk_obs = check_same_text_chunking(model, all_cases, distance_seed_cases, rope, info)
    order_swap = check_order_swap(model, smoke, outcomes, rope, info)
    state_stats_s = measure_state_stats_seconds(model, smoke, rope, info)
    window_case_json = next(
        c
        for c in smoke
        if c["kind"] == "EVICT" and c["delta"] == WINDOW_DELTA and c["position"] == "mid"
    )
    window_probe_rows = measure_window_probe_seconds(
        model, Bcases.from_json_row(window_case_json), rope, info
    )
    window_probe_s = float(statistics.median(r["total_s"] for r in window_probe_rows))

    chunk_summary = [{k: v for k, v in row.items() if k != "state_rows"} for row in chunk_obs]
    chunk_head_rows = [
        {
            "case_id": row["case_id"],
            "source": "same_text_chunking",
            "layer": state["layer"],
            "head": state["head"],
            "num": state["num"],
            "den": state["den"],
            "rel": state["rel"],
        }
        for row in chunk_obs
        for state in row["state_rows"]
        if state["channel"] == "gdn"
    ]
    chunk_conv_rows = [
        {
            "case_id": row["case_id"],
            "source": "same_text_chunking",
            "layer": state["layer"],
            "head": -1,
            "num": state["num"],
            "den": state["den"],
            "rel": state["rel"],
        }
        for row in chunk_obs
        for state in row["state_rows"]
        if state["channel"] == "conv"
    ]
    all_head_rows = chunk_head_rows + no_edit_head_rows
    noise, noise_errors = build_noise(
        no_edit_obs,
        cross_checks,
        chunk_summary,
        all_head_rows,
        chunk_conv_rows,
        rec_layers=info["recurrent_layers"],
        n_heads=int(info["linear_num_value_heads"]),
        expected_chunk_cases=CHUNK_CONTROL_CASES,
        expected_no_edit_cases=len(smoke),
    )
    # 逐头原始观测单独落盘，noise.json 记录相对路径与 SHA-256
    U.write_csv(smoke_dir / "noise-heads.csv", chunk_head_rows, HEAD_NOISE_COLUMNS)
    U.write_csv(smoke_dir / "noise-heads-no-edit.csv", no_edit_head_rows, HEAD_NOISE_COLUMNS)
    noise["raw_head_observations"] = [
        {
            "path": "b/smoke/noise-heads.csv",
            "source": "same_text_chunking",
            "rows": len(chunk_head_rows),
            "sha256": U.sha256_file(smoke_dir / "noise-heads.csv"),
        },
        {
            "path": "b/smoke/noise-heads-no-edit.csv",
            "source": "no_edit_restore",
            "rows": len(no_edit_head_rows),
            "sha256": U.sha256_file(smoke_dir / "noise-heads-no-edit.csv"),
        },
    ]
    noise_errors = list(
        dict.fromkeys(
            noise_errors
            + validate_noise_artifact(
                noise,
                all_head_rows,
                info["recurrent_layers"],
                int(info["linear_num_value_heads"]),
                expected_chunk_cases=CHUNK_CONTROL_CASES,
                expected_no_edit_cases=len(smoke),
                conv_rows=chunk_conv_rows,
            )
        )
    )
    noise["errors"] = noise_errors
    U.write_json(smoke_dir / "noise.json", noise)

    hashes = _write_batch_tables(smoke_dir, smoke, group_rows, paired_rows)
    sum_cols, sum_rows = _summarize_paired(paired_rows)
    U.write_csv(smoke_dir / "summary.csv", sum_rows, sum_cols)
    hashes["summary_sha256"] = U.sha256_file(smoke_dir / "summary.csv")

    # 预算更新
    question_len_b = int(Bcases.from_json_row(smoke[0])["query_ids"].numel())
    budget = update_budget_from_smoke(
        smoke_times,
        pre["timing_rows"],
        question_len_b=question_len_b,
        question_len_a=pre["question_len_a"],
        state_stats_s=state_stats_s,
        window_probe_seconds=window_probe_s,
    )

    selfcheck = {
        "delta_rope_reference": rope_report,
        "empty_deletion": empty_checks,
        "zero_distance_fork": fork_checks,
        "cross_length": cross_checks,
        "same_text_chunking": chunk_summary,
        "order_swap": order_swap,
    }
    selfcheck_pass = bool(
        rope_report["pass"]
        and empty_checks["pass"]
        and fork_checks["pass"]
        and cross_checks["structural_pass"]
        and order_swap["pass"]
    )
    expected_heads = len(info["recurrent_layers"]) * int(info["linear_num_value_heads"])
    noise_pass = bool(
        not noise_errors
        and _finite(noise["tau_kl"])
        and float(noise["tau_kl"]) >= TAU_KL_FLOOR
        and len(noise["tau_head"]) == expected_heads
        and len(chunk_head_rows) == CHUNK_CONTROL_CASES * expected_heads
        and len(no_edit_head_rows) == len(smoke) * expected_heads
    )
    status_value = "pass" if (selfcheck_pass and noise_pass and budget["fits_budget"]) else "invalid"

    status = {
        "status": status_value,
        "run_id": run.name,
        "batch": "b1_smoke",
        "seed": seed,
        "counts": {
            "expected_cases": 20,
            "actual_cases": len(smoke),
            "expected_group_records": 80,
            "actual_group_records": len(group_rows),
            "paired_rows": len(paired_rows),
        },
        "a_run": pre["a_ref"],
        "inputs": {
            "cases_sha256": cases_sha,
            "cases_path": "b/smoke/cases.jsonl",
            "design": "matrix-evidence-suffix (20 smoke cases covering 18 strata + 2 extra tasks)",
        },
        "hashes": hashes,
        "source_sha256": U.hash_sources(
            root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        ),
        "selfcheck": selfcheck,
        "selfcheck_pass": selfcheck_pass,
        "noise": {
            "tau_kl": noise["tau_kl"],
            "tau_head_heads": len(noise["tau_head"]),
            "undetermined_heads": len(noise["undetermined_heads"]),
            "path": "b/smoke/noise.json",
            "sha256": U.sha256_file(smoke_dir / "noise.json"),
            "raw_head_observations": noise["raw_head_observations"],
            "chunking_head_rows": len(chunk_head_rows),
            "no_edit_head_rows": len(no_edit_head_rows),
            "chunking_conv_rows": len(chunk_conv_rows),
            "errors": noise_errors,
        },
        "noise_pass": noise_pass,
        "budget": budget,
        "timing": {
            "smoke_wall_seconds": smoke_seconds,
            "smoke_wall_seconds_per_case": smoke_seconds / max(len(smoke), 1),
            "question_len": question_len_b,
            "state_stats_seconds_per_case": state_stats_s,
            "window_probe_case_id": window_case_json["case_id"],
            "window_probe_seconds": window_probe_s,
            "window_probe": window_probe_rows,
            "smoke_case_times": smoke_times,
        },
        "failures": list(noise_errors),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    U.write_json(smoke_dir / "status.json", status)
    _write_b_report_smoke(run, status, noise, smoke, paired_rows)
    print(json.dumps({k: status[k] for k in ("status", "counts", "selfcheck_pass", "noise", "budget")}, ensure_ascii=False, indent=2))
    return 0 if status_value == "pass" else 1


# --------------------------------------------------------------------------- matrix (B2)
def run_matrix_full(run_dir: str, research_root: str, seed: int = 42) -> int:
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    matrix_dir = run / "b" / "matrix"
    names = ["cases.jsonl", "groups.jsonl", "paired.csv", "summary.csv", "window-diagnostic.csv", "status.json"]
    _refuse_existing(matrix_dir, names)
    pre = preflight_a(run, root)
    noise = validate_b1(run, root, pre)
    cfg = ModelConfig.load(pre["config_path"])
    model, tok = R.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    matrix_dir.mkdir(parents=True, exist_ok=True)
    cases = Bcases.matrix_cases(tok, seed=seed)
    if len(cases) != B2_EXPECTED_CASES:
        raise RuntimeError(f"矩阵样本数 {len(cases)} != {B2_EXPECTED_CASES}")
    U.write_jsonl(matrix_dir / "cases.jsonl", [Bcases.to_json_ready(c) for c in cases])
    cases_sha = U.sha256_file(matrix_dir / "cases.jsonl")

    window_ids = {
        f"m{task:02d}-{kind}-dx{WINDOW_DELTA}-p{WINDOW_P_LEN}"
        for task in range(WINDOW_TASKS)
        for kind in Bcases.MATRIX_KINDS
    }
    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    window_rows: List[Dict[str, Any]] = []
    t_batch = time.perf_counter()
    for idx, json_case in enumerate(cases):
        case = Bcases.from_json_row(json_case)
        ws = WINDOW_WS if json_case["case_id"] in window_ids else ()
        outcome = execute_case(model, case, rope, info, window_ws=ws, check_snapshot_immutability=True)
        group_rows.extend(make_group_rows(json_case, outcome))
        paired_rows.append(make_paired_row(json_case, outcome))
        window_rows.extend(outcome["window"])
        del outcome
        if (idx + 1) % 20 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    batch_seconds = time.perf_counter() - t_batch

    strata = _validate_matrix_rows(cases, group_rows, paired_rows, window_rows)
    hashes = _write_batch_tables(matrix_dir, cases, group_rows, paired_rows)
    sum_cols, sum_rows = _summarize_paired(paired_rows)
    U.write_csv(matrix_dir / "summary.csv", sum_rows, sum_cols)
    hashes["summary_sha256"] = U.sha256_file(matrix_dir / "summary.csv")
    U.write_csv(matrix_dir / "window-diagnostic.csv", window_rows, WINDOW_COLUMNS)
    hashes["window_sha256"] = U.sha256_file(matrix_dir / "window-diagnostic.csv")

    status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b2_matrix",
        "seed": seed,
        "counts": {
            "expected_cases": B2_EXPECTED_CASES,
            "actual_cases": len(cases),
            "expected_group_records": B2_EXPECTED_GROUP_RECORDS,
            "actual_group_records": len(group_rows),
            "paired_rows": len(paired_rows),
            "window_diagnostic_rows": len(window_rows),
        },
        "strata": strata,
        "strata_ok": True,
        "evidence": "suffix",
        "a_run": pre["a_ref"],
        "b1": {
            "run_id": run.name,
            "status_sha256": U.sha256_file(run / "b" / "smoke" / "status.json"),
            "noise_sha256": U.sha256_file(run / "b" / "smoke" / "noise.json"),
            "cases_sha256": U.read_json(run / "b" / "smoke" / "status.json")
            .get("inputs", {})
            .get("cases_sha256"),
        },
        "noise_sha256": U.sha256_file(run / "b" / "smoke" / "noise.json"),
        "tau_kl_frozen": float(noise["tau_kl"]),
        "inputs": {"cases_sha256": cases_sha},
        "hashes": hashes,
        "source_sha256": U.hash_sources(
            root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        ),
        "wall_seconds": batch_seconds,
        "failures": [],
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    U.write_json(matrix_dir / "status.json", status)
    _write_b_report_full(run, status, paired_rows, window_rows, noise)
    print(json.dumps({"status": status["status"], "counts": status["counts"], "strata_ok": True}, ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------- distance (B3)
def run_distance(
    run_dir: str,
    research_root: str,
    per_kind: int = Bcases.DISTANCE_TASKS,
    distances: Sequence[int] = Bcases.DISTANCE_DS,
    seed: int = 42,
) -> int:
    if per_kind != Bcases.DISTANCE_TASKS or tuple(sorted(distances)) != Bcases.DISTANCE_DS:
        raise PreflightError(
            f"正式 B3 要求每类 {Bcases.DISTANCE_TASKS} 个任务，距离 {Bcases.DISTANCE_DS} 各一次，"
            f"实际 per_kind={per_kind}, distances={list(distances)}"
        )
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    dist_dir = run / "b" / "distance"
    names = [
        "cases.jsonl",
        "groups.jsonl",
        "paired.csv",
        "summary.csv",
        "states.csv",
        "curve.csv",
        "states-heatmap.csv",
        "states-ranks.csv",
        "conv-summary.csv",
        "status.json",
    ]
    _refuse_existing(dist_dir, names)
    pre = preflight_a(run, root)
    noise = validate_b1(run, root, pre)
    b2_status = validate_b2(run, root, pre, noise)
    tau_kl = float(noise["tau_kl"])
    cfg = ModelConfig.load(pre["config_path"])
    model, tok = R.load(pre["config_path"])
    info = R.describe(model, tok, cfg)
    rope = R.rope_spec(model)

    dist_dir.mkdir(parents=True, exist_ok=True)
    cases = Bcases.distance_cases(tok, seed=seed, per_kind=per_kind, distances=list(distances))
    U.write_jsonl(dist_dir / "cases.jsonl", [Bcases.to_json_ready(c) for c in cases])
    cases_sha = U.sha256_file(dist_dir / "cases.jsonl")

    group_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    state_rows: List[Dict[str, Any]] = []
    affected_tasks: List[Dict[str, Any]] = []
    t_batch = time.perf_counter()
    for idx, json_case in enumerate(cases):
        case = Bcases.from_json_row(json_case)
        outcome = execute_case(
            model, case, rope, info, want_state_stats=True, check_snapshot_immutability=True
        )
        group_rows.extend(make_group_rows(json_case, outcome))
        extra: Dict[str, Any] = {}
        if json_case["d"] == 0:
            logits = outcome["logits"]
            ab_kl = U.kl_divergence(logits["A"], logits["B"])
            cd_kl = U.kl_divergence(logits["C"], logits["D"])
            extra = {
                "cross_len_ab_kl": ab_kl,
                "cross_len_cd_kl": cd_kl,
                "cross_len_ab_max_abs": U.max_abs_diff(logits["A"], logits["B"]),
                "cross_len_cd_max_abs": U.max_abs_diff(logits["C"], logits["D"]),
            }
            if max(ab_kl, cd_kl) > tau_kl:
                affected_tasks.append(
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "kind": case["kind"],
                        "ab_kl": ab_kl,
                        "cd_kl": cd_kl,
                        "tau_kl": tau_kl,
                    }
                )
        paired_rows.append(make_paired_row(json_case, outcome, extra=extra))
        for row in outcome["state_stats"] or []:
            state_rows.append(
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "kind": case["kind"],
                    "distance": json_case["d"],
                    "channel": row["channel"],
                    "layer": row["layer"],
                    "head": row["head"],
                    "num": row["num"],
                    "den": row["den"],
                    "rel": row["rel"],
                }
            )
        del outcome
        if (idx + 1) % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    batch_seconds = time.perf_counter() - t_batch

    n_cases_expected = _validate_distance_rows(cases, group_rows, paired_rows, state_rows)

    extra_cols = [
        "cross_len_ab_kl",
        "cross_len_cd_kl",
        "cross_len_ab_max_abs",
        "cross_len_cd_max_abs",
    ]
    hashes = _write_batch_tables(dist_dir, cases, group_rows, paired_rows, extra_paired_columns=extra_cols)
    sum_cols, sum_rows = _summarize_paired(paired_rows)
    U.write_csv(dist_dir / "summary.csv", sum_rows, sum_cols)
    hashes["summary_sha256"] = U.sha256_file(dist_dir / "summary.csv")
    U.write_csv(dist_dir / "states.csv", state_rows, STATE_COLUMNS)
    tables = _summarize_distance_states(state_rows, paired_rows, distances)
    for key, fname in (
        ("curve", "curve.csv"),
        ("heatmap", "states-heatmap.csv"),
        ("ranks", "states-ranks.csv"),
        ("conv_summary", "conv-summary.csv"),
    ):
        cols, rows = tables[key]
        U.write_csv(dist_dir / fname, rows, cols)
        hashes[f"{key}_sha256"] = U.sha256_file(dist_dir / fname)
    hashes["states_sha256"] = U.sha256_file(dist_dir / "states.csv")

    status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b3_distance",
        "seed": seed,
        "distances": [int(d) for d in distances],
        "per_kind": int(per_kind),
        "counts": {
            "expected_cases": n_cases_expected,
            "actual_cases": len(cases),
            "expected_group_records": 4 * n_cases_expected,
            "actual_group_records": len(group_rows),
            "paired_rows": len(paired_rows),
            "expected_state_records": n_cases_expected * (24 * 32 + 24),
            "actual_state_records": len(state_rows),
        },
        "evidence": "prefix",
        "tau_kl_frozen": tau_kl,
        "a_run": pre["a_ref"],
        "b2": {
            "run_id": run.name,
            "status_sha256": U.sha256_file(run / "b" / "matrix" / "status.json"),
            "cases_sha256": b2_status.get("inputs", {}).get("cases_sha256"),
            "noise_sha256": U.sha256_file(run / "b" / "smoke" / "noise.json"),
        },
        "cross_length_d0_affected": affected_tasks,
        "cross_length_d0_note": "d=0 两对跨长度差异超过冻结 τKL 的任务需先排查位置与执行路径，未解释前不用于选型。",
        "noise_sha256": U.sha256_file(run / "b" / "smoke" / "noise.json"),
        "inputs": {"cases_sha256": cases_sha},
        "hashes": hashes,
        "source_sha256": U.hash_sources(
            root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
        ),
        "wall_seconds": batch_seconds,
        "failures": [],
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    U.write_json(dist_dir / "status.json", status)
    _write_b_report_distance(run, status, paired_rows, state_rows, noise)
    print(json.dumps({"status": status["status"], "counts": status["counts"]}, ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------- report.md
def _fmt(value: float) -> str:
    return f"{value:.6g}"


def _write_b_report_smoke(
    run: Path,
    status: Dict[str, Any],
    noise: Dict[str, Any],
    smoke: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
) -> None:
    check = status["selfcheck"]
    lines = [
        "## B · 阶段 B 验收记录",
        "",
        "### B1 · 冒烟与数值对照（20 例 / 80 条组记录）",
        f"- run_id: `{run.name}`；seed: {status['seed']}；状态: **{status['status']}**",
        f"- 计数: cases={status['counts']['actual_cases']}, group_records={status['counts']['actual_group_records']}",
        f"- Δ-RoPE 原生对照自检: {check['delta_rope_reference']['pass']}（直接上限 "
        f"{check['delta_rope_reference']['tolerances']['direct']}，FP32 复合上限 "
        f"{check['delta_rope_reference']['tolerances']['composite_fp32']}，BF16 复合上限 "
        f"{check['delta_rope_reference']['tolerances']['composite_bf16']}）",
        f"- 空删除四组一致: {check['empty_deletion']['pass']}（最大两两差 "
        f"{_fmt(max(r['max_pairwise_logit_diff'] for r in check['empty_deletion']['cases']))}）",
        f"- 零距离同源分叉: {check['zero_distance_fork']['pass']}（18 例；A/B 最大差 "
        f"{_fmt(max(r['ab_max_abs'] for r in check['zero_distance_fork']['cases']))}，C/D 最大差 "
        f"{_fmt(max(r['cd_max_abs'] for r in check['zero_distance_fork']['cases']))}）",
        f"- 跨长度标定结构检查: {check['cross_length']['structural_pass']}（18 例）",
        f"- 四组顺序交换复测: {check['order_swap']['pass']}（最大差 "
        f"{_fmt(max(r['max_abs_diff'] for r in check['order_swap']['cases']))}）",
        f"- 噪声标定: τKL={_fmt(noise['tau_kl'])}；τH 头数={len(noise['tau_head'])}；"
        f"不可判定头={len(noise['undetermined_heads'])}",
        f"- 逐头原始观测: 同文本分块 {status['noise']['chunking_head_rows']} 行（8 例×24×32）；"
        f"无编辑恢复 {status['noise']['no_edit_head_rows']} 行；Conv {status['noise']['chunking_conv_rows']} 行；"
        f"校验错误 {len(status['noise']['errors'])} 条，可离线复算全部 τH",
        "",
        "| 语义 | Δ | 位置 | d | B KL 中位 | C KL 中位 | D KL 中位 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in Bcases.MATRIX_KINDS:
        for delta in Bcases.MATRIX_DELTAS:
            for p_len in Bcases.MATRIX_P_LENGTHS:
                rows = [
                    r
                    for r in paired_rows
                    if r["kind"] == kind and int(r["delta"]) == delta and r["position"] == Bcases.POSITION_BY_P[p_len]
                ]
                if not rows:
                    continue
                lines.append(
                    f"| {kind} | {delta} | {Bcases.POSITION_BY_P[p_len]} | {rows[0]['d']} | "
                    f"{_fmt(statistics.median([r['kl_B'] for r in rows]))} | "
                    f"{_fmt(statistics.median([r['kl_C'] for r in rows]))} | "
                    f"{_fmt(statistics.median([r['kl_D'] for r in rows]))} |"
                )
    lines += [
        "",
        f"- 可回放 case_id: {', '.join(c['case_id'] for c in smoke[:6])} …（完整列表见 b/smoke/cases.jsonl）",
        f"- 预算更新: 矩阵 {status['budget']['matrix']['hours']:.3f} h，距离扫描 "
        f"{status['budget']['distance']['hours']:.3f} h，合计 {status['budget']['total_hours']:.3f} h；"
        f"可用 {status['budget']['available_hours']} h，预留 {status['budget']['reserved_total_hours']} h；"
        f"fits={status['budget']['fits_budget']}",
        "- 说明: 以上为受控实验（suffix 证据矩阵 + prefix 证据距离样本），不代表真实轨迹残留；"
        "τKL/τH 为经验噪声下限，不保证覆盖所有输入。",
    ]
    U.update_report_section(run, "B", "\n".join(lines))


def _write_b_report_full(
    run: Path,
    status: Dict[str, Any],
    paired_rows: Sequence[Dict[str, Any]],
    window_rows: Sequence[Dict[str, Any]],
    noise: Dict[str, Any],
) -> None:
    def med(rows, key):
        return statistics.median([r[key] for r in rows]) if rows else float("nan")

    lines = [
        "### B2 · 360 例双通道归因",
        f"- 计数: cases={status['counts']['actual_cases']}，group_records={status['counts']['actual_group_records']}，"
        f"window_rows={status['counts']['window_diagnostic_rows']}；状态: **{status['status']}**",
        f"- 分层: {status['strata']}",
        "",
        "| 语义 | 样本数 | B KL 中位 | C KL 中位 | D KL 中位 | I 中位 | B>C 样本 | C>B 样本 | B=C 样本 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in Bcases.MATRIX_KINDS:
        rows = [r for r in paired_rows if r["kind"] == kind]
        counts = _bc_counts(rows)
        lines.append(
            f"| {kind} | {len(rows)} | {_fmt(med(rows, 'kl_B'))} | {_fmt(med(rows, 'kl_C'))} | "
            f"{_fmt(med(rows, 'kl_D'))} | {_fmt(med(rows, 'interaction'))} | "
            f"{counts['b_gt_c_count']} | {counts['c_gt_b_count']} | {counts['b_eq_c_count']} |"
        )
    lines += [
        "",
        "#### 窗口诊断（仅 D 组线索，不计入四组）",
        f"- 行数: {len(window_rows)}；w=64 中位 KL: {_fmt(med([r for r in window_rows if r['w'] == 64], 'kl'))}；"
        f"w=256 中位 KL: {_fmt(med([r for r in window_rows if r['w'] == 256], 'kl'))}",
        f"- 冻结噪声 τKL={_fmt(noise['tau_kl'])}（来自 b/smoke/noise.json）",
        "- 说明: 窗口替换使用 exact 后缀 K/V，仅作诊断线索，不是可部署的计算节省。",
    ]
    U.update_report_section(run, "B2", "\n".join(lines))


def _write_b_report_distance(
    run: Path,
    status: Dict[str, Any],
    paired_rows: Sequence[Dict[str, Any]],
    state_rows: Sequence[Dict[str, Any]],
    noise: Dict[str, Any],
) -> None:
    lines = [
        "### B3 · 五档距离与逐层逐头偏差",
        f"- 计数: cases={status['counts']['actual_cases']}，group_records={status['counts']['actual_group_records']}，"
        f"state_records={status['counts']['actual_state_records']}；状态: **{status['status']}**",
        f"- 冻结噪声 τKL={_fmt(noise['tau_kl'])}；d=0 跨长度超噪任务数: {len(status['cross_length_d0_affected'])}",
        "- 汇总表: curve.csv（语义×距离曲线）、states-heatmap.csv（层×头热力图）、states-ranks.csv（各任务排名）、conv-summary.csv（Conv 分层）",
        "",
        "| 距离 | 语义 | B KL 中位 | C KL 中位 | D KL 中位 | GDN rel 中位 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in status["distances"]:
        for kind in Bcases.MATRIX_KINDS:
            rows = [r for r in paired_rows if int(r["d"]) == d and r["kind"] == kind]
            gdn = [
                r["rel"]
                for r in state_rows
                if int(r["distance"]) == d and r["kind"] == kind and r["channel"] == "gdn"
            ]
            if not rows:
                continue
            lines.append(
                f"| {d} | {kind} | {_fmt(statistics.median([r['kl_B'] for r in rows]))} | "
                f"{_fmt(statistics.median([r['kl_C'] for r in rows]))} | "
                f"{_fmt(statistics.median([r['kl_D'] for r in rows]))} | {_fmt(statistics.median(gdn))} |"
            )
    lines += [
        "",
        "- 说明: 距离扫描仅测量前缀证据固定时旧循环状态与中性后缀 KV 的影响，不能直接推断新证据位于后缀时的残留，"
        "也不能与矩阵拼成一条曲线；层头偏差大小仅用于筛选候选，不证明修复收益。",
    ]
    U.update_report_section(run, "B3", "\n".join(lines))
