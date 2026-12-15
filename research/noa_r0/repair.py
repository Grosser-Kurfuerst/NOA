"""R0-D0 修复候选筛选与正式裁决（离线、确定性、不加载模型）。

只实现 D0：读取并校验 A/B1/B2/B3/C 的冻结产物，按预设规则计算 W（窗口）
与 H（GDN 层头）票数，并按预算与固定优先级写出 d/decision.json。
不实现 D1/D2/D3 原型逻辑。
"""
from __future__ import annotations

import collections
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import measure as Bm
from . import traces as T
from . import util as U

R0_D0_VERSION = "R0-D0/v1"
KINDS = ("EVICT", "RETRACT")
WINDOWS = (64, 256)
WINDOW_TASKS = 10
WINDOW_DELTA = 256
WINDOW_D = 512
WINDOW_POSITION = "mid"
MIN_TASK_SUPPORT = 6
H_TASK_COUNT = 10
H_DISTANCES = (1024, 4096)
H_TOP_FRACTION = 0.05
H_MAX_HEADS = 8
H_HEADS = 32
H_RECURRENT_LAYERS = (
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14,
    16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
)
H_HEAD_TOTAL = len(H_RECURRENT_LAYERS) * H_HEADS
C_CLASS_COUNTS = {
    "EVICT/redundant": 8,
    "RETRACT/clean": 8,
    "RETRACT/coupled": 8,
}

SELECT_OUTPUT_FILES = (
    "decision.json",
    "status.json",
    "inputs.json",
    "w_votes.csv",
    "h_heads.csv",
    "h_details.csv",
    "h_tasks.csv",
)
REQUIRED_INPUTS = (
    "a/status.json",
    "a/manifest.json",
    "b/smoke/status.json",
    "b/smoke/noise.json",
    "b/matrix/status.json",
    "b/matrix/paired.csv",
    "b/matrix/window-diagnostic.csv",
    "b/distance/status.json",
    "b/distance/paired.csv",
    "b/distance/states.csv",
    "c/manifest.json",
    "c/status.json",
    "c/explore.jsonl",
    "c/paired.csv",
    "c/metrics.csv",
    "report.md",
)
REPORT_MARKERS = (
    "<!-- begin:A -->",
    "<!-- begin:B -->",
    "<!-- begin:B2 -->",
    "<!-- begin:B3 -->",
    "<!-- begin:C -->",
    "## C · R0-C 真实轨迹验证",
)

W_COLUMNS = [
    "task_id", "case_id", "kind", "delta", "d", "position", "w",
    "E_B", "E_C", "E_D", "E_w", "E_D_minus_E_C", "E_D_minus_E_w",
    "cond_d_gt_w", "cond_E_B_gt_tau", "cond_E_D_gt_tau",
    "cond_E_D_minus_E_C_gt_tau", "cond_E_D_minus_E_w_gt_tau",
    "cond_E_D_minus_E_w_ge_half_E_D", "support", "failed_conditions",
]
H_HEAD_COLUMNS = [
    "kind", "layer", "head", "tau_h", "noise_undetermined",
    "raw_intersection_count", "filtered_count", "formal_support_count",
    "support_task_ids", "qualifies_min6", "candidate_rank", "selected_candidate",
]
H_DETAIL_COLUMNS = [
    "kind", "task_id", "layer", "head",
    "in_top39_1024", "in_top39_4096", "in_intersection",
    "rank_1024", "rank_4096", "rel_1024", "rel_4096",
    "den_1024", "den_4096", "den_floor", "tau_h", "noise_undetermined",
    "filter_pass", "failed_filter_conditions",
    "kl_C_1024", "kl_C_4096", "output_kl_ok", "zero_distance_ok", "formal_vote",
]
H_TASK_COLUMNS = [
    "kind", "task_id", "intersection_count", "filter_pass_count", "formal_vote_count",
    "kl_C_1024", "kl_C_4096", "output_kl_ok", "zero_distance_ok", "formal_eligible",
]


class RepairError(RuntimeError):
    """R0-D0 显式失败基类。"""


class RepairInvalidError(RepairError):
    """输入缺失、哈希不符、配对错乱或数值异常。"""


# --------------------------------------------------------------------------- 基础校验
def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RepairInvalidError(message)


def _finite_number(value: Any, what: str, *, nonneg: bool = False) -> float:
    if isinstance(value, bool) or value is None:
        raise RepairInvalidError(f"{what} 不是有效数值：{value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise RepairInvalidError(f"{what} 无法解析为数值：{value!r}") from exc
    if not math.isfinite(f):
        raise RepairInvalidError(f"{what} 非有限值：{value!r}")
    if nonneg and f < 0:
        raise RepairInvalidError(f"{what} 为负值：{value!r}")
    return f


def _int_field(value: Any, what: str) -> int:
    if isinstance(value, bool) or value is None:
        raise RepairInvalidError(f"{what} 不是有效整数：{value!r}")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise RepairInvalidError(f"{what} 不是整数：{value!r}") from exc


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise RepairInvalidError(f"{what} 缺失：{path}")
    return path


def _load_json(path: Path, what: str) -> Any:
    _require_file(path, what)
    try:
        return U.read_json(path)
    except Exception as exc:
        raise RepairInvalidError(f"{what} JSON 解析失败：{exc}") from exc


def _load_csv(path: Path, what: str) -> Tuple[List[str], List[Dict[str, str]]]:
    _require_file(path, what)
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = Bm.U_csv_reader(f)
            if reader.fieldnames is None:
                raise RepairInvalidError(f"{what} 缺少表头：{path}")
            rows = list(reader)
            return list(reader.fieldnames), rows
    except RepairInvalidError:
        raise
    except Exception as exc:
        raise RepairInvalidError(f"{what} CSV 解析失败：{exc}") from exc


def _verify_sha(path: Path, expected: Any, what: str) -> None:
    _require_file(path, what)
    _require(isinstance(expected, str) and len(expected) == 64, f"{what} 缺少有效 SHA-256 记录")
    actual = U.sha256_file(path)
    _require(actual == expected, f"{what} 哈希不一致：当前 {actual} != 记录 {expected}")


def _wrap_validator(call, what: str):
    try:
        return call()
    except RepairInvalidError:
        raise
    except Exception as exc:
        raise RepairInvalidError(f"{what}：{exc}") from exc


def _bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return False


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _declared_window_skip(status: Mapping[str, Any]) -> bool:
    """只接受 B2 明确的主动跳过声明；缺失或 0 行本身不算主动声明。"""
    wd = status.get("window_diagnostic")
    flags = [
        status.get("window_diagnostic_skipped"),
        status.get("window_skipped"),
        wd.get("skipped") if isinstance(wd, Mapping) else None,
    ]
    if any(flag is True for flag in flags):
        return True
    reason = status.get("window_diagnostic_skip_reason")
    if reason is None and isinstance(wd, Mapping):
        reason = wd.get("reason")
    rows = (status.get("counts") or {}).get("window_diagnostic_rows")
    return bool(reason) and rows == 0


# --------------------------------------------------------------------------- 输入校验
def _validate_b1_zero_and_noise(
    run: Path, b1_status: Mapping[str, Any], noise: Mapping[str, Any]
) -> Dict[str, Any]:
    _require(b1_status.get("selfcheck_pass") is True, "B1 selfcheck_pass 不是 true")
    _require(b1_status.get("noise_pass") is True, "B1 noise_pass 不是 true")
    selfcheck = b1_status.get("selfcheck") or {}
    zero = selfcheck.get("zero_distance_fork") or {}
    _require(zero.get("pass") is True, "B1 零距离同源分叉自检未通过")
    zero_cases = zero.get("cases") or []
    _require(bool(zero_cases), "B1 零距离同源分叉自检没有记录")
    for case in zero_cases:
        ok = (
            case.get("pass") is True
            and case.get("prefix_kv_bitwise_unchanged") is True
            and case.get("no_rotation") is True
            and _finite_number(case.get("ab_max_abs"), "B1 zero ab_max_abs", nonneg=True)
            <= Bm.RECOVERY_TOL
            and _finite_number(case.get("cd_max_abs"), "B1 zero cd_max_abs", nonneg=True)
            <= Bm.RECOVERY_TOL
        )
        _require(ok, f"B1 零距离自检异常记录：{case.get('case_id')}")
    cross = selfcheck.get("cross_length") or {}
    _require(cross.get("structural_pass") is True, "B1 跨长度结构自检未通过")
    _require(bool(cross.get("cases")), "B1 跨长度标定没有记录")
    noise_cross = noise.get("cross_length_observations") or {}
    _require(noise_cross.get("structural_pass") is True, "B1 noise 跨长度结构标记未通过")
    _require(bool(noise_cross.get("cases")), "B1 noise 跨长度观测缺失")
    for row in noise_cross.get("cases", []):
        _require(row.get("structural_pass") is True, f"B1 noise 跨长度结构异常：{row.get('case_id')}")
    _require(not (noise.get("errors") or []), f"B1 noise.json 记录错误：{noise.get('errors')}")

    floor = noise.get("floor")
    _require(isinstance(floor, Mapping), "B1 noise.json 缺少 floor")
    den_floor = _finite_number(floor.get("den_floor"), "noise.floor.den_floor")
    _require(den_floor > 0, f"noise.floor.den_floor 必须为正：{den_floor}")
    floor_tau_kl = _finite_number(floor.get("tau_kl"), "noise.floor.tau_kl")
    floor_tau_h = _finite_number(floor.get("tau_h"), "noise.floor.tau_h")
    _require(floor_tau_kl > 0 and floor_tau_h > 0, "noise.floor 阈值必须为正")
    tau_kl = _finite_number(noise.get("tau_kl"), "noise.tau_kl")
    _require(tau_kl >= floor_tau_kl and tau_kl > 0, f"noise.tau_kl 异常：{tau_kl}")

    tau_head = noise.get("tau_head")
    _require(isinstance(tau_head, Mapping), "B1 noise.json 缺少 tau_head 映射")
    expected_labels = {
        f"{layer}:{head}" for layer in H_RECURRENT_LAYERS for head in range(H_HEADS)
    }
    _require(set(tau_head) == expected_labels, "tau_head 层头集合与 24×32 不一致")
    undetermined_saved = noise.get("undetermined_heads")
    _require(isinstance(undetermined_saved, list), "undetermined_heads 不是列表")
    undetermined_calc: List[str] = []
    for label in sorted(expected_labels):
        entry = tau_head[label]
        _require(isinstance(entry, Mapping), f"tau_head[{label}] 不是对象")
        layer = _int_field(entry.get("layer"), f"tau_head[{label}].layer")
        head = _int_field(entry.get("head"), f"tau_head[{label}].head")
        _require(label == f"{layer}:{head}", f"tau_head[{label}] 层头不一致")
        _require(isinstance(entry.get("undetermined"), bool), f"tau_head[{label}] 缺少 undetermined")
        if entry["undetermined"]:
            _require(entry.get("tau") is None, f"tau_head[{label}] 不可判定但仍保存 tau")
            undetermined_calc.append(label)
        else:
            tau = _finite_number(entry.get("tau"), f"tau_head[{label}].tau")
            _require(tau >= floor_tau_h and tau > 0, f"tau_head[{label}] 阈值异常：{tau}")
    _require(
        sorted(undetermined_saved) == sorted(undetermined_calc),
        "undetermined_heads 与 tau_head 标记不一致",
    )

    # 用冻结原始逐头观测独立复算 τH 并校验结构/非有限值/缺失头/重复头
    raw_entries = noise.get("raw_head_observations") or []
    _require(bool(raw_entries), "noise.json 缺少 raw_head_observations")
    head_rows: List[Dict[str, Any]] = []
    sources = set()
    for entry in raw_entries:
        rel = entry.get("path")
        _require(isinstance(rel, str) and rel, "raw_head_observations 缺少 path")
        path = run / rel
        _verify_sha(path, entry.get("sha256"), f"B1 原始逐头观测 {rel}")
        _, rows = _load_csv(path, f"B1 原始逐头观测 {rel}")
        _require(
            entry.get("rows") == len(rows),
            f"B1 原始逐头观测行数不符：{rel} 记录 {entry.get('rows')} 实际 {len(rows)}",
        )
        for row in rows:
            _require(
                row.get("source") == entry.get("source"),
                f"B1 原始逐头观测 source 与记录不一致：{rel}",
            )
        sources.add(entry.get("source"))
        head_rows.extend(rows)
    _require(
        {"same_text_chunking", "no_edit_restore"} <= sources,
        f"B1 原始逐头观测来源不完整：{sorted(sources)}",
    )
    chunk_obs = noise.get("same_text_chunking_observations") or []
    no_edit_obs = noise.get("no_edit_observations") or []
    _require(bool(chunk_obs) and bool(no_edit_obs), "B1 噪声观测列表为空")
    errors = _wrap_validator(
        lambda: Bm.validate_noise_artifact(
            dict(noise),
            head_rows,
            list(H_RECURRENT_LAYERS),
            H_HEADS,
            expected_chunk_cases=len(chunk_obs),
            expected_no_edit_cases=len(no_edit_obs),
            conv_rows=noise.get("same_text_chunking_conv"),
        ),
        "B1 冻结噪声复算失败",
    )
    _require(not errors, f"B1 冻结噪声复算错误：{errors[:5]}")
    return {
        "tau_kl": tau_kl,
        "den_floor": den_floor,
        "floor": {
            "tau_kl": floor_tau_kl,
            "tau_h": floor_tau_h,
            "den_floor": den_floor,
        },
        "tau_head": tau_head,
        "undetermined_heads": sorted(undetermined_calc),
        "floor_tau_h": floor_tau_h,
    }


def _validate_matrix_core_rows(
    cases: Sequence[Mapping[str, Any]],
    groups: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
    window_rows: Sequence[Mapping[str, Any]],
    *,
    expect_window: bool,
) -> None:
    case_ids = [c.get("case_id") for c in cases]
    _require(
        len(cases) == Bm.B2_EXPECTED_CASES and len(set(case_ids)) == Bm.B2_EXPECTED_CASES,
        f"矩阵样本须为 {Bm.B2_EXPECTED_CASES} 个唯一 case_id，实际 {len(cases)}",
    )
    strata: Dict[str, int] = {}
    for case in cases:
        _require(case.get("source", {}).get("evidence") == "suffix", f"{case.get('case_id')} evidence 不是 suffix")
        key = f"{case.get('kind')}-dx{case.get('delta')}-{case.get('position')}"
        strata[key] = strata.get(key, 0) + 1
    _require(
        len(strata) == Bm.B2_STRATA and all(v == Bm.B2_CASES_PER_STRATUM for v in strata.values()),
        f"矩阵分层不符：{strata}",
    )
    gkeys = [(r.get("case_id"), r.get("group")) for r in groups]
    _require(
        len(groups) == Bm.B2_EXPECTED_GROUP_RECORDS and len(set(gkeys)) == Bm.B2_EXPECTED_GROUP_RECORDS,
        "矩阵四组记录数量或唯一性异常",
    )
    by_case: Dict[Any, set] = {}
    for cid, grp in gkeys:
        by_case.setdefault(cid, set()).add(grp)
    _require(
        set(by_case) == set(case_ids) and all(v == set(Bm.GROUPS) for v in by_case.values()),
        "矩阵四组记录未覆盖每例 A/B/C/D",
    )
    pids = [r.get("case_id") for r in paired_rows]
    _require(
        len(paired_rows) == Bm.B2_EXPECTED_PAIRED_ROWS
        and len(set(pids)) == Bm.B2_EXPECTED_PAIRED_ROWS
        and set(pids) == set(case_ids),
        "B2 配对记录数量或 case_id 集合异常",
    )
    if expect_window:
        wkeys = [(r.get("case_id"), str(r.get("w"))) for r in window_rows]
        _require(
            len(window_rows) == Bm.B2_EXPECTED_WINDOW_ROWS
            and len(set(wkeys)) == Bm.B2_EXPECTED_WINDOW_ROWS,
            "窗口诊断须为 40 条唯一 (case_id,w)",
        )


def _validate_b2_core(
    run: Path,
    root: Path,
    pre: Mapping[str, Any],
    noise: Mapping[str, Any],
    status: Mapping[str, Any],
    *,
    expect_window: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    d = run / "b" / "matrix"
    required = ["cases.jsonl", "groups.jsonl", "paired.csv", "status.json"]
    if expect_window:
        required.append("window-diagnostic.csv")
    for name in required:
        _require_file(d / name, f"B2 产物 b/matrix/{name}")
    _require(status.get("status") == "pass", f"B2 状态不是 pass：{status.get('status')}")
    _require(status.get("run_id") == run.name, "B2 run_id 与当前运行目录不一致")
    _wrap_validator(lambda: Bm._check_a_ref(status.get("a_run", {}), pre, "B2"), "B2 A 交接校验失败")
    b1_rec = status.get("b1") or {}
    smoke = run / "b" / "smoke"
    _require(b1_rec.get("run_id") == run.name, "B2 记录的 B1 run_id 不一致")
    _verify_sha(smoke / "status.json", b1_rec.get("status_sha256"), "B2 记录的 b/smoke/status.json")
    _verify_sha(smoke / "noise.json", b1_rec.get("noise_sha256"), "B2 记录的 b/smoke/noise.json")
    noise_sha = U.sha256_file(smoke / "noise.json")
    _require(status.get("noise_sha256") == noise_sha, "B2 冻结噪声哈希与当前 noise.json 不一致")
    _require(
        _finite_number(status.get("tau_kl_frozen"), "B2 tau_kl_frozen") == noise["tau_kl"],
        "B2 冻结 tau_kl 与 B1 noise.json 不一致",
    )
    counts = status.get("counts") or {}
    expected_window_rows = Bm.B2_EXPECTED_WINDOW_ROWS if expect_window else 0
    _require(
        counts.get("actual_cases") == Bm.B2_EXPECTED_CASES
        and counts.get("actual_group_records") == Bm.B2_EXPECTED_GROUP_RECORDS
        and counts.get("paired_rows") == Bm.B2_EXPECTED_PAIRED_ROWS
        and counts.get("window_diagnostic_rows") == expected_window_rows,
        f"B2 计数不符：{counts}",
    )
    hashes = status.get("hashes") or {}
    inputs = status.get("inputs") or {}
    _verify_sha(d / "cases.jsonl", inputs.get("cases_sha256"), "b/matrix/cases.jsonl")
    _verify_sha(d / "groups.jsonl", hashes.get("groups_sha256"), "b/matrix/groups.jsonl")
    _verify_sha(d / "paired.csv", hashes.get("paired_sha256"), "b/matrix/paired.csv")
    if expect_window:
        _verify_sha(
            d / "window-diagnostic.csv",
            hashes.get("window_sha256"),
            "b/matrix/window-diagnostic.csv",
        )
    if hashes.get("summary_sha256"):
        _verify_sha(d / "summary.csv", hashes.get("summary_sha256"), "b/matrix/summary.csv")
    _wrap_validator(
        lambda: Bm._check_core_sources(root, status.get("source_sha256", {}), "B2"), "B2 核心源码校验失败"
    )
    cases = _wrap_validator(lambda: U.read_jsonl(d / "cases.jsonl"), "读取 b/matrix/cases.jsonl")
    groups = _wrap_validator(lambda: U.read_jsonl(d / "groups.jsonl"), "读取 b/matrix/groups.jsonl")
    _, paired_rows = _load_csv(d / "paired.csv", "b/matrix/paired.csv")
    if expect_window:
        _, window_rows = _load_csv(d / "window-diagnostic.csv", "b/matrix/window-diagnostic.csv")
    else:
        window_rows = []
    _validate_matrix_core_rows(cases, groups, paired_rows, window_rows, expect_window=expect_window)
    return cases, groups, paired_rows, window_rows


def _validate_b3(
    run: Path,
    root: Path,
    pre: Mapping[str, Any],
    noise_ctx: Mapping[str, Any],
    seed: int,
) -> Dict[str, Any]:
    d = run / "b" / "distance"
    hash_files = {
        "cases_sha256": "cases.jsonl",
        "groups_sha256": "groups.jsonl",
        "paired_sha256": "paired.csv",
        "summary_sha256": "summary.csv",
        "curve_sha256": "curve.csv",
        "heatmap_sha256": "states-heatmap.csv",
        "ranks_sha256": "states-ranks.csv",
        "conv_summary_sha256": "conv-summary.csv",
        "states_sha256": "states.csv",
    }
    for rel in hash_files.values():
        _require_file(d / rel, f"B3 产物 b/distance/{rel}")
    status = _load_json(d / "status.json", "b/distance/status.json")
    _require(status.get("status") == "pass", f"B3 状态不是 pass：{status.get('status')}")
    _require(status.get("run_id") == run.name, "B3 run_id 与当前运行目录不一致")
    _require(status.get("seed") == seed, f"B3 seed={status.get('seed')} 与 --seed={seed} 不一致")
    _wrap_validator(lambda: Bm._check_a_ref(status.get("a_run", {}), pre, "B3"), "B3 A 交接校验失败")
    b2_rec = status.get("b2") or {}
    _require(b2_rec.get("run_id") == run.name, "B3 记录的 B2 run_id 不一致")
    _verify_sha(
        run / "b" / "matrix" / "status.json", b2_rec.get("status_sha256"), "B3 记录的 b/matrix/status.json"
    )
    _verify_sha(
        run / "b" / "matrix" / "cases.jsonl",
        b2_rec.get("cases_sha256"),
        "B3 记录的 b/matrix/cases.jsonl",
    )
    _verify_sha(run / "b" / "smoke" / "noise.json", b2_rec.get("noise_sha256"), "B3 记录的 b/smoke/noise.json")
    noise_sha = U.sha256_file(run / "b" / "smoke" / "noise.json")
    _require(status.get("noise_sha256") == noise_sha, "B3 noise_sha256 与当前 noise.json 不一致")
    _require(
        _finite_number(status.get("tau_kl_frozen"), "B3 tau_kl_frozen") == noise_ctx["tau_kl"],
        "B3 冻结 tau_kl 与 B1 noise.json 不一致",
    )
    counts = status.get("counts") or {}
    _require(
        counts.get("actual_cases") == 100
        and counts.get("actual_group_records") == 400
        and counts.get("paired_rows") == 100
        and counts.get("actual_state_records") == 79200,
        f"B3 计数不符：{counts}",
    )
    hashes = status.get("hashes") or {}
    inputs = status.get("inputs") or {}
    for key, rel in hash_files.items():
        expected = hashes.get(key)
        if key == "cases_sha256" and not expected:
            expected = inputs.get("cases_sha256")
        _verify_sha(d / rel, expected, f"B3 b/distance/{rel}")
    if inputs.get("cases_sha256"):
        _require(
            hashes.get("cases_sha256", inputs["cases_sha256"]) == inputs["cases_sha256"],
            "B3 cases 哈希记录不一致",
        )
    _wrap_validator(
        lambda: Bm._check_core_sources(root, status.get("source_sha256", {}), "B3"), "B3 核心源码校验失败"
    )
    cases = _wrap_validator(lambda: U.read_jsonl(d / "cases.jsonl"), "读取 b/distance/cases.jsonl")
    groups = _wrap_validator(lambda: U.read_jsonl(d / "groups.jsonl"), "读取 b/distance/groups.jsonl")
    _, paired_rows = _load_csv(d / "paired.csv", "b/distance/paired.csv")

    expected_combo = {
        (kind, dist, f"t{i:02d}")
        for kind in KINDS
        for dist in Bm.Bcases.DISTANCE_DS
        for i in range(Bm.Bcases.DISTANCE_TASKS)
    }
    case_ids = [c.get("case_id") for c in cases]
    _require(len(cases) == 100 and len(set(case_ids)) == 100, "B3 样本须为 100 个唯一 case_id")
    for case in cases:
        _require(case.get("source", {}).get("evidence") == "prefix", f"{case.get('case_id')} evidence 不是 prefix")
    actual_combo = {(c.get("kind"), c.get("d"), c.get("task_id")) for c in cases}
    _require(actual_combo == expected_combo, f"B3 缺少正式组合：{sorted(expected_combo - actual_combo)[:3]}")
    gkeys = [(r.get("case_id"), r.get("group")) for r in groups]
    _require(
        len(groups) == 400 and set(gkeys) == {(cid, g) for cid in case_ids for g in Bm.GROUPS},
        "B3 四组记录数量或覆盖异常",
    )
    pids = [r.get("case_id") for r in paired_rows]
    _require(
        len(paired_rows) == 100 and len(set(pids)) == 100 and set(pids) == set(case_ids),
        "B3 配对记录数量或 case_id 集合异常",
    )

    case_by_id = {c["case_id"]: c for c in cases}
    paired_norm: List[Dict[str, Any]] = []
    paired_by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for row in paired_rows:
        cid = row.get("case_id")
        _require(cid in case_by_id, f"B3 配对出现未知 case_id：{cid}")
        case = case_by_id[cid]
        row_d = _int_field(row.get("d"), f"B3 {cid}.d")
        _require(
            row.get("task_id") == case.get("task_id")
            and row.get("kind") == case.get("kind")
            and row_d == case.get("d"),
            f"B3 配对与 cases 任务/语义/距离错配：{cid}",
        )
        parsed = {
            "case_id": cid,
            "task_id": row["task_id"],
            "kind": row["kind"],
            "d": row_d,
            "delta": _int_field(row.get("delta"), f"B3 {cid}.delta"),
            "position": row.get("position"),
            "kl_A": _finite_number(row.get("kl_A"), f"B3 {cid}.kl_A", nonneg=True),
            "kl_B": _finite_number(row.get("kl_B"), f"B3 {cid}.kl_B", nonneg=True),
            "kl_C": _finite_number(row.get("kl_C"), f"B3 {cid}.kl_C", nonneg=True),
            "kl_D": _finite_number(row.get("kl_D"), f"B3 {cid}.kl_D", nonneg=True),
            "cross_len_ab_kl": None,
            "cross_len_cd_kl": None,
        }
        if row_d == 0:
            parsed["cross_len_ab_kl"] = _finite_number(
                row.get("cross_len_ab_kl"), f"B3 {cid}.cross_len_ab_kl", nonneg=True
            )
            parsed["cross_len_cd_kl"] = _finite_number(
                row.get("cross_len_cd_kl"), f"B3 {cid}.cross_len_cd_kl", nonneg=True
            )
        paired_norm.append(parsed)
        key = (parsed["task_id"], parsed["kind"], row_d)
        _require(key not in paired_by_key, f"B3 配对 (task,kind,d) 重复：{key}")
        paired_by_key[key] = parsed

    # 零距离异常记录与 paired d=0 交叉核对（按正式记录处理）
    tau_kl = float(noise_ctx["tau_kl"])
    d0_pairs = {k: v for k, v in paired_by_key.items() if k[2] == 0}
    _require(len(d0_pairs) == 20, f"B3 d=0 配对应为 20 行，实际 {len(d0_pairs)}")
    derived_anomalies = {
        (k[0], k[1])
        for k, v in d0_pairs.items()
        if max(v["cross_len_ab_kl"], v["cross_len_cd_kl"]) > tau_kl
    }
    affected = status.get("cross_length_d0_affected")
    _require(isinstance(affected, list), "B3 cross_length_d0_affected 不是列表")
    recorded_anomalies = set()
    for rec in affected:
        _require(isinstance(rec, Mapping), "B3 零距离异常记录不是对象")
        task_id, kind = rec.get("task_id"), rec.get("kind")
        _require(
            (task_id, kind, 0) in d0_pairs,
            f"B3 零距离异常任务不存在：{rec}",
        )
        _require(
            rec.get("case_id") == d0_pairs[(task_id, kind, 0)]["case_id"],
            f"B3 零距离异常 case 错配：{rec}",
        )
        recorded_anomalies.add((task_id, kind))
    _require(
        recorded_anomalies == derived_anomalies,
        f"B3 零距离异常记录与配对跨长度 KL 不一致：记录 {sorted(recorded_anomalies)} 推导 {sorted(derived_anomalies)}",
    )
    zero_ok = {(k[0], k[1]): (k[0], k[1]) not in recorded_anomalies for k in d0_pairs}

    # 流式校验 states.csv：完整 24×32 GDN + 24 Conv、有限非负、无缺失/重复、排除 Conv
    expected_state_keys = set()
    per_case_gdn: Dict[str, Dict[int, set]] = {cid: {} for cid in case_ids}
    per_case_conv: Dict[str, set] = {cid: set() for cid in case_ids}
    per_case_counts: Dict[str, List[int]] = {cid: [0, 0] for cid in case_ids}
    head_groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    expected_layers = set(H_RECURRENT_LAYERS)
    csv_path = d / "states.csv"
    _require_file(csv_path, "b/distance/states.csv")
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = Bm.U_csv_reader(f)
            _require(reader.fieldnames is not None, "b/distance/states.csv 缺少表头")
            required_cols = {
                "case_id", "task_id", "kind", "distance", "channel",
                "layer", "head", "num", "den", "rel",
            }
            _require(
                required_cols <= set(reader.fieldnames),
                f"b/distance/states.csv 缺列：{sorted(required_cols - set(reader.fieldnames))}",
            )
            total_rows = 0
            for row in reader:
                total_rows += 1
                cid = row.get("case_id")
                _require(cid in case_by_id, f"B3 states 出现未知 case_id：{cid}")
                case = case_by_id[cid]
                row_dist = _int_field(row.get("distance"), "B3 states.distance")
                _require(
                    row.get("task_id") == case.get("task_id")
                    and row.get("kind") == case.get("kind")
                    and row_dist == case.get("d"),
                    f"B3 states 与 cases 任务/语义/距离错配：{cid}",
                )
                channel = row.get("channel")
                _require(channel in ("gdn", "conv"), f"B3 states 未知 channel：{cid} {channel}")
                layer = _int_field(row.get("layer"), f"B3 states {cid}.layer")
                head = _int_field(row.get("head"), f"B3 states {cid}.head")
                _require(layer in expected_layers, f"B3 states 非预期层：{cid} layer={layer}")
                if channel == "gdn":
                    _require(0 <= head < H_HEADS, f"B3 states 非预期头：{cid} head={head}")
                else:
                    _require(head == -1, f"B3 states Conv head 应为 -1：{cid} head={head}")
                key = (cid, channel, layer, head)
                _require(key not in expected_state_keys, f"B3 states 重复记录：{key}")
                expected_state_keys.add(key)
                num = _finite_number(row.get("num"), f"B3 states {cid}.num", nonneg=True)
                den = _finite_number(row.get("den"), f"B3 states {cid}.den", nonneg=True)
                rel = _finite_number(row.get("rel"), f"B3 states {cid}.rel", nonneg=True)
                if channel == "gdn":
                    per_case_gdn[cid].setdefault(layer, set()).add(head)
                    per_case_counts[cid][0] += 1
                    if row_dist in H_DISTANCES:
                        head_groups.setdefault(
                            (case["task_id"], case["kind"], row_dist), []
                        ).append(
                            {
                                "layer": layer,
                                "head": head,
                                "num": num,
                                "den": den,
                                "rel": rel,
                                "channel": "gdn",
                            }
                        )
                else:
                    per_case_conv[cid].add(layer)
                    per_case_counts[cid][1] += 1
            _require(total_rows == 79200, f"B3 states 行数不符：{total_rows} != 79200")
            for cid in case_ids:
                gdn_map = per_case_gdn[cid]
                _require(
                    set(gdn_map) == expected_layers
                    and all(heads == set(range(H_HEADS)) for heads in gdn_map.values()),
                    f"B3 states GDN 层头不完整：{cid}",
                )
                _require(per_case_conv[cid] == expected_layers, f"B3 states Conv 层不完整：{cid}")
                _require(
                    per_case_counts[cid] == [H_HEAD_TOTAL, len(H_RECURRENT_LAYERS)],
                    f"B3 states 计数异常：{cid}",
                )
    except RepairInvalidError:
        raise
    except Exception as exc:
        raise RepairInvalidError(f"b/distance/states.csv 解析失败：{exc}") from exc

    return {
        "status": status,
        "cases": cases,
        "paired": paired_norm,
        "paired_by_key": paired_by_key,
        "d0_pairs": d0_pairs,
        "zero_anomalies": sorted(recorded_anomalies),
        "zero_ok": zero_ok,
        "head_groups": head_groups,
    }


def _validate_c(run: Path, seed: int) -> Dict[str, Any]:
    c = run / "c"
    for rel in (
        "manifest.json", "status.json", "explore.jsonl", "holdout.jsonl",
        "groups.jsonl", "paired.csv", "metrics.csv",
    ):
        _require_file(c / rel, f"C 产物 c/{rel}")
    manifest = _load_json(c / "manifest.json", "c/manifest.json")
    status = _load_json(c / "status.json", "c/status.json")
    _require(manifest.get("run_id") == run.name, "C manifest run_id 与当前运行目录不一致")
    _require(manifest.get("seed") == seed, f"C manifest seed={manifest.get('seed')} 与 --seed={seed} 不一致")
    _require(status.get("status") == "pass", f"C 状态不是 pass：{status.get('status')}")
    _require(status.get("run_id") == run.name, "C status run_id 与当前运行目录不一致")
    _require(not (status.get("failures") or []), f"C status failures 非空：{status.get('failures')}")
    _require(status.get("max_new_tokens") == 32, "C max_new_tokens 不是 32")
    _require(status.get("metric_recomputation", {}).get("pass") is True, "C 指标独立复算未通过")
    _require(status.get("scoring_worked_example", {}).get("pass") is True, "C 评分算例未通过")
    checks = status.get("checks") or {}
    _require(bool(checks), "C checks 为空")
    for key, value in checks.items():
        if key == "holdout_predictions":
            _require(value == 0, f"C {key} 不是 0：{value!r}")
        else:
            _require(value is True, f"C checks 未通过：{key}={value!r}")
    counts = status.get("counts") or {}
    _require(
        counts
        == {
            "explore_cases": 24,
            "group_records": 96,
            "paired_rows": 24,
            "holdout_cases": 6,
            "holdout_predictions": 0,
        },
        f"C counts 与正式规模不符：{counts}",
    )
    status_hashes = status.get("hashes") or {}
    manifest_hashes = manifest.get("hashes") or {}
    _verify_sha(c / "manifest.json", status_hashes.get("manifest"), "C 记录 c/manifest.json")
    _verify_sha(c / "explore.jsonl", status_hashes.get("explore"), "C 记录 c/explore.jsonl")
    _verify_sha(c / "holdout.jsonl", status_hashes.get("holdout"), "C 记录 c/holdout.jsonl")
    _verify_sha(c / "groups.jsonl", status_hashes.get("groups"), "C 记录 c/groups.jsonl")
    _verify_sha(c / "paired.csv", status_hashes.get("paired"), "C 记录 c/paired.csv")
    _verify_sha(c / "metrics.csv", status_hashes.get("metrics"), "C 记录 c/metrics.csv")
    for key, rel in (
        ("explore", "explore.jsonl"),
        ("holdout", "holdout.jsonl"),
        ("hypotheses", "hypotheses.md"),
        ("precheck", "precheck.json"),
        ("labels", "labels.jsonl"),
        ("excluded", "excluded.csv"),
    ):
        rec = manifest_hashes.get(key) or {}
        expected = rec.get("sha256")
        raw_path = rec.get("path")
        path = Path(raw_path) if raw_path and Path(str(raw_path)).is_absolute() else c / rel
        if not path.exists() and raw_path and not Path(str(raw_path)).is_absolute():
            path = run / str(raw_path)
        _verify_sha(path, expected, f"C manifest 记录 {rel}")
    hyp_text = (c / "hypotheses.md").read_text(encoding="utf-8")
    if manifest_hashes.get("hypotheses_text_sha256"):
        _require(
            manifest_hashes["hypotheses_text_sha256"] == T.sha256_text(hyp_text),
            "C hypotheses 文本哈希与冻结记录不一致",
        )

    explore = _wrap_validator(lambda: U.read_jsonl(c / "explore.jsonl"), "读取 c/explore.jsonl")
    holdout = _wrap_validator(lambda: U.read_jsonl(c / "holdout.jsonl"), "读取 c/holdout.jsonl")
    groups = _wrap_validator(lambda: U.read_jsonl(c / "groups.jsonl"), "读取 c/groups.jsonl")
    _, paired_rows = _load_csv(c / "paired.csv", "c/paired.csv")
    _, metric_rows = _load_csv(c / "metrics.csv", "c/metrics.csv")
    _require(len(explore) == 24, f"c/explore.jsonl 行数异常：{len(explore)}")
    _require(len(holdout) == 6, f"c/holdout.jsonl 行数异常：{len(holdout)}")
    e_cids = [r.get("case_id") for r in explore]
    h_cids = [r.get("case_id") for r in holdout]
    _require(len(set(e_cids)) == 24 and len(set(h_cids)) == 6, "C 冻结文件存在重复 case_id")
    _require(not (set(e_cids) & set(h_cids)), "C explore/holdout case_id 交叉")
    _require(
        all(r.get("split") == "explore" for r in explore)
        and all(r.get("split") == "holdout" for r in holdout),
        "C 冻结文件 split 标记异常",
    )
    e_tids = [r.get("task_id") for r in explore]
    h_tids = [r.get("task_id") for r in holdout]
    _require(len(set(e_tids)) == 24 and len(set(h_tids)) == 6, "C explore/holdout task_id 重复")
    _require(not (set(e_tids) & set(h_tids)), "C explore/holdout task_id 交叉")
    sub_counts = collections.Counter(
        f"{r.get('kind')}/{r.get('subtype')}" for r in explore
    )
    _require(dict(sub_counts) == C_CLASS_COUNTS, f"C explore 类别分布不符：{dict(sub_counts)}")

    gkeys = [(r.get("case_id"), r.get("group")) for r in groups]
    _require(
        len(groups) == 96 and set(gkeys) == {(cid, g) for cid in e_cids for g in Bm.GROUPS},
        "C groups 数量或覆盖异常",
    )
    _require(not ({r.get("case_id") for r in groups} & set(h_cids)), "C groups 出现 holdout 预测样本")
    pids = [r.get("case_id") for r in paired_rows]
    _require(
        len(paired_rows) == 24 and len(set(pids)) == 24 and set(pids) == set(e_cids),
        "C paired 行数或 case_id 集合异常",
    )
    _require(not ({r.get("case_id") for r in paired_rows} & set(h_cids)), "C paired 出现 holdout 预测样本")
    explore_by_id = {r["case_id"]: r for r in explore}
    paired_norm: List[Dict[str, Any]] = []
    for row in paired_rows:
        cid = row["case_id"]
        case = explore_by_id[cid]
        _require(
            row.get("task_id") == case.get("task_id") and row.get("kind") == case.get("kind"),
            f"C paired 与 explore 任务/语义错配：{cid}",
        )
        paired_norm.append(
            {
                "task_id": row["task_id"],
                "case_id": cid,
                "kind": row["kind"],
                "subtype": case.get("subtype", row.get("subtype")),
                "delta": _int_field(row.get("delta"), f"C {cid}.delta"),
                "d": _int_field(row.get("d"), f"C {cid}.d"),
                "position": row.get("position"),
                "kl_A": _finite_number(row.get("kl_A"), f"C {cid}.kl_A", nonneg=True),
                "kl_B": _finite_number(row.get("kl_B"), f"C {cid}.kl_B", nonneg=True),
                "kl_C": _finite_number(row.get("kl_C"), f"C {cid}.kl_C", nonneg=True),
                "kl_D": _finite_number(row.get("kl_D"), f"C {cid}.kl_D", nonneg=True),
                "correct_A": _bool_flag(row.get("correct_A")),
                "correct_C": _bool_flag(row.get("correct_C")),
                "correct_D": _bool_flag(row.get("correct_D")),
                "stale_hit_C": _bool_flag(row.get("stale_hit_C")),
                "stale_hit_D": _bool_flag(row.get("stale_hit_D")),
            }
        )
    _require(bool(metric_rows), "c/metrics.csv 为空")
    return {
        "manifest": manifest,
        "status": status,
        "explore": explore,
        "holdout": holdout,
        "paired": paired_norm,
        "metrics_rows": metric_rows,
    }


def _validate_report(run: Path) -> Dict[str, Any]:
    path = _require_file(run / "report.md", "正式报告 report.md")
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise RepairInvalidError(f"report.md 读取失败：{exc}") from exc
    _require(bool(text.strip()), "report.md 为空")
    for marker in REPORT_MARKERS:
        _require(marker in text, f"report.md 缺少必要章节标记：{marker}")
    return {"path": "report.md", "sha256": U.sha256_file(path), "bytes": len(text.encode("utf-8"))}


# --------------------------------------------------------------------------- 纯计算：W
def evaluate_window_vote(
    pair: Mapping[str, Any], diag: Mapping[str, Any], tau_kl: float
) -> Dict[str, Any]:
    """单个任务/语义/窗口的 W 计票判断（严格大于与原始未舍入值）。"""
    _require(
        isinstance(tau_kl, (int, float))
        and not isinstance(tau_kl, bool)
        and math.isfinite(float(tau_kl))
        and float(tau_kl) > 0,
        f"tau_kl 异常：{tau_kl!r}",
    )
    tau = float(tau_kl)
    cid = str(pair.get("case_id"))
    task = str(pair.get("task_id"))
    kind = str(pair.get("kind"))
    w = _int_field(diag.get("w"), "W w")
    e_b = _finite_number(pair.get("kl_B"), f"W {cid}.kl_B", nonneg=True)
    e_c = _finite_number(pair.get("kl_C"), f"W {cid}.kl_C", nonneg=True)
    e_d = _finite_number(pair.get("kl_D"), f"W {cid}.kl_D", nonneg=True)
    e_w = _finite_number(diag.get("kl"), f"W {cid}.w={w}.kl", nonneg=True)
    d_val = _int_field(pair.get("d"), f"W {cid}.d")
    delta_val = _int_field(pair.get("delta"), f"W {cid}.delta")
    cond = {
        "d_gt_w": d_val > w,
        "E_B_gt_tau": e_b > tau,
        "E_D_gt_tau": e_d > tau,
        "E_D_minus_E_C_gt_tau": (e_d - e_c) > tau,
        "E_D_minus_E_w_gt_tau": (e_d - e_w) > tau,
        "E_D_minus_E_w_ge_half_E_D": (e_d - e_w) >= (e_d / 2.0),
    }
    failed = [name for name, ok in cond.items() if not ok]
    return {
        "task_id": task,
        "case_id": cid,
        "kind": kind,
        "delta": delta_val,
        "d": d_val,
        "position": pair.get("position"),
        "w": w,
        "E_B": e_b,
        "E_C": e_c,
        "E_D": e_d,
        "E_w": e_w,
        "E_D_minus_E_C": e_d - e_c,
        "E_D_minus_E_w": e_d - e_w,
        "conditions": cond,
        "failed_conditions": failed,
        "support": not failed,
    }


def evaluate_windows(
    pairs: Sequence[Mapping[str, Any]],
    diagnostics: Sequence[Mapping[str, Any]],
    tau_kl: float,
    *,
    base_tasks: Sequence[str],
    skipped_by_b2: bool = False,
) -> Dict[str, Any]:
    """按 D0 规则计算 W 分支票数；输入行需已规范化（数值为 int/float）。"""
    _require(
        isinstance(tau_kl, (int, float))
        and not isinstance(tau_kl, bool)
        and math.isfinite(float(tau_kl))
        and tau_kl > 0,
        f"tau_kl 异常：{tau_kl!r}",
    )
    if skipped_by_b2:
        return {
            "branch": "W",
            "skipped_by_b2": True,
            "qualifies": False,
            "task_count": len(base_tasks),
            "types": {},
            "elimination_reason": "B2 主动声明跳过窗口诊断，W 不参选",
        }
    _require(
        len(base_tasks) == WINDOW_TASKS and len(set(base_tasks)) == WINDOW_TASKS,
        "W 基础任务不是 10 个唯一任务",
    )
    pair_by_case = {}
    for pair in pairs:
        cid = pair.get("case_id")
        _require(cid not in pair_by_case, f"W paired case_id 重复：{cid}")
        pair_by_case[cid] = pair
    diag_map: Dict[Tuple[str, str, int], Mapping[str, Any]] = {}
    for row in diagnostics:
        key = (str(row.get("case_id")), str(row.get("task_id")), _int_field(row.get("w"), "W w"))
        _require(key not in diag_map, f"W 诊断重复记录：{key}")
        diag_map[key] = row
    expected_cases: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for kind in KINDS:
        for task in base_tasks:
            matches = [
                p for p in pairs
                if p.get("kind") == kind
                and p.get("task_id") == task
                and _int_field(p.get("delta"), "B2 delta") == WINDOW_DELTA
                and _int_field(p.get("d"), "B2 d") == WINDOW_D
            ]
            _require(
                len(matches) == 1,
                f"W 需要每个基础任务/语义恰有一个 Δ=256,d=512 的 B2 配对行：{kind}/{task} 实际 {len(matches)}",
            )
            expected_cases[(kind, task)] = matches[0]
    expected_diag_keys = set()
    out_types: Dict[str, Any] = {}
    for kind in KINDS:
        window_results: Dict[str, Any] = {}
        for w in WINDOWS:
            votes: List[Dict[str, Any]] = []
            support_tasks: List[str] = []
            support_cases: List[str] = []
            failed_counter: Dict[str, int] = {}
            for task in base_tasks:
                pair = expected_cases[(kind, task)]
                cid = str(pair["case_id"])
                _require(pair.get("position") == WINDOW_POSITION, f"W 诊断位置不是 mid：{cid}")
                diag_key = (cid, task, w)
                _require(diag_key in diag_map, f"W 窗口诊断缺失：case={cid} w={w}")
                row = diag_map[diag_key]
                expected_diag_keys.add(diag_key)
                _require(
                    row.get("kind") == kind
                    and row.get("delta") == WINDOW_DELTA
                    and row.get("d") == WINDOW_D
                    and row.get("position") == WINDOW_POSITION,
                    f"W 诊断任务/设计错配：{diag_key}",
                )
                vote = evaluate_window_vote(pair, row, tau_kl)
                _require(
                    vote["task_id"] == task
                    and vote["kind"] == kind
                    and vote["w"] == w
                    and vote["case_id"] == cid,
                    f"W 诊断任务/设计错配：{diag_key}",
                )
                if vote["support"]:
                    support_tasks.append(task)
                    support_cases.append(cid)
                for name in vote["failed_conditions"]:
                    failed_counter[name] = failed_counter.get(name, 0) + 1
                votes.append(vote)
            _require(len(support_tasks) == len(set(support_tasks)), f"W {kind}/w={w} 任务重复计票")
            window_results[str(w)] = {
                "w": w,
                "support_count": len(support_tasks),
                "support_task_ids": support_tasks,
                "support_case_ids": support_cases,
                "qualifies_min6": len(support_tasks) >= MIN_TASK_SUPPORT,
                "failed_condition_counts": dict(sorted(failed_counter.items())),
                "votes": votes,
            }
        qualifying = [
            window_results[str(w)] for w in WINDOWS if window_results[str(w)]["qualifies_min6"]
        ]
        selected = min(qualifying, key=lambda x: x["w"]) if qualifying else None
        out_types[kind] = {
            "windows": window_results,
            "qualifies": selected is not None,
            "selected_window": selected["w"] if selected else None,
            "score": selected["support_count"] if selected else 0,
            "support_task_ids": selected["support_task_ids"] if selected else [],
            "support_case_ids": selected["support_case_ids"] if selected else [],
            "selected_window_policy": "两档均达 6/10 时取较小 w；否则取唯一达标档",
        }
    _require(
        set(diag_map) == expected_diag_keys,
        f"W 窗口诊断存在缺失或多余记录：缺少 {len(expected_diag_keys - set(diag_map))} 多余 {len(set(diag_map) - expected_diag_keys)}",
    )
    reasons = []
    for kind in KINDS:
        if not out_types[kind]["qualifies"]:
            counts = {w: out_types[kind]["windows"][str(w)]["support_count"] for w in WINDOWS}
            reasons.append(f"W/{kind} 支持数 {counts} 未达 {MIN_TASK_SUPPORT}/10")
    return {
        "branch": "W",
        "skipped_by_b2": False,
        "qualifies": any(out_types[k]["qualifies"] for k in KINDS),
        "task_count": len(base_tasks),
        "windows": list(WINDOWS),
        "threshold": MIN_TASK_SUPPORT,
        "types": out_types,
        "elimination_reason": "；".join(reasons) if reasons else None,
    }


# --------------------------------------------------------------------------- 纯计算：H
def _validate_head_group(rows: Sequence[Mapping[str, Any]], label: str) -> List[Mapping[str, Any]]:
    gdn = [r for r in rows if r.get("channel", "gdn") == "gdn"]
    expected = {(layer, head) for layer in H_RECURRENT_LAYERS for head in range(H_HEADS)}
    seen = set()
    for row in gdn:
        layer = _int_field(row.get("layer"), f"{label}.layer")
        head = _int_field(row.get("head"), f"{label}.head")
        key = (layer, head)
        _require(key in expected, f"{label} 出现非预期 GDN 层头：{key}")
        _require(key not in seen, f"{label} 重复 GDN 层头：{key}")
        seen.add(key)
        _finite_number(row.get("rel"), f"{label} rel[{key}]", nonneg=True)
        _finite_number(row.get("den"), f"{label} den[{key}]", nonneg=True)
    _require(seen == expected, f"{label} GDN 层头缺失：{len(expected - seen)} 个")
    return gdn


def rank_top5_heads(
    rows: Sequence[Mapping[str, Any]], label: str = "group"
) -> Tuple[List[Mapping[str, Any]], int]:
    """按 rel 降序、layer 升序、head 升序排序并取前 5%（768 头向上取整为 39）。"""
    gdn = _validate_head_group(rows, label)
    ordered = sorted(
        gdn,
        key=lambda r: (-float(r["rel"]), int(r["layer"]), int(r["head"])),
    )
    k = math.ceil(len(ordered) * H_TOP_FRACTION)
    _require(k == 39, f"前 5% 头数应为 39，实际 {k}")
    return ordered, k


def evaluate_heads(
    head_groups: Mapping[Tuple[str, str, int], Sequence[Mapping[str, Any]]],
    paired_kl_c: Mapping[Tuple[str, str, int], float],
    tau_head: Mapping[str, Mapping[str, Any]],
    den_floor: float,
    zero_ok: Mapping[Tuple[str, str], bool],
    tau_kl: float,
    *,
    base_tasks: Sequence[str],
) -> Dict[str, Any]:
    """按 D0 规则计算 H 分支三层重复/过滤/正式票数；不合并不同头的任务集合。"""
    _require(
        isinstance(tau_kl, (int, float))
        and not isinstance(tau_kl, bool)
        and math.isfinite(float(tau_kl))
        and tau_kl > 0,
        f"tau_kl 异常：{tau_kl!r}",
    )
    _require(
        isinstance(den_floor, (int, float))
        and not isinstance(den_floor, bool)
        and math.isfinite(float(den_floor))
        and den_floor > 0,
        f"den_floor 异常：{den_floor!r}",
    )
    _require(
        len(base_tasks) == H_TASK_COUNT and len(set(base_tasks)) == H_TASK_COUNT,
        "H 基础任务不是 10 个唯一任务",
    )
    out_types: Dict[str, Any] = {}
    for kind in KINDS:
        counts: Dict[Tuple[int, int], Dict[str, Any]] = {}
        task_summaries: List[Dict[str, Any]] = []
        detail_rows: List[Dict[str, Any]] = []
        for task in base_tasks:
            for dist in H_DISTANCES:
                key = (task, kind, dist)
                _require(key in head_groups, f"H 缺少状态组：{key}")
                _require(key in paired_kl_c, f"H 缺少配对 kl_C：{key}")
            top_maps: Dict[int, Dict[Tuple[int, int], int]] = {}
            top_sets: Dict[int, set] = {}
            group_maps: Dict[int, Dict[Tuple[int, int], Mapping[str, Any]]] = {}
            for dist in H_DISTANCES:
                rows = head_groups[(task, kind, dist)]
                ordered, k = rank_top5_heads(rows, f"H {task}/{kind}/d={dist}")
                top = ordered[:k]
                top_sets[dist] = {(int(r["layer"]), int(r["head"])) for r in top}
                top_maps[dist] = {
                    (int(r["layer"]), int(r["head"])): idx + 1 for idx, r in enumerate(top)
                }
                group_maps[dist] = {(int(r["layer"]), int(r["head"])): r for r in ordered}
            intersection = sorted(top_sets[H_DISTANCES[0]] & top_sets[H_DISTANCES[1]])
            kl_c_1024 = _finite_number(paired_kl_c[(task, kind, 1024)], f"H {task}/{kind}/1024 kl_C")
            kl_c_4096 = _finite_number(paired_kl_c[(task, kind, 4096)], f"H {task}/{kind}/4096 kl_C")
            output_kl_ok = (kl_c_1024 > float(tau_kl)) and (kl_c_4096 > float(tau_kl))
            zkey = (task, kind)
            _require(zkey in zero_ok, f"H 缺少零距离对照状态：{zkey}")
            zero_distance_ok = bool(zero_ok[zkey])
            formal_eligible = output_kl_ok and zero_distance_ok
            task_votes = []
            task_filter_pass = 0
            for layer, head in intersection:
                label = f"{layer}:{head}"
                entry = tau_head.get(label)
                _require(isinstance(entry, Mapping), f"H 缺少逐头噪声阈值：{label}")
                undetermined = bool(entry.get("undetermined"))
                tau_val = entry.get("tau")
                if undetermined:
                    noise_determined = False
                    tau_num = None
                else:
                    tau_num = _finite_number(tau_val, f"H tau_head[{label}]")
                    _require(tau_num >= 0, f"H tau_head[{label}] 为负")
                    noise_determined = True
                row_1024 = group_maps[1024][(layer, head)]
                row_4096 = group_maps[4096][(layer, head)]
                rel_1024 = _finite_number(row_1024["rel"], f"H {label}/1024 rel", nonneg=True)
                rel_4096 = _finite_number(row_4096["rel"], f"H {label}/4096 rel", nonneg=True)
                den_1024 = _finite_number(row_1024["den"], f"H {label}/1024 den", nonneg=True)
                den_4096 = _finite_number(row_4096["den"], f"H {label}/4096 den", nonneg=True)
                filter_cond = {
                    "den_1024_gt_floor": den_1024 > float(den_floor),
                    "den_4096_gt_floor": den_4096 > float(den_floor),
                    "noise_determined": noise_determined,
                    "rel_1024_gt_tau": tau_num is not None and rel_1024 > tau_num,
                    "rel_4096_gt_tau": tau_num is not None and rel_4096 > tau_num,
                }
                failed_filter = [name for name, ok in filter_cond.items() if not ok]
                filter_pass = not failed_filter
                if filter_pass:
                    task_filter_pass += 1
                formal_vote = filter_pass and formal_eligible
                stats = counts.setdefault(
                    (layer, head),
                    {
                        "layer": layer,
                        "head": head,
                        "tau_h": tau_num,
                        "noise_undetermined": undetermined,
                        "raw_intersection_count": 0,
                        "filtered_count": 0,
                        "formal_support_count": 0,
                        "support_task_ids": [],
                        "filtered_task_ids": [],
                    },
                )
                stats["raw_intersection_count"] += 1
                if filter_pass:
                    stats["filtered_count"] += 1
                    stats["filtered_task_ids"].append(task)
                if formal_vote:
                    stats["formal_support_count"] += 1
                    stats["support_task_ids"].append(task)
                    task_votes.append((layer, head))
                detail_rows.append(
                    {
                        "kind": kind,
                        "task_id": task,
                        "layer": layer,
                        "head": head,
                        "in_top39_1024": (layer, head) in top_sets[1024],
                        "in_top39_4096": (layer, head) in top_sets[4096],
                        "in_intersection": True,
                        "rank_1024": top_maps[1024][(layer, head)],
                        "rank_4096": top_maps[4096][(layer, head)],
                        "rel_1024": rel_1024,
                        "rel_4096": rel_4096,
                        "den_1024": den_1024,
                        "den_4096": den_4096,
                        "den_floor": float(den_floor),
                        "tau_h": tau_num,
                        "noise_undetermined": undetermined,
                        "filter_pass": filter_pass,
                        "failed_filter_conditions": failed_filter,
                        "kl_C_1024": kl_c_1024,
                        "kl_C_4096": kl_c_4096,
                        "output_kl_ok": output_kl_ok,
                        "zero_distance_ok": zero_distance_ok,
                        "formal_vote": formal_vote,
                    }
                )
            task_summaries.append(
                {
                    "kind": kind,
                    "task_id": task,
                    "intersection_count": len(intersection),
                    "filter_pass_count": task_filter_pass,
                    "formal_vote_count": len(task_votes),
                    "kl_C_1024": kl_c_1024,
                    "kl_C_4096": kl_c_4096,
                    "output_kl_ok": output_kl_ok,
                    "zero_distance_ok": zero_distance_ok,
                    "formal_eligible": formal_eligible,
                    "intersection_heads": [f"{l}:{h}" for l, h in intersection],
                }
            )
        summary_rows = []
        for (layer, head), stats in sorted(counts.items()):
            summary_rows.append(
                {
                    "kind": kind,
                    "layer": layer,
                    "head": head,
                    "tau_h": stats["tau_h"],
                    "noise_undetermined": stats["noise_undetermined"],
                    "raw_intersection_count": stats["raw_intersection_count"],
                    "filtered_count": stats["filtered_count"],
                    "formal_support_count": stats["formal_support_count"],
                    "support_task_ids": sorted(set(stats["support_task_ids"])),
                    "filtered_task_ids": sorted(set(stats["filtered_task_ids"])),
                }
            )
        qualifying_heads = [r for r in summary_rows if r["formal_support_count"] >= MIN_TASK_SUPPORT]
        qualifying_heads.sort(key=lambda r: (-r["formal_support_count"], r["layer"], r["head"]))
        candidate_heads = [
            {**row, "qualifies_min6": True, "candidate_rank": idx}
            for idx, row in enumerate(qualifying_heads[:H_MAX_HEADS], start=1)
        ]
        rank_by_key = {
            (c["layer"], c["head"]): c["candidate_rank"] for c in candidate_heads
        }
        for row in summary_rows:
            row["qualifies_min6"] = row["formal_support_count"] >= MIN_TASK_SUPPORT
            row["candidate_rank"] = rank_by_key.get((row["layer"], row["head"]))
            row["selected_candidate"] = row["candidate_rank"] is not None
        score = (
            candidate_heads[0]["formal_support_count"]
            if candidate_heads
            else max((r["formal_support_count"] for r in summary_rows), default=0)
        )
        out_types[kind] = {
            "distances": list(H_DISTANCES),
            "top_fraction": H_TOP_FRACTION,
            "top_count_per_distance": 39,
            "min_task_support": MIN_TASK_SUPPORT,
            "max_heads": H_MAX_HEADS,
            "tau_kl": float(tau_kl),
            "den_floor": float(den_floor),
            "tasks": task_summaries,
            "head_summary": summary_rows,
            "raw_union_head_count": sum(1 for r in summary_rows if r["raw_intersection_count"] > 0),
            "raw_heads_ge6": sum(1 for r in summary_rows if r["raw_intersection_count"] >= MIN_TASK_SUPPORT),
            "raw_heads_all10": sum(1 for r in summary_rows if r["raw_intersection_count"] == H_TASK_COUNT),
            "filtered_union_head_count": sum(1 for r in summary_rows if r["filtered_count"] > 0),
            "filtered_heads_ge6": sum(1 for r in summary_rows if r["filtered_count"] >= MIN_TASK_SUPPORT),
            "formal_max_single_head": score,
            "formal_heads_ge6": len(qualifying_heads),
            "qualifies": bool(candidate_heads),
            "score": score,
            "candidate_heads": candidate_heads,
            "qualifying_heads_total": len(qualifying_heads),
            "details": detail_rows,
        }
    reasons = []
    for kind in KINDS:
        info = out_types[kind]
        if not info["qualifies"]:
            reasons.append(
                f"H/{kind} 最高单头支持 {info['formal_max_single_head']}/10，达到 {MIN_TASK_SUPPORT}/10 的头数 {info['formal_heads_ge6']}"
            )
    return {
        "branch": "H",
        "qualifies": any(out_types[k]["qualifies"] for k in KINDS),
        "task_count": len(base_tasks),
        "threshold": MIN_TASK_SUPPORT,
        "max_heads": H_MAX_HEADS,
        "types": out_types,
        "elimination_reason": "；".join(reasons) if reasons else None,
    }


# --------------------------------------------------------------------------- 最终选型、C 外部观察、预算
def choose_selection(
    w_result: Mapping[str, Any], h_result: Mapping[str, Any]
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates: List[Dict[str, Any]] = []
    if w_result.get("qualifies") and not w_result.get("skipped_by_b2"):
        for kind in KINDS:
            info = (w_result.get("types") or {}).get(kind)
            if info and info.get("qualifies"):
                candidates.append(
                    {
                        "branch": "W",
                        "kind": kind,
                        "score": int(info["score"]),
                        "window": info["selected_window"],
                        "support_task_ids": list(info["support_task_ids"]),
                        "support_case_ids": list(info["support_case_ids"]),
                    }
                )
    if h_result.get("qualifies"):
        for kind in KINDS:
            info = (h_result.get("types") or {}).get(kind)
            if info and info.get("qualifies"):
                head0 = info["candidate_heads"][0]
                candidates.append(
                    {
                        "branch": "H",
                        "kind": kind,
                        "score": int(info["score"]),
                        "candidate_heads": [
                            {
                                "layer": h["layer"],
                                "head": h["head"],
                                "formal_support_count": h["formal_support_count"],
                                "support_task_ids": list(h["support_task_ids"]),
                                "candidate_rank": h["candidate_rank"],
                            }
                            for h in info["candidate_heads"]
                        ],
                        "support_task_ids": list(head0["support_task_ids"]),
                    }
                )
    candidates.sort(
        key=lambda c: (
            -c["score"],
            0 if c["branch"] == "W" else 1,
            0 if c["kind"] == "EVICT" else 1,
        )
    )
    return (candidates[0] if candidates else None), candidates


def summarize_c_observation(
    c_paired: Sequence[Mapping[str, Any]],
    c_explore: Sequence[Mapping[str, Any]],
    tau_kl: float,
) -> Dict[str, Any]:
    per_kind: Dict[str, Any] = {}
    for kind in KINDS:
        rows = [r for r in c_paired if r.get("kind") == kind]
        ex = [r for r in c_explore if r.get("kind") == kind]
        per_kind[kind] = {
            "explore_cases": len(ex),
            "output_kl_C_gt_tau": sum(1 for r in rows if r["kl_C"] > tau_kl),
            "output_kl_D_gt_tau": sum(1 for r in rows if r["kl_D"] > tau_kl),
            "D_minus_C_gt_tau": sum(1 for r in rows if r["kl_D"] - r["kl_C"] > tau_kl),
            "D_minus_C_lt_neg_tau": sum(1 for r in rows if r["kl_D"] - r["kl_C"] < -tau_kl),
            "answer_correct_A": sum(1 for r in rows if r["correct_A"]),
            "answer_correct_C": sum(1 for r in rows if r["correct_C"]),
            "answer_correct_D": sum(1 for r in rows if r["correct_D"]),
            "stale_hit_C": sum(1 for r in rows if r["stale_hit_C"]),
            "stale_hit_D": sum(1 for r in rows if r["stale_hit_D"]),
            "window_probe_present": False,
            "per_head_state_present": False,
        }
    sub_classes: Dict[str, int] = {}
    for row in c_explore:
        key = f"{row.get('kind')}/{row.get('subtype')}"
        sub_classes[key] = sub_classes.get(key, 0) + 1
    return {
        "role": "仅作真实轨迹外部观察，不参与 W/H 投票，不调整阈值或票数，不用新增加性 KL；未读取留出预测",
        "per_kind": per_kind,
        "explore_subclasses": dict(sorted(sub_classes.items())),
        "support_conflict_gaps": {
            "W": "无直接窗口替换探测；仅记录对应语义的 C/D 输出偏差与 D→C 恢复观察，不能把 D→C 改善当作窗口 L1 实际收益",
            "H": "可观察循环状态通道输出 KL（E_C）偏差，但无逐层头状态记录，不能证明具体头规律；E_C 未超参考或答案未改善时按证据不足/冲突单列",
            "evidence_gaps": [
                "C 无 per-head GDN 状态归约，无法在真实样本中验证 H 候选头集合",
                "C 无窗口替换诊断，无法在真实样本中验证 W 窗口收益",
                "holdout 预测为 0，未用留出集选型",
            ],
        },
    }


def bind_c_observation_to_selection(
    c_observation: Mapping[str, Any], candidate: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    """把 C 的支持/冲突/无匹配样本结论与最终选型绑定，仅作外部观察记录。"""
    branch_checks: Dict[str, Any] = {}
    for branch in ("W", "H"):
        per_kind = {}
        for kind in KINDS:
            info = c_observation["per_kind"][kind]
            selected = bool(
                candidate
                and candidate.get("branch") == branch
                and candidate.get("kind") == kind
            )
            if branch == "W":
                detail = {
                    "selected": selected,
                    "verdict": "no_matching_sample",
                    "matching_sample_count": 0,
                    "reason": "C 真实轨迹没有窗口替换探测，无法提供窗口匹配样本",
                    "channel_output_kl_D_gt_tau": info["output_kl_D_gt_tau"],
                    "channel_D_minus_C_gt_tau": info["D_minus_C_gt_tau"],
                    "support_cases": [],
                    "conflict_cases": [],
                }
            else:
                detail = {
                    "selected": selected,
                    "verdict": "no_matching_sample",
                    "matching_sample_count": 0,
                    "reason": "C 只有通道级输出 KL，没有 per-head GDN 状态记录，无法提供头级匹配样本",
                    "channel_output_kl_C_gt_tau": info["output_kl_C_gt_tau"],
                    "support_cases": [],
                    "conflict_cases": [],
                }
            per_kind[kind] = detail
        branch_checks[branch] = per_kind
    out = dict(c_observation)
    out["selection_check"] = {
        "selected_candidate": candidate,
        "verdict": "no_matching_sample",
        "summary": (
            "无选定候选；C 无窗口替换探测与逐头状态记录（无匹配样本），仅保留通道级外部观察，不参与投票"
            if candidate is None
            else "存在 provisional 候选；C 仍无窗口替换探测或逐头状态记录（无匹配样本），仅作外部观察，不参与投票或调整阈值"
        ),
        "branches": branch_checks,
    }
    return out


def assess_budget(
    a_status: Mapping[str, Any],
    b1_status: Mapping[str, Any],
    b2_status: Mapping[str, Any],
    b3_status: Mapping[str, Any],
    c_status: Mapping[str, Any],
    c_explore_count: int,
    branch: Optional[str],
) -> Dict[str, Any]:
    budget = a_status.get("budget")
    _require(isinstance(budget, Mapping), "A 阶段缺少 budget")
    available = _finite_number(budget.get("available_hours"), "A budget.available_hours", nonneg=True)
    timing = b1_status.get("timing") or {}
    b1_s = _finite_number(timing.get("smoke_wall_seconds"), "B1 smoke_wall_seconds", nonneg=True)
    b1_per_case = _finite_number(
        timing.get("smoke_wall_seconds_per_case", 0), "B1 smoke_wall_seconds_per_case", nonneg=True
    )
    if b1_per_case == 0:
        b1_per_case = b1_s / max(1, Bm.B1_EXPECTED_CASES)
    b2_s = _finite_number(b2_status.get("wall_seconds"), "B2 wall_seconds", nonneg=True)
    b3_s = _finite_number(b3_status.get("wall_seconds"), "B3 wall_seconds", nonneg=True)
    c_s = _finite_number(c_status.get("wall_seconds"), "C wall_seconds", nonneg=True)
    _require(c_explore_count > 0, "C explore 样本数为 0")
    elapsed_hours = (b1_s + b2_s + b3_s + c_s) / 3600.0
    remaining_hours = available - elapsed_hours
    c_per_case = c_s / c_explore_count
    per_case = max(b1_per_case, c_per_case)
    branch_cases = 18 if branch == "W" else 30
    c_cases = min(6, c_explore_count)
    minimal_cases = branch_cases + c_cases
    required_hours = minimal_cases * per_case * 4.0 * 3.0 / 3600.0
    fits = remaining_hours > 0 and remaining_hours >= required_hours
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
        "per_case_seconds": per_case,
        "minimal_control_cases": minimal_cases,
        "minimal_control_branch_cases": branch_cases,
        "minimal_control_c_cases": c_cases,
        "required_hours": required_hours,
        "fits_budget": bool(fits),
        "method": "剩余机时 = A 可用小时 - B1/B2/B3/C 实测墙钟折算小时；最小对照下界 = 最小样本数 × max(B1 单例, C 单例) × (预热1+测3) × 3 路；D1 需按实际 L3 耗时重估",
        "note": "预算仅决定 D0 是否允许进入 provisional 候选冻结；本轮不运行原型，不覆盖留出集。",
    }


def _provisional_plan(
    candidate: Mapping[str, Any],
    b2_pairs: Sequence[Mapping[str, Any]],
    b3_pairs: Sequence[Mapping[str, Any]],
    c_explore: Sequence[Mapping[str, Any]],
    seed: int,
    budget: Mapping[str, Any],
) -> Dict[str, Any]:
    branch = candidate["branch"]
    kind = candidate["kind"]
    plan: Dict[str, Any] = {
        "branch": branch,
        "kind": kind,
        "score": candidate["score"],
        "support_task_ids": list(candidate["support_task_ids"]),
        "primary_metric": {
            "name": "paired_kl_improvement",
            "definition": "KL(L3‖L0) - KL(L3‖L1)，按任务取配对 KL 改善中位数，再取任务中位数；正值表示偏差减小",
            "recommend_rule": "结构条件满足时，至少 2 个不同任务改善超过 τD 且各任务中位数的中位数也超过 τD，才推荐 R1 复核；实际答案保持与旧值残留单列",
            "not_a_significance_or_deployment_standard": True,
        },
        "budget_snapshot": dict(budget),
        "controls": [],
        "scope": [
            "provisional 决策需等待独立验收，本轮不标记 selected/completed，不实现不运行原型",
            "窗口诊断收益不是可部署 L1 实际收益；状态偏差不等于输出修复收益",
            "未读取或使用 holdout 预测；补充实验不参与 D0 票数",
        ],
    }
    if branch == "W":
        b2_tasks = sorted({str(r.get("task_id")) for r in b2_pairs})
        control_tasks = b2_tasks[10:13] if len(b2_tasks) >= 13 else []
        control_cases = sorted(
            str(r["case_id"])
            for r in b2_pairs
            if str(r.get("task_id")) in control_tasks
            and _int_field(r.get("delta"), "B2 delta") == WINDOW_DELTA
            and r.get("position") in ("front", "mid", "back")
        )
        plan["window"] = candidate.get("window")
        plan["support_case_ids"] = list(candidate.get("support_case_ids", []))
        plan["controls"].append(
            {
                "name": "W_minimal_suffix_controls",
                "description": "B2 未参与窗口筛选的第 11–13 个基础任务，固定 Δ=256，两类语义×三位置，共 18 例后缀证据样本",
                "n": 18,
                "task_ids": control_tasks,
                "case_ids": control_cases,
                "evidence_position": "suffix",
            }
        )
    else:
        b3_tasks = sorted({str(r.get("task_id")) for r in b3_pairs})
        control_tasks = b3_tasks[:3]
        control_cases = sorted(
            str(r["case_id"]) for r in b3_pairs if str(r.get("task_id")) in control_tasks
        )
        plan["heads"] = [
            {
                "layer": h["layer"],
                "head": h["head"],
                "formal_support_count": h["formal_support_count"],
                "support_task_ids": list(h["support_task_ids"]),
            }
            for h in candidate.get("candidate_heads", [])
        ]
        plan["controls"].append(
            {
                "name": "H_minimal_prefix_controls",
                "description": "B3 前 3 个基础任务，两类语义×全部五档，共 30 例前缀证据样本；含与筛选任务重叠，结果只作探索",
                "n": 30,
                "task_ids": control_tasks,
                "case_ids": control_cases,
                "evidence_position": "prefix",
            }
        )
    c_by_class: Dict[str, List[Dict[str, Any]]] = {}
    for row in c_explore:
        cls = f"{row.get('kind')}/{row.get('subtype')}"
        c_by_class.setdefault(cls, []).append(row)
    c_cases: List[str] = []
    c_tasks: List[str] = []
    for cls in sorted(c_by_class):
        ordered = sorted(
            c_by_class[cls],
            key=lambda r: (T.hash_order_key(seed, str(r.get("task_id"))), str(r.get("case_id"))),
        )
        for row in ordered[:2]:
            c_cases.append(str(row["case_id"]))
            c_tasks.append(str(row["task_id"]))
    plan["controls"].append(
        {
            "name": "C_explore_external_controls",
            "description": "从 C 探索集按冻结任务哈希顺序每类取前 2 例（至多 6 例），禁止按观测结果挑样本",
            "n": len(c_cases),
            "task_ids": c_tasks,
            "case_ids": c_cases,
            "evidence_position": "real_trajectory_external",
        }
    )
    plan["controls"].append(
        {
            "name": "smoke_and_boundary_controls",
            "description": "按 D1/D2 分支补齐短距、长距、零距、边界、隔离、位置、有限值与 L3 恢复一致性检查；D3 用最长样本重新估算预算并冻结 τD",
            "n": "由 D1 smoke 定义",
        }
    )
    return plan


# --------------------------------------------------------------------------- 主流程
def _collect_input_hashes(run: Path, *, window_skipped: bool) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for rel in REQUIRED_INPUTS:
        path = run / rel
        if rel == "b/matrix/window-diagnostic.csv" and window_skipped:
            out[rel] = U.sha256_file(path) if path.is_file() else None
        elif path.is_file():
            out[rel] = U.sha256_file(path)
        else:
            raise RepairInvalidError(f"必要输入缺失：{rel}")
    extras = (
        "a/checks.json", "a/config.yaml", "a/timing.csv",
        "b/smoke/cases.jsonl", "b/smoke/groups.jsonl", "b/smoke/paired.csv",
        "b/smoke/noise-heads.csv", "b/smoke/noise-heads-no-edit.csv",
        "b/matrix/cases.jsonl", "b/matrix/groups.jsonl", "b/matrix/summary.csv",
        "b/distance/cases.jsonl", "b/distance/groups.jsonl",
        "c/holdout.jsonl", "c/groups.jsonl",
    )
    for rel in extras:
        path = run / rel
        if path.is_file():
            out[rel] = U.sha256_file(path)
    for filename in ("c/precheck.json", "c/hypotheses.md", "c/labels.jsonl", "c/excluded.csv"):
        path = run / filename
        if path.is_file():
            out[filename] = U.sha256_file(path)
    return out


def _normalize_b2_pair(row: Mapping[str, str]) -> Dict[str, Any]:
    return {
        "task_id": row.get("task_id"),
        "case_id": row.get("case_id"),
        "kind": row.get("kind"),
        "delta": _int_field(row.get("delta"), "B2 paired.delta"),
        "d": _int_field(row.get("d"), "B2 paired.d"),
        "position": row.get("position"),
        "kl_A": _finite_number(row.get("kl_A"), "B2 paired.kl_A", nonneg=True),
        "kl_B": _finite_number(row.get("kl_B"), "B2 paired.kl_B", nonneg=True),
        "kl_C": _finite_number(row.get("kl_C"), "B2 paired.kl_C", nonneg=True),
        "kl_D": _finite_number(row.get("kl_D"), "B2 paired.kl_D", nonneg=True),
    }


def _normalize_window_rows(rows: Sequence[Mapping[str, str]]) -> List[Dict[str, Any]]:
    out = []
    for row in rows:
        out.append(
            {
                "case_id": row.get("case_id"),
                "task_id": row.get("task_id"),
                "kind": row.get("kind"),
                "delta": _int_field(row.get("delta"), "window delta"),
                "d": _int_field(row.get("d"), "window d"),
                "position": row.get("position"),
                "w": _int_field(row.get("w"), "window w"),
                "kl": _finite_number(row.get("kl"), "window kl", nonneg=True),
            }
        )
    return out


def _prepare_work_tables(
    b2_ctx: Mapping[str, Any], b3_ctx: Mapping[str, Any], noise_ctx: Mapping[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    all_b2_pairs = [_normalize_b2_pair(r) for r in b2_ctx["paired_rows"]]
    base_tasks_w = sorted({str(c.get("task_id")) for c in b2_ctx["cases"]})[:WINDOW_TASKS]
    if b2_ctx["window_skipped"]:
        w_res = evaluate_windows(
            all_b2_pairs, [], noise_ctx["tau_kl"], base_tasks=base_tasks_w, skipped_by_b2=True
        )
    else:
        diagnostics = _normalize_window_rows(b2_ctx["window_rows"])
        w_res = evaluate_windows(
            all_b2_pairs, diagnostics, noise_ctx["tau_kl"], base_tasks=base_tasks_w
        )
    base_tasks_h = sorted({str(c.get("task_id")) for c in b3_ctx["cases"]})[:H_TASK_COUNT]
    paired_kl_c: Dict[Tuple[str, str, int], float] = {}
    for row in b3_ctx["paired"]:
        if row["d"] in H_DISTANCES:
            paired_kl_c[(row["task_id"], row["kind"], row["d"])] = row["kl_C"]
    for kind in KINDS:
        for task in base_tasks_h:
            for dist in H_DISTANCES:
                _require(
                    (task, kind, dist) in paired_kl_c,
                    f"H 缺少 (task,kind,d) 配对记录：{task}/{kind}/{dist}",
                )
    zero_ok = {
        (task, kind): b3_ctx["zero_ok"][(task, kind)]
        for kind in KINDS
        for task in base_tasks_h
    }
    h_res = evaluate_heads(
        b3_ctx["head_groups"],
        paired_kl_c,
        noise_ctx["tau_head"],
        noise_ctx["den_floor"],
        zero_ok,
        noise_ctx["tau_kl"],
        base_tasks=base_tasks_h,
    )
    return w_res, h_res


def _decision_doc(
    *,
    run_id: str,
    seed: int,
    w_result: Mapping[str, Any],
    h_result: Mapping[str, Any],
    c_observation: Mapping[str, Any],
    budget: Mapping[str, Any],
    inputs: Mapping[str, Any],
    noise_ctx: Mapping[str, Any],
    source_sha: Mapping[str, str],
    provisional_plan: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    best, ranked = choose_selection(w_result, h_result)
    reasons: List[str] = []
    if w_result.get("skipped_by_b2"):
        reasons.append("W 不参选：B2 主动声明跳过窗口诊断")
    elif not w_result.get("qualifies"):
        reasons.append(w_result.get("elimination_reason") or "W 全部语义不足 6/10")
    if not h_result.get("qualifies"):
        reasons.append(h_result.get("elimination_reason") or "H 全部语义最高单头不足 6/10")
    decision_status = "skipped"
    allows = False
    if best is not None:
        if budget["fits_budget"]:
            decision_status = "provisional"
            allows = True
            reasons = [
                f"候选 {best['branch']}/{best['kind']} 得分 {best['score']} 达到 6/10，且预算可容纳最小对照；冻结 provisional 决策等待独立验收",
                "本轮禁止标记 selected/completed；不实现、不运行原型",
            ]
        else:
            reasons.append("候选达到 6/10 但剩余机时不足以容纳最小对照，按 D0 规则 skipped")
    elif not budget["fits_budget"]:
        reasons.append("剩余机时不足以容纳最小对照，按 D0 规则 skipped")
    eliminations = {
        "W": {
            "skipped_by_b2": bool(w_result.get("skipped_by_b2")),
            "reason": w_result.get("elimination_reason") or "存在达标候选",
            "types": {}
            if w_result.get("skipped_by_b2")
            else {
                kind: {
                    "windows": {
                        str(w): {
                            "support_count": (w_result.get("types") or {})
                            .get(kind, {})
                            .get("windows", {})
                            .get(str(w), {})
                            .get("support_count", 0),
                            "qualifies_min6": (w_result.get("types") or {})
                            .get(kind, {})
                            .get("windows", {})
                            .get(str(w), {})
                            .get("qualifies_min6", False),
                        }
                        for w in WINDOWS
                    },
                    "qualifies": (w_result.get("types") or {}).get(kind, {}).get("qualifies", False),
                }
                for kind in KINDS
            },
        },
        "H": {
            "reason": h_result.get("elimination_reason") or "存在达标候选",
            "types": {
                kind: {
                    "formal_max_single_head": (h_result.get("types") or {})
                    .get(kind, {})
                    .get("formal_max_single_head", 0),
                    "formal_heads_ge6": (h_result.get("types") or {})
                    .get(kind, {})
                    .get("formal_heads_ge6", 0),
                    "qualifies": (h_result.get("types") or {}).get(kind, {}).get("qualifies", False),
                }
                for kind in KINDS
            },
        },
    }
    scope = [
        "D0 仅按预设规则对 B1/B2/B3 冻结证据计票；6/10 是探索性筛选门槛，不是统计显著性、上线标准或修复收益证明",
        "W 窗口诊断使用 exact 后缀 K/V，仅筛选位置，不是可部署 L1 实测收益；状态偏差、输出 KL 影响与实际修复收益分别记录",
        "H 循环状态单通道误差严格使用 kl_C；排名重复只定位候选，不证明修复这些头能改善输出",
        "C 仅作真实轨迹外部观察，不参与 W/H 投票，不调整阈值/票数，不用两个新增加性 KL，不搜索窗口或层头，未读取留出预测",
        "本轮只执行 D0，未实现 D1/D2/D3 原型，未运行模型或 GPU 推理，未标记 selected/completed",
    ]
    decision = {
        "stage": "D0",
        "version": R0_D0_VERSION,
        "run_id": run_id,
        "seed": seed,
        "created_utc": _utc_now(),
        "decision": decision_status,
        "allows_prototype": allows,
        "prototype_executed": False,
        "pending_independent_acceptance": True,
        "reasons": reasons,
        "eliminations": eliminations,
        "noise_thresholds": {
            "source": "b/smoke/noise.json",
            "sha256": inputs.get("b/smoke/noise.json"),
            "tau_kl": noise_ctx["tau_kl"],
            "den_floor": noise_ctx["den_floor"],
            "floor": noise_ctx["floor"],
            "tau_head_count": len(noise_ctx["tau_head"]),
            "undetermined_heads": noise_ctx["undetermined_heads"],
            "tau_kl_usage": "仅用于 W 的 E_B/E_D/E_D-E_C/E_D-E_w、H 的两档 kl_C 与零距离异常阈值；不用于加性诊断，不硬编码",
        },
        "inputs": inputs,
        "input_validation": {
            "a_status": "pass",
            "b1_status": "pass",
            "b2_status": "pass",
            "b3_status": "pass",
            "c_status": "pass",
            "b1_zero_distance_selfcheck": "pass",
            "b3_zero_anomalies": "以 cross_length_d0_affected 与 paired d=0 交叉核对",
            "report_markers": "pass",
            "b2_window_skipped": bool(w_result.get("skipped_by_b2")),
        },
        "source_sha256": dict(source_sha),
        "w": w_result,
        "h": h_result,
        "c_observation": c_observation,
        "selection": {
            "rule": "最高得分优先；同分先 W 后 H；同分语义按 EVICT 后 RETRACT；W 同语义两窗口均达标取较小 w 且 W 得分为该所选窗口档的支持任务数（两档票数均保留），H 得分取最高频单头支持任务数、不合并不同头任务集合",
            "ranked_candidates": ranked,
            "selected_candidate": best,
            "ties_break": {"branch_order": ["W", "H"], "kind_order": ["EVICT", "RETRACT"]},
        },
        "budget": budget,
        "provisional_plan": provisional_plan,
        "scope": scope,
        "artifacts": {},
    }
    status = {
        "status": decision_status,
        "stage": "D0",
        "run_id": run_id,
        "seed": seed,
        "created_utc": _utc_now(),
        "decision": decision_status,
        "allows_prototype": allows,
        "prototype_executed": False,
        "pending_independent_acceptance": True,
        "failures": [],
        "reasons": reasons,
        "tau_kl_frozen": noise_ctx["tau_kl"],
        "source_sha256": dict(source_sha),
        "budget": {
            "fits_budget": budget["fits_budget"],
            "remaining_hours": budget["remaining_hours"],
            "required_hours": budget["required_hours"],
        },
        "artifacts": {},
    }
    return decision, status, best


def _write_csv_outputs(d: Path, w_result: Mapping[str, Any], h_result: Mapping[str, Any]) -> None:
    w_rows = []
    if not w_result.get("skipped_by_b2"):
        for kind in KINDS:
            info = (w_result.get("types") or {}).get(kind) or {}
            for w in WINDOWS:
                window = (info.get("windows") or {}).get(str(w)) or {}
                for vote in window.get("votes", []):
                    conds = vote["conditions"]
                    w_rows.append(
                        {
                            "task_id": vote["task_id"],
                            "case_id": vote["case_id"],
                            "kind": vote["kind"],
                            "delta": vote["delta"],
                            "d": vote["d"],
                            "position": vote["position"],
                            "w": vote["w"],
                            "E_B": vote["E_B"],
                            "E_C": vote["E_C"],
                            "E_D": vote["E_D"],
                            "E_w": vote["E_w"],
                            "E_D_minus_E_C": vote["E_D_minus_E_C"],
                            "E_D_minus_E_w": vote["E_D_minus_E_w"],
                            "cond_d_gt_w": conds["d_gt_w"],
                            "cond_E_B_gt_tau": conds["E_B_gt_tau"],
                            "cond_E_D_gt_tau": conds["E_D_gt_tau"],
                            "cond_E_D_minus_E_C_gt_tau": conds["E_D_minus_E_C_gt_tau"],
                            "cond_E_D_minus_E_w_gt_tau": conds["E_D_minus_E_w_gt_tau"],
                            "cond_E_D_minus_E_w_ge_half_E_D": conds["E_D_minus_E_w_ge_half_E_D"],
                            "support": vote["support"],
                            "failed_conditions": ";".join(vote["failed_conditions"]),
                        }
                    )
    U.write_csv(d / "w_votes.csv", w_rows, W_COLUMNS)
    head_rows = []
    detail_rows = []
    task_rows = []
    for kind in KINDS:
        info = (h_result.get("types") or {}).get(kind) or {}
        head_rows.extend(info.get("head_summary", []))
        detail_rows.extend(info.get("details", []))
        task_rows.extend(info.get("tasks", []))
    formatted_heads = []
    for row in head_rows:
        r = dict(row)
        r["support_task_ids"] = ";".join(r.get("support_task_ids") or [])
        formatted_heads.append(r)
    formatted_detail = []
    for row in detail_rows:
        r = dict(row)
        r["failed_filter_conditions"] = ";".join(r.get("failed_filter_conditions") or [])
        formatted_detail.append(r)
    U.write_csv(d / "h_heads.csv", formatted_heads, H_HEAD_COLUMNS)
    U.write_csv(d / "h_details.csv", formatted_detail, H_DETAIL_COLUMNS)
    U.write_csv(d / "h_tasks.csv", task_rows, H_TASK_COLUMNS)


def run_select(run_dir: str, research_root: str, seed: int = 42) -> int:
    run = Path(run_dir).resolve()
    root = Path(research_root).resolve()
    _require(run.is_dir(), f"运行目录不存在：{run}")
    d = run / "d"
    existing = [name for name in SELECT_OUTPUT_FILES if (d / name).exists()]
    _require(not existing, f"D0 输出已存在，拒绝覆盖：{d} -> {existing}")

    t_start = time.perf_counter()
    pre = _wrap_validator(lambda: Bm.preflight_a(run, root), "A 阶段校验失败")
    a_manifest = pre.get("manifest") or {}
    _require(a_manifest.get("seed") == seed, f"A manifest seed={a_manifest.get('seed')} 与 --seed={seed} 不一致")
    a_status = pre.get("a_status") or {}

    b1_status = _load_json(run / "b" / "smoke" / "status.json", "b/smoke/status.json")
    _require(b1_status.get("seed") == seed, f"B1 seed={b1_status.get('seed')} 与 --seed={seed} 不一致")
    noise = _wrap_validator(lambda: Bm.validate_b1(run, root, pre), "B1 校验失败")
    noise_ctx = _validate_b1_zero_and_noise(run, b1_status, noise)
    b1_noise = _load_json(run / "b" / "smoke" / "noise.json", "b/smoke/noise.json")
    _require(
        _finite_number(b1_noise.get("tau_kl"), "B1 noise.tau_kl") == noise_ctx["tau_kl"],
        "B1 noise tau_kl 与复核不一致",
    )

    matrix_status = _load_json(run / "b" / "matrix" / "status.json", "b/matrix/status.json")
    _require(matrix_status.get("seed") == seed, f"B2 seed={matrix_status.get('seed')} 与 --seed={seed} 不一致")
    window_skipped = _declared_window_skip(matrix_status)
    if window_skipped:
        _require(
            (matrix_status.get("counts") or {}).get("window_diagnostic_rows") == 0,
            "B2 声明跳过窗口诊断但 window_diagnostic_rows 不为 0：数据口径冲突",
        )
        cases2, groups2, paired2, window2 = _validate_b2_core(
            run, root, pre, noise, matrix_status, expect_window=False
        )
    else:
        _wrap_validator(lambda: Bm.validate_b2(run, root, pre, noise), "B2 校验失败")
        cases2, groups2, paired2, window2 = _validate_b2_core(
            run, root, pre, noise, matrix_status, expect_window=True
        )
    b2_ctx = {
        "cases": cases2,
        "groups": groups2,
        "paired_rows": paired2,
        "window_rows": window2,
        "window_skipped": window_skipped,
    }

    b3_ctx = _validate_b3(run, root, pre, noise_ctx, seed)
    c_ctx = _validate_c(run, seed)
    report_ctx = _validate_report(run)

    input_hashes = _collect_input_hashes(run, window_skipped=window_skipped)
    input_hashes["report.md"] = report_ctx["sha256"]

    w_res, h_res = _prepare_work_tables(b2_ctx, b3_ctx, noise_ctx)
    c_observation = summarize_c_observation(c_ctx["paired"], c_ctx["explore"], noise_ctx["tau_kl"])
    best, _ranked = choose_selection(w_res, h_res)
    c_observation = bind_c_observation_to_selection(c_observation, best)
    budget = assess_budget(
        a_status,
        b1_status,
        matrix_status,
        b3_ctx["status"],
        c_ctx["status"],
        len(c_ctx["explore"]),
        best["branch"] if best else None,
    )
    provisional_plan = None
    if best is not None and budget["fits_budget"]:
        provisional_plan = _provisional_plan(
            best,
            [_normalize_b2_pair(r) for r in b2_ctx["paired_rows"]],
            b3_ctx["paired"],
            c_ctx["explore"],
            seed,
            budget,
        )
    source_sha = U.hash_sources(
        root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
    )
    decision, status, _best = _decision_doc(
        run_id=run.name,
        seed=seed,
        w_result=w_res,
        h_result=h_res,
        c_observation=c_observation,
        budget=budget,
        inputs=input_hashes,
        noise_ctx=noise_ctx,
        source_sha=source_sha,
        provisional_plan=provisional_plan,
    )

    d.mkdir(parents=True, exist_ok=True)
    U.write_json(
        d / "inputs.json",
        {
            "run_id": run.name,
            "seed": seed,
            "version": R0_D0_VERSION,
            "files": input_hashes,
            "report": report_ctx,
            "noise_thresholds_source": {
                "path": "b/smoke/noise.json",
                "sha256": input_hashes["b/smoke/noise.json"],
            },
        },
    )
    _write_csv_outputs(d, w_res, h_res)
    detail_names = ("inputs.json", "w_votes.csv", "h_heads.csv", "h_details.csv", "h_tasks.csv")
    artifact_hashes = {name: U.sha256_file(d / name) for name in detail_names}
    decision["artifacts"] = dict(artifact_hashes)
    U.write_json(d / "decision.json", decision)
    artifact_hashes["decision.json"] = U.sha256_file(d / "decision.json")
    status["artifacts"] = dict(artifact_hashes)
    status["wall_seconds"] = time.perf_counter() - t_start
    U.write_json(d / "status.json", status)
    print(
        f"SELECT: status={decision['decision']} allows_prototype={decision['allows_prototype']} "
        f"W_qualifies={w_res.get('qualifies')} H_qualifies={h_res.get('qualifies')} "
        f"budget_fits={budget['fits_budget']} wall_s={status['wall_seconds']:.3f}"
    )
    return 0
