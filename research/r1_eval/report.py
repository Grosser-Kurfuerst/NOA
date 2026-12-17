"""Render the Chinese offline evaluation report from computed results."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\\", "\\\\").replace("|", "\\|")
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    return text


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def _metric_mean(stratum: Mapping[str, Any], name: str) -> Any:
    return stratum["metrics"][name]["mean"]


def render_report(
    *,
    summary_metrics: Mapping[str, Any],
    scored_paired: Sequence[Mapping[str, Any]],
    scored_groups: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Any],
    context: Mapping[str, Any],
) -> str:
    params = summary_metrics["parameters"]
    denom = summary_metrics["denominators"]
    strata = summary_metrics["strata"]
    behavior = summary_metrics["behavior"]
    c_cases = summary_metrics["c_cases"]
    state_summary = summary_metrics["state_heads"]
    baseline_cases = baseline.get("cases", {})
    lines: List[str] = []
    lines.append("# R1-1B Qwen3.5-4B Q4_K_M 离线评估报告")
    lines.append("")
    lines.append(f"- `run_id`: `{summary_metrics['run_id']}`")
    lines.append(f"- `schema_version`: `{summary_metrics.get('schema_version', 'NA')}`")
    lines.append(f"- `NOA_R1_SOURCE_SHA256`（Go 测量程序）: `{summary_metrics['source_sha256']}`")
    lines.append(f"- `eval_source_sha256`（评估器）: `{summary_metrics.get('eval_source_sha256', 'NA')}`")
    r0_hashes = summary_metrics.get("r0_scorer_hashes") or {}
    lines.append(
        "- `r0_scorer_hashes`: "
        + "、".join(f"`{k}={v}`" for k, v in sorted(r0_hashes.items()))
    )
    live = context.get("live_verify") or {}
    if live.get("used_r1lab_bin"):
        checks_text = "、".join(
            f"{k}:{v}" for k, v in live.get("checks_by_batch", {}).items()
        )
        live_text = (
            f"启用（`r1lab_sha256={live.get('r1lab_sha256')}`；"
            f"5 批 checks 数：{checks_text}；全部 pass）"
        )
    else:
        live_text = "未启用（本次未现场调用 r1lab；离线哈希链/recomputed 校验仍强制）"
    lines.append(f"- `r1lab verify` 现场复验：{live_text}")
    lines.append(f"- `yuuka_commit`: `{summary_metrics['yuuka_commit']}`")
    lines.append(
        f"- 固定参数：`kv_format={params['kv_format']}`、`seed={params['seed']}`、"
        f"`max_new_tokens={params['max_new_tokens']}`、`share_prefix=false`、"
        f"`bootstrap reps={params['bootstrap_reps']}`（按 task_id 整簇重采样）"
    )
    lines.append(f"- 评估时间（UTC+8）：`{context.get('started_cst', '')}`")
    lines.append("- 说明：本报告由离线只读评估工具生成；不修改 `run-*` 或 `verify-*.json`，不读取或预测 C 留出集。")
    lines.append("")

    lines.append("## 1. 输入、独立验证与分母核对")
    lines.append("")
    batch_rows = []
    for gate in context.get("batch_gates", []):
        batch_rows.append([
            gate["name"],
            gate["status"],
            gate["verify_status"],
            gate["verify_check_count"],
            gate["verify_mismatch_count"],
        ])
    lines.append(_table(
        ["批次", "run status", "verify status", "verify checks", "mismatches"],
        batch_rows,
    ))
    lines.append("")
    sc = summary_metrics["r0_scoring_selfcheck"]
    lines.append(
        "- R0 冻结评分器自检：`verify_scoring_example.pass="
        f"{sc['verify_scoring_example']['pass']}`；"
        "`verify_behavior_scoring_examples.pass="
        f"{sc['verify_behavior_scoring_examples']['pass']}`"
        f"（examples_checked={sc['verify_behavior_scoring_examples'].get('examples_checked')}）"
    )
    lines.append("")
    denom_rows = [
        ["任务数", denom["tasks"]],
        ["样本数", denom["cases"]],
        ["语义计数", f"RETRACT={denom['kind_counts']['RETRACT']}, EVICT={denom['kind_counts']['EVICT']}, BEHAVIOR={denom['kind_counts']['BEHAVIOR']}"],
        ["组记录", denom["group_rows"]],
        ["配对行", denom["paired_rows"]],
        ["状态行", denom["state_rows"]],
        ["logits 文件", denom["logit_files"]],
        ["probe 样本", denom["probe_cases"]],
        ["generate 样本", denom["generate_cases"]],
        ["生成组记录", denom["generated_group_rows"]],
    ]
    lines.append(_table(["分母项目", "实测值"], denom_rows))
    lines.append("")

    # Probe results.
    lines.append("## 2. Probe 复核结果（9 例）与 R0 BF16 对照")
    lines.append("")
    probe_rows = [r for r in scored_paired if r.get("scoring_kind") == "probe"]
    probe_rows.sort(key=lambda r: (r.get("source_batch", ""), str(r["case_id"])))
    table_rows = []
    for r in probe_rows:
        cid = r["case_id"]
        r0 = baseline_cases.get(cid, {}).get("paired", {})
        table_rows.append([
            cid, r["source_batch"], r["kind"], r["delta"], r["d"], r["position"],
            _fmt(r["kl_B"]), _fmt(r["kl_C"]), _fmt(r["kl_D"]),
            _fmt(r["G"]), _fmt(r["interaction"]),
            _fmt(r["kl_D_to_add"]), _fmt(r["kl_A_to_add"]),
            f"{r['top1_B']}/{r['top1_C']}/{r['top1_D']}",
            r["negative_clamps"],
            _fmt(r0.get("G")), _fmt(r0.get("interaction")),
        ])
    lines.append(_table(
        [
            "case_id", "批次", "语义", "delta", "d", "position",
            "kl_B", "kl_C", "kl_D", "G", "I", "kl_D→add", "kl_A→add",
            "top1(B/C/D)", "clamps", "R0-G", "R0-I",
        ],
        table_rows,
    ))
    lines.append("")
    lines.append(
        "- 四组定义：`A` 为精确重算参考（`kl_A=0`），`B` 仅 KV 偏差，`C` 仅循环状态偏差，`D` 联合复用；"
        "`G=E_D-E_C`，`I=E_D-E_B-E_C+E_A`。"
    )
    lines.append("- 不设 `±τKL` 分类或显著性阈值；上表保留原始连续值、正负计数与实际 `A` 基准状态。")
    lines.append(
        "- `kl_D→add`、`kl_A→add` 分别展示已有加性 KL 指标 `kl_D_to_add`、`kl_A_to_add`；"
        "`clamps` 仅如实输出 `r1lab` 记录的 `negative_clamps` 总计数，不推断具体指标列。"
    )
    lines.append("")

    # Behavior results.
    lines.append("## 3. Behavior 复核结果（6 例 / 3 对）")
    lines.append("")
    beh_groups = [r for r in scored_groups if r.get("scoring_kind") == "behavior"]
    beh_groups.sort(key=lambda r: (str(r["case_id"]), GROUPS.index(r["group"])))
    b_rows = []
    for r in beh_groups:
        cid = r["case_id"]
        r0g = baseline_cases.get(cid, {}).get("groups", {}).get(r["group"], {})
        b_rows.append([
            cid, r.get("direction", ""), r["group"],
            r["behavior_classification"], r.get("behavior_failure_reason", ""),
            int(bool(r["eos_hit"])), _text(r.get("text", "")),
            r0g.get("classification") if r0g.get("classification") is not None else "NA",
            _text(r0g.get("raw_text", "")),
        ])
    lines.append(_table(
        ["case_id", "direction", "组", "分类", "失败原因", "eos", "R1 输出原文", "R0 分类", "R0 输出原文"],
        b_rows,
    ))
    lines.append("")
    count_rows = []
    for group in GROUPS:
        g = behavior["groups"][group]
        count_rows.append([
            group, f"{g['obey_new']}/{g['denominator']}",
            f"{g['hit_old']}/{g['denominator']}",
            f"{g['other_error']}/{g['denominator']}",
            f"{g['eos_hit']}/{g['denominator']}",
            ", ".join(f"{k}:{v}" for k, v in g["failure_reason_counts"].items()) or "-",
        ])
    lines.append(_table(
        ["组", "obey_new", "hit_old", "other_error", "eos_hit", "失败原因计数"],
        count_rows,
    ))
    lines.append("")
    pair_rows = []
    for pair in behavior["pairs"]:
        row = [pair["pair_id"], pair["task_id"], pair["family"]]
        for group in GROUPS:
            pg = pair["by_group"][group]
            row.append(f"{int(pg['both_obey_new'])}/{int(pg['raw_text_equal'])}")
        pair_rows.append(row)
    lines.append(_table(
        ["pair_id", "task_id", "family", "A 双向/同文", "B 双向/同文", "C 双向/同文", "D 双向/同文"],
        pair_rows,
    ))
    lines.append("")
    lines.append("- 每对结果格式为 `双向均 obey_new / 两方向原文逐字相同`；分母为 3 对。")
    lines.append("")

    # C results.
    lines.append("## 4. C 复核结果（2 例）")
    lines.append("")
    c_rows = []
    for case in c_cases["cases"]:
        cid = case["case_id"]
        for group in GROUPS:
            g = case["by_group"][group]
            r0g = baseline_cases.get(cid, {}).get("groups", {}).get(group, {})
            c_rows.append([
                cid, case.get("kind", ""), case.get("task_id", ""), group,
                int(bool(g["c_gold_correct"])), int(bool(g["c_gold_format_failure"])),
                g.get("c_gold_format_reason", ""),
                "NA" if g["c_stale_hit"] is None else int(bool(g["c_stale_hit"])),
                int(bool(g["eos_hit"])), g.get("stop_reason", "") if "stop_reason" in g else "",
                _text(g.get("raw_text", "")),
                _fmt(r0g.get("correct")), _fmt(r0g.get("stale_hit")),
                _text(r0g.get("raw_text", "")),
            ])
    lines.append(_table(
        [
            "case_id", "语义", "task_id", "组", "gold正确", "格式失败", "格式原因",
            "stale命中", "eos", "stop", "R1 输出原文", "R0 gold", "R0 stale", "R0 输出原文",
        ],
        c_rows,
    ))
    lines.append("")
    cond = c_cases["conditional_on_A_correct"]
    keep_rows = []
    for group in GROUPS:
        g = cond["keep_gold_by_group"][group]
        keep_rows.append([
            group, f"{g['numerator']}/{g['denominator']}",
            _fmt(g["rate"]),
            f"{g['stale_hit_numerator']}/{g['stale_hit_denominator']}",
            _fmt(g["stale_hit_rate"]),
        ])
    lines.append(_table(
        ["组", "A 正确条件下 gold 保持 分子/分母", "保持率", "stale 命中分子/分母", "stale 命中率"],
        keep_rows,
    ))
    lines.append("")
    lines.append(
        f"- A 正确条件：{cond['a_correct_numerator']}/{cond['a_correct_denominator']} 例；"
        + c_cases["semantic_effect_estimate"]["reason"]
        + "。"
    )
    lines.append("")

    # Stratified summary.
    lines.append("## 5. 分层汇总（均值；完整原始计数见 `summary_metrics.json`）")
    lines.append("")
    strata_rows: List[List[Any]] = []

    def add_stratum_row(s: Mapping[str, Any]) -> None:
        boot = s["bootstrap_ci"]
        if boot["estimable"]:
            ci = f"{_fmt(boot['metrics']['G']['low'], 4)}–{_fmt(boot['metrics']['G']['high'], 4)}"
        else:
            ci = "NA（单任务不可估）"
        strata_rows.append([
            s["scope"], s["key"], s["n_cases"], s["n_tasks"],
            _fmt(_metric_mean(s, "kl_B")), _fmt(_metric_mean(s, "kl_C")),
            _fmt(_metric_mean(s, "kl_D")), _fmt(_metric_mean(s, "G")),
            _fmt(_metric_mean(s, "interaction")),
            _fmt(_metric_mean(s, "M_KV")), _fmt(_metric_mean(s, "M_S")),
            _fmt(_metric_mean(s, "kl_D_to_add")), _fmt(_metric_mean(s, "kl_A_to_add")),
            f"{s['g_sign_counts']['positive']}/{s['g_sign_counts']['negative']}/{s['g_sign_counts']['zero']}",
            s["negative_clamps"]["sum"], ci,
        ])

    add_stratum_row(strata["all"])
    for scope_name in ("source_batch", "kind", "delta", "d", "position", "family", "direction"):
        for s in strata["scopes"][scope_name]:
            add_stratum_row(s)
    lines.append(_table(
        [
            "scope", "key", "例", "任务", "kl_B", "kl_C", "kl_D", "G", "I",
            "M_KV", "M_S", "kl_D→add", "kl_A→add", "G(+/-/0)", "clamps", "G 95% CI",
        ],
        strata_rows,
    ))
    lines.append("")
    lines.append(
        f"- 配对 95% CI 采用按 `task_id` 整簇重采样（seed={params['seed']}，"
        f"reps={params['bootstrap_reps']}，百分位 2.5%/97.5%）；单任务分层仅列配对差，CI 标记不可估。"
    )
    lines.append("")
    lines.append("### 5.1 完整答案错误率双通道效应（Behavior / C）")
    lines.append("")
    batch_strata = {s["key"]: s for s in strata["scopes"]["source_batch"]}
    rate_rows = []
    effect_rows = []

    def _err_ci(boot: Mapping[str, Any], metric: str) -> str:
        if not boot:
            return "NA"
        if not boot.get("estimable"):
            return "NA（单任务不可估）"
        m = boot["metrics"][metric]
        return f"{_fmt(m['low'], 4)}–{_fmt(m['high'], 4)}"

    for batch_key, label in (("run-behavior", "Behavior"), ("run-c", "C")):
        s = batch_strata.get(batch_key)
        if not s:
            continue
        ans = s["answers"]
        if not ans.get("scored_cases"):
            continue
        er = ans["error_rate_by_group"]
        rate_rows.append([
            label, f"{ans['scored_cases']} 例/{s['n_tasks']} 任务",
            *[
                f"{er[g]['numerator']}/{er[g]['denominator']}={_fmt(er[g]['rate'], 4)}"
                for g in GROUPS
            ],
        ])
        eff = ans["error_rate_effects"]
        boot = ans.get("error_rate_bootstrap_ci")
        note = "仅作描述，不推断机制" if batch_key == "run-c" else "小样本描述"
        effect_rows.append([
            label, f"{ans['scored_cases']} 例/{s['n_tasks']} 任务",
            _fmt(eff["M_KV"], 4), _err_ci(boot, "M_KV"),
            _fmt(eff["M_S"], 4), _err_ci(boot, "M_S"),
            _fmt(eff["interaction"], 4), _err_ci(boot, "interaction"),
            _fmt(eff["G"], 4), _err_ci(boot, "G"), note,
        ])
    lines.append(_table(
        ["批次", "例/任务", "A 错误率", "B 错误率", "C 错误率", "D 错误率"],
        rate_rows,
    ))
    lines.append("")
    lines.append(_table(
        [
            "批次", "例/任务", "M_KV", "95% CI", "M_S", "95% CI",
            "I", "95% CI", "G", "95% CI", "说明",
        ],
        effect_rows,
    ))
    lines.append("")
    lines.append(
        "- 错误率按各组 `1 - correct` 计算，沿用 `M_KV`、`M_S`、`I=interaction`、`G` 定义；"
        "95% CI 同样按 `task_id` 整簇重采样（seed=42，reps=10000）；"
        "Behavior 为小样本描述，C 仅 2 例/2 异质任务，仅作描述，不推断机制。"
    )
    lines.append("")

    # State heads.
    lines.append("## 6. 状态层头汇总与 R0 对照（仅作线索，不宣称因果）")
    lines.append("")
    lines.append(f"- 条件定义：{state_summary['condition_definition']}")
    head_mapping = (
        state_summary.get("head_mapping")
        or summary_metrics.get("head_mapping")
        or {}
    )
    if head_mapping:
        formula = head_mapping.get("formula", {})
        lines.append(
            f"- 头号映射：R1 `states.csv` 原始 `head` 为 yuuka GDN 头号，"
            f"R0 原始 `head` 为 HF 头号；`groups={head_mapping.get('groups')}`、"
            f"`rank={head_mapping.get('rank')}`、`repeat={head_mapping.get('repeat')}`；"
            f"HF→yuuka `{formula.get('hf_to_yuuka', '')}`，"
            f"yuuka→HF `{formula.get('yuuka_to_hf', '')}`。"
        )
        lines.append(f"- 映射出处：{head_mapping.get('source', '')}")
    pers = state_summary["persistence"]
    lines.append(
        f"- 条件数：{pers['n_conditions']}；总头数：{pers['total_heads']}；"
        f"曾入选头数：{pers['heads_selected_any']}；全部条件入选：{pers['heads_selected_all_conditions']}；"
        f"R1 ≥{pers.get('high_persistence_threshold_conditions')}/{pers['n_conditions']} "
        f"高持久头数：{pers.get('high_persistence_heads_count')}"
    )
    lines.append("")
    top_head_rows = [
        [
            h["layer"], h["head"], h.get("hf_head"),
            h["selected_conditions_count"],
            h["selected_conditions_total"], int(h["selected_in_all_conditions"]),
        ]
        for h in pers["top_persistent"][:10]
    ]
    lines.append(_table(
        ["layer", "yuuka_head", "hf_head", "入选条件次数", "总条件数", "全部条件入选"],
        top_head_rows,
    ))
    lines.append("")
    doc_rows = []
    for label in ("12,6", "24,1"):
        item = state_summary["doc_heads"][label]
        doc_rows.append([
            label, item.get("yuuka_head", item.get("head")), item.get("hf_head"),
            item["selected_conditions_count"],
            int(item["selected_any"]), int(item["selected_all_conditions"]),
            _text(", ".join(item["conditions"])) or "-",
        ])
    lines.append(_table(
        [
            "R0 文档头 (layer,hf_head)", "yuuka_head", "hf_head",
            "R1 入选次数", "R1 曾入选", "R1 全部条件入选", "条件列表",
        ],
        doc_rows,
    ))
    lines.append("")
    r0cmp = state_summary["r0_comparison"]
    if r0cmp.get("available"):
        guard = r0cmp.get("head_mapping_guard") or {}
        if guard:
            lines.append(
                f"- 映射一致性守卫（{guard.get('case_id')}，{guard.get('n_heads')} 头）："
                f"`corr_den` 裸编号={_fmt(guard.get('corr_den_raw'), 6)}，"
                f"映射后={_fmt(guard.get('corr_den_mapped'), 6)}；"
                f"`corr_rel` 裸编号={_fmt(guard.get('corr_rel_raw'), 6)}，"
                f"映射后={_fmt(guard.get('corr_rel_mapped'), 6)}；"
                f"阈值={_fmt(guard.get('threshold_den'))}，断言通过。"
            )
            lines.append("")
        lines.append(
            f"- 映射后 R1 高持久头定义：入选条件数 ≥ "
            f"{r0cmp.get('r1_high_persistence_threshold_conditions')}/"
            f"{pers['n_conditions']}；R1 高持久头数（分母）= "
            f"{r0cmp.get('r1_high_persistence_denominator')}；"
            f"R1 全条件头数 = {r0cmp.get('r1_all_conditions_heads_count')}。"
        )
        lines.append("")
        d0_all = r0cmp.get("d0_union_all") or {}
        d0_strict = r0cmp.get("d0_strict_high_rank") or {}
        d0_strict_beh = r0cmp.get("d0_strict_and_behavior") or {}
        lines.append(
            f"- R0 D0 双口径（映射对齐后）：`d0_union_all` 宽口径 = `d/h_heads.csv` 中至少出现一次"
            f"（{d0_all.get('size')} 头）；`d0_strict_high_rank` 严格高排名 = 对应语义 EVICT/RETRACT 下"
            f"`raw_intersection_count == decision.h.task_count`（{d0_strict.get('size')} 头）；"
            f"`d0_strict_and_behavior` = 严格口径 ∩ `behavior_union`（{d0_strict_beh.get('size')} 头）；"
            f"旧 `r0_d0_behavior_intersection` 为宽口径 ∩ `behavior_union`"
            f"（{r0cmp.get('r0_d0_behavior_intersection_size')} 头）。"
        )
        lines.append("")
        overlap_rows = []

        def _overlap_row(
            label: str, size: Any, union_ov: Mapping[str, Any],
            high_ov: Mapping[str, Any], all_ov: Mapping[str, Any],
        ) -> List[Any]:
            return [
                label,
                size,
                f"{union_ov['count']}/{union_ov.get('denominator', r0cmp.get('r1_union_size'))}",
                ", ".join(f"({a},{b})" for a, b in union_ov["heads"][:15]) or "-",
                f"{high_ov['count']}/{high_ov.get('denominator', r0cmp.get('r1_high_persistence_denominator'))}",
                ", ".join(f"({a},{b})" for a, b in high_ov["heads"][:15]) or "-",
                f"{all_ov['count']}/{all_ov.get('denominator', r0cmp.get('r1_all_conditions_heads_count'))}",
                ", ".join(f"({a},{b})" for a, b in all_ov["heads"][:15]) or "-",
            ]

        overlap_rows.append(_overlap_row(
            "R0 Behavior 并集",
            r0cmp.get("r0_behavior_union_size", "NA"),
            r0cmp["r1_union_overlap_r0_behavior_union"],
            r0cmp["r1_high_persistence_overlap_r0_behavior_union"],
            r0cmp["r1_all_conditions_overlap_r0_behavior_union"],
        ))
        for block in (d0_all, d0_strict, d0_strict_beh):
            overlap_rows.append(_overlap_row(
                block.get("label", "NA"), block.get("size", "NA"),
                block["r1_union_overlap"], block["r1_high_persistence_overlap"],
                block["r1_all_conditions_overlap"],
            ))
        overlap_rows.append(_overlap_row(
            "R0 D0 宽口径∩Behavior（旧交集）",
            r0cmp.get("r0_d0_behavior_intersection_size", "NA"),
            r0cmp["r1_union_overlap_r0_d0_behavior_intersection"],
            r0cmp["r1_high_persistence_overlap_r0_d0_behavior_intersection"],
            r0cmp["r1_all_conditions_overlap_r0_d0_behavior_intersection"],
        ))
        lines.append(_table(
            [
                "R0 集合（映射对齐后）", "R0 大小",
                "R1 入选并集重合", "重合头 HF（前15）",
                "R1 ≥10/13 高持久头命中", "高持久命中头 HF（前15）",
                "R1 全条件头命中", "全条件头 HF（前15）",
            ],
            overlap_rows,
        ))
        lines.append("")
        raw = r0cmp.get("unmapped_raw_reference")
        if raw:
            raw_rows = []
            for label, key in (
                ("R0 Behavior 并集", "r0_behavior_union"),
                ("R0 D0 宽口径并集", "r0_d0_union"),
                ("R0 D0 宽口径∩Behavior", "r0_d0_behavior_intersection"),
            ):
                u = raw[f"r1_union_overlap_{key}"]
                h = raw[f"r1_high_persistence_overlap_{key}"]
                a = raw[f"r1_all_conditions_overlap_{key}"]
                raw_rows.append([
                    label,
                    f"{u['count']}/{u.get('denominator', 'NA')}",
                    f"{h['count']}/{h.get('denominator', 'NA')}",
                    f"{a['count']}/{a.get('denominator', 'NA')}",
                ])
            lines.append(_table(
                ["R0 集合（未映射裸编号，仅参考）", "并集重合", "≥10/13 高持久头命中", "全条件头命中"],
                raw_rows,
            ))
            lines.append("")
            lines.append("- 上表为未映射裸编号对照参考，主结论与正文均使用映射对齐后的 `hf_head` 结果。")
            lines.append("")
    lines.append("- 状态层头排名只用于后续干预线索；不能据排名断言某个头导致回答错误，也未实现局部修复原型。")
    lines.append("")

    lines.append("## 7. 边界与说明")
    lines.append("")
    lines.append("- Probe 样本只测量首步分布与状态，不用首步 KL 推算完整答案错误；A 视为编辑后参考但 A 自身可能答错。")
    lines.append("- Behavior 与 C 的完整输出及评分逐组保留于 `scored_groups.jsonl`、`scored_paired.csv`。")
    lines.append("- C 两例属于不同任务且语义不同，只分别报告，不做语义效应差值估计。")
    lines.append("- 所有结果来自 R1 4B Q4_K_M 纯 Go CPU F16 KV；与 R0 4B BF16 的对照只并列展示，不把差异归因于单一因素。")
    lines.append("- 未读取、列举或预测 `c/holdout.jsonl` 或任何留出集。")
    lines.append("")
    return "\n".join(lines)
