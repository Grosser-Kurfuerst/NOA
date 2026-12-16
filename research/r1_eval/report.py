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
    lines.append(f"- `NOA_R1_SOURCE_SHA256`: `{summary_metrics['source_sha256']}`")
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

    # State heads.
    lines.append("## 6. 状态层头汇总与 R0 对照（仅作线索，不宣称因果）")
    lines.append("")
    lines.append(f"- 条件定义：{state_summary['condition_definition']}")
    pers = state_summary["persistence"]
    lines.append(
        f"- 条件数：{pers['n_conditions']}；总头数：{pers['total_heads']}；"
        f"曾入选头数：{pers['heads_selected_any']}；全部条件入选：{pers['heads_selected_all_conditions']}"
    )
    lines.append("")
    top_head_rows = [
        [
            h["layer"], h["head"], h["selected_conditions_count"],
            h["selected_conditions_total"], int(h["selected_in_all_conditions"]),
        ]
        for h in pers["top_persistent"][:10]
    ]
    lines.append(_table(
        ["layer", "head", "入选条件次数", "总条件数", "全部条件入选"],
        top_head_rows,
    ))
    lines.append("")
    doc_rows = []
    for label in ("12,6", "24,1"):
        item = state_summary["doc_heads"][label]
        doc_rows.append([
            label, item["selected_conditions_count"],
            int(item["selected_any"]), int(item["selected_all_conditions"]),
            ", ".join(item["conditions"]) or "-",
        ])
    lines.append(_table(
        ["R0 文档头 (layer,head)", "R1 入选次数", "R1 曾入选", "R1 全部条件入选", "条件列表"],
        doc_rows,
    ))
    lines.append("")
    r0cmp = state_summary["r0_comparison"]
    if r0cmp.get("available"):
        overlap_rows = []
        for label, key in (
            ("R0 Behavior 并集", "r0_behavior_union"),
            ("R0 D0 并集", "r0_d0_union"),
            ("R0 D0∩Behavior", "r0_d0_behavior_intersection"),
        ):
            union_ov = r0cmp[f"r1_union_overlap_{key}"]
            all_ov = r0cmp[f"r1_all_conditions_overlap_{key}"]
            overlap_rows.append([
                label,
                r0cmp.get(f"{key}_size", "NA"),
                union_ov["count"], ", ".join(f"({a},{b})" for a, b in union_ov["heads"][:15]) or "-",
                all_ov["count"], ", ".join(f"({a},{b})" for a, b in all_ov["heads"][:15]) or "-",
            ])
        lines.append(_table(
            ["R0 集合", "R0 大小", "与 R1 入选并集重合", "重合头（前15）", "与 R1 全条件头重合", "重合头（前15）"],
            overlap_rows,
        ))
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
