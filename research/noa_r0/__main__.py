"""NOA R0 命令行入口。

子命令：
    check     A 阶段验收（带 KV 自检、快照隔离、计时与预算）
    matrix    B 阶段矩阵实验（smoke / full）
    distance  B3 五档距离扫描与逐层逐头偏差
    traces    C 阶段真实轨迹（selfcheck / candidates / freeze / evaluate）
    repair    D 阶段修复候选筛选（D0 select）
    supplement 补充实验（位置对照 Position / 行为约束撤销 Behavior）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m noa_r0", description="NOA R0 预研实验入口")
    sub = ap.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="A4/A5：带 KV 自检、快照隔离、计时与机时预算")
    p_check.add_argument("--config", required=True, help="模型配置（如 configs/4b.yaml）")
    p_check.add_argument("--run", required=True, help="$RUN 运行目录")
    p_check.add_argument("--seed", type=int, default=42)

    p_matrix = sub.add_parser("matrix", help="B1 冒烟 / B2 正式矩阵")
    p_matrix.add_argument("--run", required=True, help="$RUN 运行目录")
    p_matrix.add_argument("--mode", choices=("smoke", "full"), required=True)
    p_matrix.add_argument("--seed", type=int, default=42)

    p_distance = sub.add_parser("distance", help="B3 五档距离扫描与层头统计")
    p_distance.add_argument("--run", required=True, help="$RUN 运行目录")
    p_distance.add_argument("--per-kind", type=int, default=10, help="每类语义的基础任务数")
    p_distance.add_argument(
        "--distances", type=int, nargs="+", default=[0, 64, 256, 1024, 4096]
    )
    p_distance.add_argument("--seed", type=int, default=42)

    p_traces = sub.add_parser("traces", help="C 阶段真实轨迹：预检、抽取、冻结、评分")
    traces_sub = p_traces.add_subparsers(dest="traces_action", required=True)
    p_sc = traces_sub.add_parser("selfcheck", help="真实模型交叉自检（B1 首步与完整生成路径对照）")
    p_sc.add_argument("--run", required=True, help="$RUN 运行目录")
    p_sc.add_argument("--seed", type=int, default=42)
    p_sc.add_argument("--max-new-tokens", type=int, default=32)

    p_cand = traces_sub.add_parser("candidates", help="C1：预检格式/长度并按哈希顺序抽取候选")
    p_cand.add_argument("--run", required=True, help="$RUN 运行目录")
    p_cand.add_argument("--input", required=True, help="固定版本 parquet 路径")
    p_cand.add_argument("--seed", type=int, default=42)
    p_cand.add_argument("--tasks", type=int, default=100, help="抽取的不同任务数量")

    p_freeze = traces_sub.add_parser("freeze", help="C2：校验标注、哈希并冻结探索/留出样本")
    p_freeze.add_argument("--run", required=True, help="$RUN 运行目录")
    p_freeze.add_argument("--labels", required=True, help="人工标注 labels.jsonl 路径")
    p_freeze.add_argument("--seed", type=int, default=42)

    p_eval = traces_sub.add_parser("evaluate", help="C3：在 explore 上运行四组生成并评分汇总")
    p_eval.add_argument("--run", required=True, help="$RUN 运行目录")
    p_eval.add_argument("--split", choices=("explore", "holdout"), default="explore")
    p_eval.add_argument("--max-new-tokens", type=int, default=32)

    p_repair = sub.add_parser("repair", help="D 阶段修复候选筛选与原型")
    repair_sub = p_repair.add_subparsers(dest="repair_action", required=True)
    p_sel = repair_sub.add_parser("select", help="D0：离线筛选窗口/层头候选并写出决策")
    p_sel.add_argument("--run", required=True, help="$RUN 运行目录")
    p_sel.add_argument("--seed", type=int, default=42)

    p_supp = sub.add_parser("supplement", help="补充实验（加性诊断后的位置/行为对照）")
    supp_sub = p_supp.add_subparsers(dest="supplement_action", required=True)
    p_pos = supp_sub.add_parser("position", help="补充实验一：旧事实距离与删除长度")
    p_pos.add_argument("--run", required=True, help="$RUN 运行目录")
    p_pos.add_argument("--seed", type=int, default=42)
    p_beh = supp_sub.add_parser("behavior", help="补充实验二：双向行为约束撤销")
    p_beh.add_argument("--run", required=True, help="$RUN 运行目录")
    p_beh.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.command == "check":
        from . import check

        return check.run_check(args.config, args.run, seed=args.seed)
    if args.command == "matrix":
        from . import measure

        if args.mode == "smoke":
            return measure.run_smoke(args.run, str(root), seed=args.seed)
        return measure.run_matrix_full(args.run, str(root), seed=args.seed)
    if args.command == "distance":
        from . import measure

        return measure.run_distance(
            args.run,
            str(root),
            per_kind=args.per_kind,
            distances=args.distances,
            seed=args.seed,
        )
    if args.command == "traces":
        from . import traces

        if args.traces_action == "selfcheck":
            from . import generate

            return generate.run_selfcheck(
                args.run, str(root), seed=args.seed, max_new_tokens=args.max_new_tokens
            )
        if args.traces_action == "candidates":
            return traces.run_candidates(
                args.run, str(root), input_path=args.input, seed=args.seed, tasks=args.tasks
            )
        if args.traces_action == "freeze":
            return traces.run_freeze(
                args.run, str(root), labels_path=args.labels, seed=args.seed
            )
        if args.traces_action == "evaluate":
            return traces.run_evaluate(
                args.run,
                str(root),
                split=args.split,
                max_new_tokens=args.max_new_tokens,
            )
        raise SystemExit(f"未知 traces 子命令：{args.traces_action}")
    if args.command == "repair":
        from . import repair

        if args.repair_action == "select":
            return repair.run_select(args.run, str(root), seed=args.seed)
        raise SystemExit(f"未知 repair 子命令：{args.repair_action}")
    if args.command == "supplement":
        from . import supplement

        if args.supplement_action == "position":
            return supplement.run_position(args.run, str(root), seed=args.seed)
        if args.supplement_action == "behavior":
            return supplement.run_behavior(args.run, str(root), seed=args.seed)
        raise SystemExit(f"未知 supplement 子命令：{args.supplement_action}")
    raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    sys.exit(main())
