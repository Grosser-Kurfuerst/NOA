"""NOA R0 命令行入口。

子命令：
    check     A 阶段验收（带 KV 自检、快照隔离、计时与预算）
    matrix    B 阶段矩阵实验（smoke / full）
    distance  B3 五档距离扫描与逐层逐头偏差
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
    raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    sys.exit(main())
