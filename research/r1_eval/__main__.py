"""CLI entry point for the R1-1B offline evaluator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import evaluate
from .errors import EvalBlockedError, EvalError, EvalOutputExistsError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m r1_eval",
        description="R1-1B 离线只读评分、统计汇总与状态层头对照",
    )
    parser.add_argument("--run-root", required=True, type=Path, help="R1-1B 新运行目录")
    parser.add_argument(
        "--r0-run-root", required=True, type=Path, help="R0 冻结运行目录（只读）"
    )
    parser.add_argument("--out", required=True, type=Path, help="独立新输出目录（不得已存在）")
    parser.add_argument("--bootstrap-reps", type=int, default=10000, help="任务聚类 bootstrap 次数")
    parser.add_argument("--seed", type=int, default=42, help="bootstrap 随机种子")
    parser.add_argument("--r1lab-bin", required=True, type=Path, help="r1lab 可执行文件（正式评估必填，用于现场复验 5 批）")
    parser.add_argument("--model", required=True, type=Path, help="与 --r1lab-bin 配套的 4B 模型路径（正式评估必填）")
    args = parser.parse_args(argv)
    try:
        result = evaluate.run_evaluation(
            args.run_root,
            args.r0_run_root,
            args.out,
            bootstrap_reps=args.bootstrap_reps,
            seed=args.seed,
            r1lab_bin=args.r1lab_bin,
            model=args.model,
        )
    except EvalOutputExistsError as exc:
        print(f"r1-eval: {exc}", file=sys.stderr)
        return 3
    except EvalBlockedError as exc:
        print(f"r1-eval: {exc}", file=sys.stderr)
        return 5
    except EvalError as exc:
        print(f"r1-eval: {exc}", file=sys.stderr)
        return 4
    status = result["status"]
    manifest = result["manifest"]
    print(f"R1_EVAL_STATUS={status['status']}")
    print(f"R1_EVAL_OUT={result['out_dir']}")
    print(f"R1_EVAL_RUN_ID={manifest['run_id']}")
    print(f"R1_EVAL_ARTIFACTS={len(status['artifacts'])}")
    for name in sorted(status["artifacts"]):
        print(f"{status['artifacts'][name]}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
