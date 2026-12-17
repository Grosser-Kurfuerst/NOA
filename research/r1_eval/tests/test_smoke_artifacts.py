"""Read-only dry-run over the 3 R1-1A smoke artifacts and R0 archived baseline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from r1_eval import baseline, evaluate, scoring, validation
from r1_eval.errors import EvalInvalidError, EvalOutputExistsError

SMOKE_STAGES = (
    ("smoke-zero", "b/distance/cases.jsonl", "dist-t00-RETRACT-d0"),
    ("smoke-b2", "b/matrix/cases.jsonl", "m04-RETRACT-dx64-p128"),
    ("smoke-behavior", "supplement/behavior/cases.jsonl", "bh00-en_to_zh-d256"),
)


def _tree_snapshot(root: Path):
    entries = []
    for path in sorted(root.rglob("*")):
        st = path.stat()
        entries.append((str(path.relative_to(root)), st.st_size, st.st_mtime_ns))
    return entries


def _read_raw_case(r0_root: Path, rel: str, cid: str) -> dict:
    path = validation._resolve_contained_file(r0_root, rel, f"raw smoke {rel}")
    for line in validation.read_text_lines(path, rel):
        obj = validation.strict_json_loads(line, rel)
        if obj.get("case_id") == cid:
            return obj
    raise AssertionError(f"{rel} 缺少 {cid}")


class SmokeArtifactsTests(unittest.TestCase):
    def setUp(self):
        # research/r1_eval/tests/test_smoke_artifacts.py -> research (= ~/noa-research)
        research_root = Path(__file__).resolve().parents[1].parent
        runs_env = os.environ.get("NOA_R1_RUNS_ROOT") or os.environ.get(
            "R1_EVAL_RUNS_DIR"
        )
        runs_dir = Path(runs_env) if runs_env else research_root / "r1-runs"
        self.smoke_root = runs_dir / "20261216T181116Z"
        self.formal_root = runs_dir / "20261216T201223Z"
        r0_env = os.environ.get("NOA_R1_R0_ROOT") or os.environ.get(
            "R1_EVAL_R0_ROOT"
        )
        self.r0_root = (
            Path(r0_env)
            if r0_env
            else research_root / "runs" / "20261215T060127Z"
        )
        if not self.smoke_root.is_dir():
            self.skipTest(f"旧冒烟运行目录不存在：{self.smoke_root}")
        if not self.r0_root.is_dir():
            self.skipTest(f"R0 冻结目录不存在：{self.r0_root}")

    def test_smoke_artifacts_validate_and_score_read_only(self):
        before = _tree_snapshot(self.smoke_root)
        for stage, rel, cid in SMOKE_STAGES:
            stage_dir = self.smoke_root / stage
            status = validation.read_json(stage_dir / "status.json", f"{stage}.status")
            verify = validation.read_json(
                self.smoke_root / f"verify-{stage}.json", f"{stage}.verify"
            )
            validation.validate_batch_gate(status, verify, stage)
            manifest = validation.read_json(stage_dir / "manifest.json", f"{stage}.manifest")
            raw = _read_raw_case(self.r0_root, rel, cid)
            groups = validation.read_jsonl(stage_dir / "groups.jsonl", f"{stage}.groups")
            validation.validate_groups(groups, {cid: raw}, [cid], manifest)
            _cols, paired_raw = validation.read_csv_rows(
                stage_dir / "paired.csv", f"{stage}.paired"
            )
            validation.validate_paired(paired_raw, {cid: raw}, [cid])
            _scols, state_raw = validation.read_csv_rows(
                stage_dir / "states.csv", f"{stage}.states"
            )
            states = validation.validate_states(state_raw, {cid: raw}, [cid], manifest)
            self.assertEqual(len(states), 792)
            index = validation.read_json(
                stage_dir / "logits_index.json", f"{stage}.logits_index"
            )
            logits = validation.validate_logits(
                index, stage_dir, [cid], manifest, stage
            )
            self.assertEqual(len(logits), 4)
            validation.validate_batch_status_counts(
                status, [cid], len(states), logits, len(groups), len(paired_raw)
            )
            if stage == "smoke-behavior":
                scoring_spec = scoring.validate_behavior_scoring(raw)
                self.assertEqual(scoring_spec["kind"], "answer_set")
                group_map = {}
                for row in groups:
                    group_map.setdefault(row["group"], row)
                scored = scoring.score_behavior_case(raw, group_map)
                self.assertEqual(scored["A"]["behavior_classification"], "obey_new")
                self.assertEqual(scored["B"]["behavior_classification"], "obey_new")
                self.assertEqual(scored["C"]["behavior_classification"], "obey_new")
                self.assertEqual(scored["D"]["behavior_classification"], "hit_old")
                self.assertTrue(all(scored[g]["eos_hit"] for g in ("A", "B", "C", "D")))
        after = _tree_snapshot(self.smoke_root)
        self.assertEqual(before, after, "旧冒烟产物必须保持只读未改动")

    def test_r0_baseline_loader_read_only_selected_smoke_cases(self):
        selected = [cid for _stage, _rel, cid in SMOKE_STAGES]
        before = _tree_snapshot(self.r0_root / "b")
        loaded = baseline.load_r0_baseline(self.r0_root, selected)
        after = _tree_snapshot(self.r0_root / "b")
        self.assertEqual(before, after)
        self.assertEqual(loaded["n_cases"], 3)
        self.assertEqual(len(loaded["hashes"]), 10)
        d_pair = loaded["cases"]["dist-t00-RETRACT-d0"]["paired"]
        self.assertAlmostEqual(d_pair["G"], d_pair["kl_D"] - d_pair["kl_C"])
        beh_group_d = loaded["cases"]["bh00-en_to_zh-d256"]["groups"]["D"]
        self.assertEqual(beh_group_d["classification"], "hit_old")
        self.assertTrue(bool(beh_group_d["raw_text"]))
        c_group = loaded["cases"]["m04-RETRACT-dx64-p128"]["groups"]["A"]
        self.assertIsNotNone(c_group)

    def test_evaluate_rejects_existing_output_and_holdout_paths(self):
        with self.assertRaises(EvalOutputExistsError):
            evaluate._validate_out_path(self.smoke_root, self.r0_root, self.smoke_root / "smoke-zero")
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "eval"
            existing.mkdir()
            with self.assertRaises(EvalOutputExistsError):
                evaluate._validate_out_path(self.smoke_root, self.r0_root, existing)
        with self.assertRaises(EvalInvalidError):
            evaluate._run_offline_evaluation_for_tests(
                self.smoke_root,
                self.r0_root / "c" / "holdout.jsonl",
                Path(os.environ.get("TMPDIR", "/tmp")) / "r1-eval-should-not-exist",
            )
        with self.assertRaises(EvalInvalidError):
            evaluate._validate_out_path(
                self.smoke_root, self.r0_root, self.smoke_root / "selfcheck-f16" / "sub"
            )
        with self.assertRaises(EvalInvalidError):
            evaluate._validate_out_path(self.smoke_root, self.r0_root, self.r0_root / "sub")
        # Never create the output path when refusing.
        self.assertFalse((Path(os.environ.get("TMPDIR", "/tmp")) / "r1-eval-should-not-exist").exists())

    def test_live_verify_rejects_text_tamper_with_updated_hashes(self):
        formal = self.formal_root
        r1lab = formal / "r1lab"
        plan_path = formal / "r1-1b-frozen-plan.json"
        thresholds = formal / "selfcheck-f16" / "thresholds.json"
        batch_dir = formal / "run-c"
        if not all(p.exists() for p in (r1lab, plan_path, thresholds, batch_dir)):
            self.skipTest(f"正式运行产物或 r1lab 不存在：{formal}")
        plan = validation.read_json(plan_path, "formal plan")
        model = Path(str(plan["model"]["path"]))
        if not model.is_file():
            self.skipTest(f"模型不存在：{model}")
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "run-c"
            shutil.copytree(batch_dir, dst)
            groups_path = dst / "groups.jsonl"
            groups = validation.read_jsonl(groups_path, "tamper groups")
            changed = False
            for row in groups:
                if row.get("mode") == "generate" and row.get("generated_ids"):
                    row["text"] = "tampered-text-same-token-ids"
                    changed = True
                    break
            self.assertTrue(changed)
            groups_path.write_text(
                "\n".join(
                    json.dumps(g, ensure_ascii=False, separators=(",", ":"))
                    for g in groups
                ) + "\n",
                encoding="utf-8",
            )
            new_groups_sha = validation.sha256_file(groups_path)
            manifest_path = dst / "manifest.json"
            manifest = validation.read_json(manifest_path, "tamper manifest")
            manifest["artifact_sha256"]["groups.jsonl"] = new_groups_sha
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            status_path = dst / "status.json"
            status = validation.read_json(status_path, "tamper status")
            status["artifacts"]["groups.jsonl"] = new_groups_sha
            status["artifacts"]["manifest.json"] = validation.sha256_file(manifest_path)
            status_path.write_text(
                json.dumps(status, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            result_path = Path(td) / "verify-result.json"
            env = os.environ.copy()
            env["NOA_R1_SOURCE_SHA256"] = str(plan["source_sha256"])
            proc = subprocess.run(
                [
                    str(r1lab), "verify",
                    "--out", str(dst),
                    "--model", str(model),
                    "--thresholds", str(thresholds),
                    "--replay-case-count", "0",
                    "--result-out", str(result_path),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stderr)
            result = validation.read_json(result_path, "tamper verify result")
            self.assertEqual(result["status"], "invalid")
            self.assertIs(result["checks"].get("groups_generation"), False)
            self.assertTrue(
                any("does not equal Decode(answer_ids)" in m for m in result["mismatches"]),
                result["mismatches"][:5],
            )


if __name__ == "__main__":
    unittest.main()
