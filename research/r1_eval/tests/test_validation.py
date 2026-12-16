"""Unit tests for input, holdout, gate and denominator validation."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from r1_eval import validation
from r1_eval.constants import BATCH_SPECS, EXPECTED_CASE_IDS, EXPECTED_YUUKA_COMMIT
from r1_eval.errors import EvalInvalidError

GROUP_ORDER = ("A", "B", "C", "D")


def _minimal_raw_rows():
    rows = {}
    tasks = {
        "m04-RETRACT-dx64-p128": ("t04", "RETRACT", 64, 896, "front"),
        "m04-RETRACT-dx256-p128": ("t04", "RETRACT", 256, 896, "front"),
        "m04-RETRACT-dx1024-p128": ("t04", "RETRACT", 1024, 896, "front"),
        "dist-t00-RETRACT-d0": ("t00", "RETRACT", 256, 0, "mid"),
        "dist-t00-RETRACT-d64": ("t00", "RETRACT", 256, 64, "mid"),
        "dist-t00-RETRACT-d1024": ("t00", "RETRACT", 256, 1024, "mid"),
        "dist-t00-EVICT-d64": ("t00", "EVICT", 256, 64, "mid"),
        "pos-t19-p128-long_near": ("t19", "RETRACT", 1024, 896, "front"),
        "pos-t19-p128-long_far": ("t19", "RETRACT", 1024, 896, "front"),
        "bh00-en_to_zh-d256": ("bh00", "BEHAVIOR", 128, 256, "behavior"),
        "bh00-zh_to_en-d256": ("bh00", "BEHAVIOR", 128, 256, "behavior"),
        "bh06-bare_to_json-d256": ("bh06", "BEHAVIOR", 128, 256, "behavior"),
        "bh06-json_to_bare-d256": ("bh06", "BEHAVIOR", 128, 256, "behavior"),
        "bh08-number_to_kv-d256": ("bh08", "BEHAVIOR", 128, 256, "behavior"),
        "bh08-kv_to_number-d256": ("bh08", "BEHAVIOR", 128, 256, "behavior"),
        "c-b7dbcd97f43c8734": ("Nicoretti__crc-153", "RETRACT", 450, 1667, "front"),
        "c-285531f1a59bcb6d": ("asottile__pyupgrade-146", "EVICT", 131, 1797, "front"),
    }
    for cid in EXPECTED_CASE_IDS:
        task_id, kind, delta, d, pos = tasks[cid]
        rows[cid] = {
            "case_id": cid,
            "task_id": task_id,
            "kind": kind,
            "delta": delta,
            "d": d,
            "position": pos,
            "split": "explore",
        }
    return rows


def _make_source_files(root: Path, raw_rows):
    source_hashes = {}
    for batch in BATCH_SPECS:
        rel = str(batch["source"])
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(raw_rows[cid], ensure_ascii=False, separators=(",", ":"))
            for cid in batch["case_ids"]
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        source_hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return source_hashes


def _make_plan(run_id: str, source_hashes):
    return {
        "run_id": run_id,
        "source_sha256": "a" * 64,
        "yuuka_commit": EXPECTED_YUUKA_COMMIT,
        "kv_format": "f16",
        "share_prefix": False,
        "seed": 42,
        "max_new_tokens": 32,
        "total_budget_seconds": 36000,
        "mode": "auto",
        "state_stats": True,
        "batches": [
            {
                "name": b["name"],
                "source": b["source"],
                "mode": b["mode"],
                "case_ids": list(b["case_ids"]),
            }
            for b in BATCH_SPECS
        ],
        "case_ids": list(EXPECTED_CASE_IDS),
        "sources": [
            {"path": rel, "sha256": sha}
            for rel, sha in source_hashes.items()
        ],
        "_source_sha_map": source_hashes,
    }


def _minimal_dataset(raw_rows):
    groups = []
    for cid, raw in raw_rows.items():
        mode = validation.expected_mode(raw)
        for g in GROUP_ORDER:
            groups.append({
                "case_id": cid,
                "group": g,
                "mode": mode,
                "generated": mode == "generate",
            })
    paired = [{"case_id": cid} for cid in raw_rows]
    states = [
        {"case_id": cid}
        for cid in raw_rows
        for _ in range(792)
    ]
    logits = [
        {"case_id": cid, "group": g}
        for cid in raw_rows
        for g in GROUP_ORDER
    ]
    return groups, paired, states, logits


class ValidationTests(unittest.TestCase):
    def test_load_raw_cases_and_holdout_rejection(self):
        raw_rows = _minimal_raw_rows()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "r0"
            root.mkdir()
            hashes = _make_source_files(root, raw_rows)
            run_root = Path(td) / "20261216T201223Z"
            run_root.mkdir()
            plan = _make_plan(run_root.name, hashes)
            loaded = validation.load_raw_cases(root, plan)
            self.assertEqual(list(loaded["rows"]), list(EXPECTED_CASE_IDS))
            self.assertEqual(loaded["source_hashes"], hashes)

            # Holdout path is rejected lexically before opening the file.
            holdout = root / "c" / "holdout.jsonl"
            holdout.parent.mkdir(parents=True, exist_ok=True)
            holdout.write_text("not-json\n", encoding="utf-8")
            with self.assertRaises(EvalInvalidError) as ctx:
                validation.reject_holdout_path(Path("x/c/holdout.jsonl"), "test")
            self.assertIn("holdout", str(ctx.exception).lower())
            bad_plan = dict(plan)
            bad_plan["_source_sha_map"] = dict(plan["_source_sha_map"])
            bad_plan["_source_sha_map"]["c/explore.jsonl"] = "b" * 64
            with self.assertRaises(EvalInvalidError):
                validation.load_raw_cases(root, bad_plan)

            # Plan containing holdout as a source is rejected as well.
            bad_plan2 = json.loads(json.dumps({
                k: v for k, v in plan.items() if k != "_source_sha_map"
            }))
            bad_plan2["sources"][0]["path"] = "c/holdout.jsonl"
            plan_path = run_root / "r1-1b-frozen-plan.json"
            plan_path.write_text(json.dumps(bad_plan2), encoding="utf-8")
            with self.assertRaises(EvalInvalidError) as ctx2:
                validation.load_frozen_plan(run_root)
            self.assertIn("holdout", str(ctx2.exception).lower())

    def test_batch_gate_rejects_failures(self):
        status = {"status": "pass", "failures": []}
        verify = {"status": "pass", "mismatches": [], "checks": {"a": True, "b": True}}
        gate = validation.validate_batch_gate(status, verify, "run-matrix")
        self.assertEqual(gate["verify_check_count"], 2)

        for bad_status in (
            {"status": "blocked", "failures": []},
            {"status": "pass", "failures": ["x"]},
        ):
            with self.assertRaises(EvalInvalidError):
                validation.validate_batch_gate(bad_status, verify, "run-matrix")
        for bad_verify in (
            {"status": "invalid", "mismatches": [], "checks": {"a": True}},
            {"status": "pass", "mismatches": ["kl"], "checks": {"a": True}},
            {"status": "pass", "mismatches": [], "checks": {"a": False}},
        ):
            with self.assertRaises(EvalInvalidError):
                validation.validate_batch_gate(status, bad_verify, "run-matrix")

    def test_union_denominators_missing_and_duplicate_rejected(self):
        raw_rows = _minimal_raw_rows()
        groups, paired, states, logits = _minimal_dataset(raw_rows)
        counts = validation.validate_union_counts(raw_rows, groups, paired, states, logits)
        self.assertEqual(counts["cases"], 17)
        self.assertEqual(counts["tasks"], 8)
        self.assertEqual(counts["kind_counts"], {"RETRACT": 9, "EVICT": 2, "BEHAVIOR": 6})
        self.assertEqual(counts["state_rows"], 13464)
        self.assertEqual(counts["logit_files"], 68)
        self.assertEqual(counts["generated_group_rows"], 32)

        # Missing cases/states/groups/paired/logits.
        raw_missing = dict(raw_rows)
        raw_missing.pop(EXPECTED_CASE_IDS[0])
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_missing, groups, paired, states, logits)
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups[:-1], paired, states, logits)
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups, paired[:-1], states, logits)
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups, paired, states[:-1], logits)
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups, paired, states, logits[:-1])

        # Duplicate keys with the expected total length.
        dup_paired = list(paired[:-1]) + [dict(paired[0])]
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups, dup_paired, states, logits)
        dup_groups = list(groups)
        dup_groups[-1] = dict(dup_groups[0])
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, dup_groups, paired, states, logits)
        dup_logits = list(logits)
        dup_logits[-1] = dict(dup_logits[0])
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_rows, groups, paired, states, dup_logits)

        # Wrong task denominator.
        raw_tasks = {k: dict(v) for k, v in raw_rows.items()}
        for cid in raw_tasks:
            if raw_tasks[cid]["task_id"] == "t04":
                raw_tasks[cid]["task_id"] = "bh00"
        with self.assertRaises(EvalInvalidError):
            validation.validate_union_counts(raw_tasks, groups, paired, states, logits)


if __name__ == "__main__":
    unittest.main()
