"""Unit tests for stratified metrics, bootstrap and state-head summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from r1_eval import summary
from r1_eval.constants import TOP_HEADS
from r1_eval.errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")
METRICS = (
    "kl_A", "kl_B", "kl_C", "kl_D", "kv_increment", "rec_increment",
    "joint_increment", "M_KV", "M_S", "interaction", "G", "kl_D_to_add",
    "kl_A_to_add",
)


def _paired_row(
    cid: str,
    task_id: str,
    *,
    batch: str = "matrix",
    kind: str = "RETRACT",
    delta: int = 64,
    d: int = 896,
    position: str = "front",
    family: str = "tests",
    direction: str = "",
    g: float = 0.1,
    scored: bool = False,
    scoring_kind: str = "probe",
    correct: tuple = (0, 0, 0, 0),
    old_rule_hit: tuple = (0, 0, 0, 0),
) -> dict:
    row = {
        "case_id": cid,
        "task_id": task_id,
        "source_batch": batch,
        "kind": kind,
        "delta": delta,
        "d": d,
        "position": position,
        "family": family,
        "direction": direction,
        "scored": scored,
        "scoring_kind": scoring_kind,
        "kl_A": 0.0,
        "kl_B": 0.02,
        "kl_C": 0.03,
        "kl_D": 0.03 + g,
        "kv_increment": 0.02,
        "rec_increment": 0.03,
        "joint_increment": 0.03 + g,
        "M_KV": 0.01 + g / 2.0,
        "M_S": 0.015 + g / 2.0,
        "interaction": 0.03 + g - 0.02 - 0.03,
        "G": g,
        "kl_D_to_add": 0.001,
        "kl_A_to_add": 0.002,
        "top1_A": 0,
        "top1_B": 0,
        "top1_C": 1,
        "top1_D": 1,
        "negative_clamps": 0,
    }
    for i, grp in enumerate(GROUPS):
        row[f"correct_{grp}"] = (correct[i] if scored else None)
        row[f"old_rule_hit_{grp}"] = (old_rule_hit[i] if scored and scoring_kind == "behavior" else None)
    return row


class SummaryTests(unittest.TestCase):
    def test_bootstrap_determinism_and_single_task_na(self):
        rows = [
            _paired_row("a1", "t1", g=0.1),
            _paired_row("a2", "t1", g=0.3),
            _paired_row("b1", "t2", g=-0.2),
            _paired_row("b2", "t2", g=0.5),
        ]
        r1 = summary.task_cluster_bootstrap(rows, seed=42, reps=50)
        r2 = summary.task_cluster_bootstrap(rows, seed=42, reps=50)
        r3 = summary.task_cluster_bootstrap(rows, seed=7, reps=50)
        self.assertEqual(r1, r2)
        self.assertTrue(r1["estimable"])
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(r1["reps"], 50)
        self.assertIn("G", r1["metrics"])
        self.assertLessEqual(r1["metrics"]["G"]["low"], r1["metrics"]["G"]["high"])
        self.assertNotEqual(r1["metrics"]["G"], r3["metrics"]["G"])

        single = summary.task_cluster_bootstrap(rows[:2], seed=42, reps=50)
        self.assertFalse(single["estimable"])
        self.assertEqual(single["status"], "not_estimable_single_task")
        self.assertEqual(single["metrics"], {})
        self.assertIn("reason", single)

        stratum = summary.summarize_stratum(rows[:2], "task", "t1", seed=42, reps=50)
        self.assertEqual(stratum["n_tasks"], 1)
        self.assertFalse(stratum["bootstrap_ci"]["estimable"])
        self.assertEqual(stratum["bootstrap_ci"]["status"], "not_estimable_single_task")
        self.assertEqual(stratum["metrics"]["G"]["n"], 2)
        self.assertAlmostEqual(stratum["metrics"]["G"]["mean"], 0.2)
        self.assertEqual(stratum["g_sign_counts"]["positive"], 2)
        self.assertEqual(stratum["top1_mismatch"]["C"]["mismatch_numerator"], 2)
        self.assertEqual(stratum["answers"]["error_rate_effects"], None)
        self.assertEqual(stratum["answers"]["error_rate_bootstrap_ci"], None)
        self.assertEqual(stratum["negative_clamps"]["sum"], 0)

    def test_error_rate_dual_channel_effects(self):
        behavior_rows = []
        for i in range(1, 7):
            task = f"t{(i + 1) // 2}"
            wrong_b = i == 1
            wrong_d = i <= 4
            behavior_rows.append(_paired_row(
                f"b{i}", task, batch="behavior", kind="BEHAVIOR",
                delta=128, d=256, position="behavior", family="language",
                direction="en_to_zh", scored=True, scoring_kind="behavior",
                correct=(1, 0 if wrong_b else 1, 1, 0 if wrong_d else 1),
                old_rule_hit=(0, 0, 0, 0),
            ))
        s = summary.summarize_stratum(
            behavior_rows, "source_batch", "run-behavior", seed=42, reps=50
        )
        er = s["answers"]["error_rate_by_group"]
        self.assertEqual([er[g]["numerator"] for g in GROUPS], [0, 1, 0, 4])
        self.assertEqual([er[g]["denominator"] for g in GROUPS], [6, 6, 6, 6])
        eff = s["answers"]["error_rate_effects"]
        self.assertAlmostEqual(eff["interaction"], 0.5)
        self.assertAlmostEqual(eff["G"], 2 / 3)
        self.assertAlmostEqual(eff["M_KV"], 5 / 12)
        self.assertAlmostEqual(eff["M_S"], 0.25)
        boot = s["answers"]["error_rate_bootstrap_ci"]
        self.assertTrue(boot["estimable"])
        self.assertEqual(boot["status"], "ok")
        self.assertEqual((boot["seed"], boot["reps"]), (42, 50))
        for metric in ("M_KV", "M_S", "interaction", "G"):
            self.assertIn(metric, boot["metrics"])
            self.assertLessEqual(
                boot["metrics"][metric]["low"], boot["metrics"][metric]["high"]
            )
        single = summary.summarize_stratum(
            behavior_rows[:2], "source_batch", "single", seed=42, reps=50
        )["answers"]["error_rate_bootstrap_ci"]
        self.assertEqual(single["status"], "not_estimable_single_task")

        c_rows = [
            _paired_row(
                "c1", "ct1", batch="c", kind="RETRACT", scored=True,
                correct=(1, 0, 0, 0),
            ),
            _paired_row(
                "c2", "ct2", batch="c", kind="EVICT", scored=True,
                correct=(1, 1, 1, 1),
            ),
        ]
        c_eff = summary.summarize_stratum(
            c_rows, "source_batch", "run-c", seed=42, reps=50
        )["answers"]["error_rate_effects"]
        self.assertAlmostEqual(c_eff["interaction"], -0.5)
        self.assertAlmostEqual(c_eff["G"], 0.0)
        self.assertAlmostEqual(c_eff["M_KV"], 0.25)
        self.assertAlmostEqual(c_eff["M_S"], 0.25)

    def test_strata_scopes_raw_counts_and_answers(self):
        rows = [
            _paired_row(
                "c1", "t1", batch="behavior", kind="BEHAVIOR", delta=128, d=256,
                position="behavior", family="language", direction="en_to_zh",
                g=0.2, scored=True, scoring_kind="behavior",
                correct=(1, 1, 1, 0), old_rule_hit=(0, 0, 0, 1),
            ),
            _paired_row(
                "c2", "t2", batch="behavior", kind="BEHAVIOR", delta=128, d=256,
                position="behavior", family="language", direction="zh_to_en",
                g=-0.1, scored=True, scoring_kind="behavior",
                correct=(1, 0, 1, 1), old_rule_hit=(0, 1, 0, 0),
            ),
            _paired_row("c3", "t1", batch="matrix", g=0.0, scored=False),
        ]
        built = summary.build_strata(rows, seed=42, reps=20)
        self.assertIsNone(built["classification_threshold"])
        self.assertEqual(built["all"]["n_cases"], 3)
        self.assertEqual(built["all"]["n_tasks"], 2)
        self.assertEqual(built["all"]["answers"]["scored_cases"], 2)
        self.assertEqual(built["all"]["answers"]["a_correct_numerator"], 2)
        self.assertEqual(built["all"]["answers"]["keep_on_A_correct"]["B"]["numerator"], 1)
        self.assertEqual(built["all"]["answers"]["keep_on_A_correct"]["B"]["denominator"], 2)
        self.assertEqual(built["all"]["answers"]["keep_on_A_correct"]["D"]["numerator"], 1)
        self.assertEqual(built["all"]["behavior_old_rule_hits"]["D"]["numerator"], 1)
        self.assertAlmostEqual(
            built["all"]["behavior_old_rule_hits"]["D"]["extra_old_rule"], 0.5
        )
        scopes = built["scopes"]
        self.assertEqual(
            sorted(scopes), ["d", "delta", "direction", "family", "kind", "position", "source_batch"]
        )
        kind_map = {x["key"]: x for x in scopes["kind"]}
        self.assertEqual(kind_map["RETRACT"]["n_cases"], 1)
        self.assertFalse(kind_map["RETRACT"]["bootstrap_ci"]["estimable"])
        self.assertEqual(kind_map["BEHAVIOR"]["n_cases"], 2)
        self.assertEqual(kind_map["BEHAVIOR"]["metrics"]["kl_A"]["n"], 2)
        self.assertEqual(kind_map["BEHAVIOR"]["negative_clamps"]["n"], 2)
        self.assertEqual(kind_map["BEHAVIOR"]["answers"]["scored_cases"], 2)
        direction_map = {x["key"]: x for x in scopes["direction"]}
        self.assertIn("(none)", direction_map)
        self.assertEqual(direction_map["(none)"]["n_cases"], 1)

    def test_gdn_head_mapping_bijection_points_and_errors(self):
        meta = summary.head_mapping_metadata()
        self.assertEqual((meta["groups"], meta["rank"], meta["repeat"]), (16, 32, 2))
        self.assertIn("hf_to_yuuka", meta["formula"])
        self.assertIn("yuuka_to_hf", meta["formula"])
        mapped = {summary.hf_to_yuuka_head(h) for h in range(32)}
        self.assertEqual(mapped, set(range(32)))
        for h in range(32):
            self.assertEqual(summary.yuuka_to_hf_head(summary.hf_to_yuuka_head(h)), h)
            self.assertEqual(summary.hf_to_yuuka_head(summary.yuuka_to_hf_head(h)), h)
        for hf, yk in ((6, 3), (1, 16), (2, 1), (3, 17)):
            self.assertEqual(summary.hf_to_yuuka_head(hf), yk)
            self.assertEqual(summary.yuuka_to_hf_head(yk), hf)
        self.assertEqual((12, summary.hf_to_yuuka_head(6)), (12, 3))
        self.assertEqual((24, summary.hf_to_yuuka_head(1)), (24, 16))
        self.assertEqual((22, summary.hf_to_yuuka_head(2)), (22, 1))
        self.assertEqual((20, summary.yuuka_to_hf_head(17)), (20, 3))
        for kwargs in (
            {"groups": 0},
            {"groups": -1},
            {"groups": True},
            {"groups": 16.0},
            {"groups": 16, "rank": 0},
            {"groups": 16, "rank": -32},
            {"groups": 16, "rank": 30},
            {"groups": 16, "rank": "32"},
        ):
            with self.assertRaises(EvalInvalidError):
                summary.hf_to_yuuka_head(0, **kwargs)
            with self.assertRaises(EvalInvalidError):
                summary.yuuka_to_hf_head(0, **kwargs)
        for bad in (-1, 32, 1.0, True):
            with self.assertRaises(EvalInvalidError):
                summary.hf_to_yuuka_head(bad)
            with self.assertRaises(EvalInvalidError):
                summary.yuuka_to_hf_head(bad)
        good = summary.validate_gdn_head_config(
            {"SSMGroupCount": 16, "SSMTimeStepRank": 32}
        )
        self.assertEqual((good["groups"], good["rank"], good["repeat"]), (16, 32, 2))
        for bad_cfg in (
            None,
            {},
            {"SSMGroupCount": 8, "SSMTimeStepRank": 32},
            {"SSMGroupCount": 16, "SSMTimeStepRank": 64},
            {"SSMGroupCount": True, "SSMTimeStepRank": 32},
        ):
            with self.assertRaises(EvalInvalidError):
                summary.validate_gdn_head_config(bad_cfg)

    def test_head_mapping_guard_and_failure(self):
        case_id = "dist-t00-RETRACT-d1024"
        r1_rows = []
        r0_states = {}
        r0_identity = {}
        for layer in range(24):
            for head in range(32):
                den = 1.0 + head / 100.0 + layer / 10000.0
                rel = 0.5 + (layer * 32 + head) / 100000.0
                r1_rows.append({
                    "case_id": case_id, "channel": "gdn", "layer": layer,
                    "head": head, "num": rel * den, "den": den, "rel": rel,
                })
                r0_states[(layer, summary.yuuka_to_hf_head(head))] = {
                    "den": den, "rel": rel,
                }
                r0_identity[(layer, head)] = {"den": den, "rel": rel}
        guard = summary.compute_head_mapping_guard(r1_rows, r0_states)
        self.assertEqual(guard["n_heads"], 768)
        self.assertGreater(guard["corr_den_mapped"], 0.99)
        self.assertGreater(guard["corr_den_mapped"], guard["corr_den_raw"])
        self.assertEqual(guard["corr_den"], guard["corr_den_mapped"])
        self.assertEqual(guard["corr_rel"], guard["corr_rel_mapped"])
        self.assertTrue(guard["passed"])
        with self.assertRaises(EvalInvalidError):
            summary.compute_head_mapping_guard(r1_rows, r0_identity)
        bad = dict(r0_states)
        bad.pop(next(iter(bad)))
        with self.assertRaises(EvalInvalidError):
            summary.compute_head_mapping_guard(r1_rows, bad)

    def test_state_heads_persistence_and_r0_comparison(self):
        layers = list(range(23)) + [24]
        guard_cid = "dist-t00-RETRACT-d1024"

        def states_for(cid: str, task_id: str, base: float):
            rows = []
            for layer in layers:
                for head in range(32):
                    rel = base + (layer * 32 + head) / 100000.0
                    den = 1.0 + head / 100.0
                    if (layer, head) in ((12, 3), (24, 16)):
                        rel += 100.0
                    rows.append({
                        "case_id": cid,
                        "task_id": task_id,
                        "channel": "gdn",
                        "layer": layer,
                        "head": head,
                        "num": rel * den,
                        "den": den,
                        "rel": rel,
                    })
            return rows

        target_states = states_for(guard_cid, "t00", 0.5)
        states = (
            states_for("c1", "t1", 0.5)
            + states_for("c2", "t2", 0.4)
            + target_states
        )
        paired = [
            {
                "case_id": "c1", "task_id": "t1", "source_batch": "matrix",
                "kind": "RETRACT", "family": "tests", "direction": "",
                "d": 896,
            },
            {
                "case_id": "c2", "task_id": "t2", "source_batch": "position",
                "kind": "RETRACT", "family": "tests", "direction": "",
                "d": 896,
            },
            {
                "case_id": guard_cid, "task_id": "t00", "source_batch": "distance",
                "kind": "RETRACT", "family": "tests", "direction": "",
                "d": 896,
            },
        ]
        r0_distance_states = {
            (row["layer"], summary.yuuka_to_hf_head(row["head"])): {
                "den": row["den"], "rel": row["rel"],
            }
            for row in target_states
        }
        r0_sets = {
            "behavior_union": {(12, 6), (1, 1), (24, 1)},
            "d0_union": {(12, 6), (2, 2)},
            "d0_union_all": {(12, 6), (2, 2)},
            "d0_strict_high_rank": {(12, 6)},
            "d0_strict_and_behavior": {(12, 6)},
            "intersection": {(12, 6)},
            "distance_states": r0_distance_states,
            "distance_stats": {"case_id": guard_cid, "n_heads": 768},
            "hashes": {"d/h_heads.csv": "abc"},
            "behavior_stats": {"union_size": 3},
            "d0_stats": {"n_heads": 2},
        }
        head_rows, summ = summary.summarize_state_heads(states, paired, r0_sets)
        self.assertEqual(summ["persistence"]["n_conditions"], 1)
        self.assertEqual(summ["persistence"]["top_heads_per_condition"], TOP_HEADS)
        self.assertEqual(len(summ["persistence"]["all_conditions_heads"]), TOP_HEADS)
        self.assertEqual(len(head_rows), 768)
        self.assertEqual(summ["head_mapping"]["groups"], 16)
        self.assertEqual(summ["head_mapping"]["rank"], 32)
        self.assertEqual(summ["head_mapping"]["repeat"], 2)
        by_head = {(r["layer"], r["head"]): r for r in head_rows}
        self.assertEqual(by_head[(12, 3)]["hf_head"], 6)
        self.assertEqual(by_head[(12, 3)]["is_doc_head_12_6"], 1)
        self.assertEqual(by_head[(12, 6)]["is_doc_head_12_6"], 0)
        self.assertEqual(by_head[(24, 16)]["hf_head"], 1)
        self.assertEqual(by_head[(24, 16)]["is_doc_head_24_1"], 1)
        top = [r for r in head_rows if r["selected_top5"] == 1]
        self.assertEqual(len(top), 39)
        top_keys = {(r["layer"], r["head"]) for r in top}
        self.assertIn((12, 3), top_keys)
        self.assertIn((24, 16), top_keys)
        doc = summ["doc_heads"]
        self.assertEqual(doc["12,6"]["yuuka_head"], 3)
        self.assertEqual(doc["12,6"]["hf_head"], 6)
        self.assertTrue(doc["12,6"]["selected_all_conditions"])
        self.assertEqual(doc["24,1"]["yuuka_head"], 16)
        self.assertEqual(doc["24,1"]["hf_head"], 1)
        self.assertTrue(doc["24,1"]["selected_all_conditions"])
        cmp = summ["r0_comparison"]
        self.assertTrue(cmp["available"])
        self.assertEqual(cmp["r1_union_overlap_r0_behavior_union"]["count"], 2)
        self.assertEqual(cmp["r1_union_overlap_r0_d0_union"]["count"], 1)
        self.assertEqual(
            cmp["r1_union_overlap_r0_d0_behavior_intersection"]["heads"],
            [[12, 6]],
        )
        self.assertEqual(cmp["r0_d0_behavior_intersection_size"], 1)
        self.assertEqual(cmp["d0_union_all"]["size"], 2)
        self.assertEqual(cmp["d0_strict_high_rank"]["size"], 1)
        self.assertEqual(cmp["d0_strict_and_behavior"]["size"], 1)
        self.assertEqual(cmp["r1_high_persistence_denominator"], 0)
        self.assertIn("unmapped_raw_reference", cmp)
        guard = cmp["head_mapping_guard"]
        self.assertGreater(guard["corr_den_mapped"], 0.99)
        self.assertGreater(guard["corr_den_mapped"], guard["corr_den_raw"])
        self.assertTrue(guard["passed"])

    def test_r0_head_sets_loader_read_only_and_holdout_safe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "d").mkdir()
            (root / "supplement" / "behavior").mkdir(parents=True)
            h_heads_bytes = (
                "kind,layer,head,raw_intersection_count\n"
                "EVICT,12,6,10\nRETRACT,4,5,10\nEVICT,9,9,3\n"
            ).encode("utf-8")
            (root / "d" / "h_heads.csv").write_bytes(h_heads_bytes)
            h_sha = hashlib.sha256(h_heads_bytes).hexdigest()
            decision = {"artifacts": {"h_heads.csv": h_sha}, "h": {"task_count": 10}}
            decision_bytes = json.dumps(decision).encode("utf-8")
            (root / "d" / "decision.json").write_bytes(decision_bytes)
            (root / "d" / "status.json").write_text(json.dumps({
                "artifacts": {
                    "h_heads.csv": h_sha,
                    "decision.json": hashlib.sha256(decision_bytes).hexdigest(),
                }
            }), encoding="utf-8")
            cases = [
                {"case_id": "b1", "split": "explore", "task_id": "bh00", "family": "language", "direction": "en_to_zh", "d": 256},
                {"case_id": "b2", "split": "explore", "task_id": "bh01", "family": "language", "direction": "zh_to_en", "d": 256},
            ]
            (root / "supplement" / "behavior" / "cases.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8"
            )
            with (root / "supplement" / "behavior" / "states.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["case_id", "channel", "layer", "head", "rel"])
                w.writeheader()
                for cid in ("b1", "b2"):
                    for layer, head in ((12, 6), (4, 5), (1, 1)):
                        w.writerow({
                            "case_id": cid, "channel": "gdn", "layer": layer,
                            "head": head,
                            "rel": 0.9 if (layer, head) == (12, 6) else 0.1,
                        })
            (root / "b" / "distance").mkdir(parents=True)
            with (root / "b" / "distance" / "states.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["case_id", "task_id", "kind", "distance", "channel", "layer", "head", "num", "den", "rel"],
                )
                w.writeheader()
                for layer in range(24):
                    for head in range(32):
                        rel = 0.1 + (layer * 32 + head) / 100000.0
                        w.writerow({
                            "case_id": "dist-t00-RETRACT-d1024", "task_id": "t00",
                            "kind": "RETRACT", "distance": 1024, "channel": "gdn",
                            "layer": layer, "head": head,
                            "num": rel, "den": 1.0, "rel": rel,
                        })
            loaded = summary.load_r0_head_sets(root)
            self.assertEqual(loaded["d0_union"], {(12, 6), (4, 5), (9, 9)})
            self.assertEqual(loaded["d0_union_all"], {(12, 6), (4, 5), (9, 9)})
            self.assertEqual(loaded["d0_strict_high_rank"], {(12, 6), (4, 5)})
            self.assertEqual(loaded["d0_strict_and_behavior"], {(12, 6), (4, 5)})
            self.assertEqual(loaded["behavior_union"], {(12, 6), (4, 5), (1, 1)})
            self.assertEqual(loaded["intersection"], {(12, 6), (4, 5)})
            self.assertEqual(len(loaded["distance_states"]), 768)
            self.assertIn("d/h_heads.csv", loaded["hashes"])
            self.assertIn("d/decision.json", loaded["hashes"])
            self.assertIn("d/status.json", loaded["hashes"])
            self.assertIn("b/distance/states.csv", loaded["hashes"])
            holdout = root / "c" / "holdout.jsonl"
            holdout.parent.mkdir()
            holdout.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(EvalInvalidError):
                summary.load_r0_head_sets(root / "c" / "holdout.jsonl" / "..")


if __name__ == "__main__":
    unittest.main()
