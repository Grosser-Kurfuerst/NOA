"""R0 补充实验一（Position）单元/异常/统计正确性测试。"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from noa_r0 import cases as Bc
from noa_r0 import measure as Bm
from noa_r0 import supplement as Sp
from noa_r0 import util as U
from tests import fixtures


def _selection_rows(tau: float = 0.001):
    """构造满足预设角色的 11 组×3 档 B2 RETRACT 配对行。"""
    rows = []
    for group in Sp.PAIR_GROUPS:
        role = group["role"]
        task, p_len = group["task_id"], group["p_len"]
        if role == "reversal":
            gs = {64: -0.01, 256: -0.005, 1024: 0.01}
        elif role == "counterexample":
            gs = {64: 0.01, 256: -0.005, 1024: -0.01}
        else:
            gs = {64: 0.01, 256: 0.02, 1024: 0.03}
        for delta in (64, 256, 1024):
            g = gs[delta]
            kl_c = 0.02
            rows.append(
                {
                    "task_id": task,
                    "case_id": f"m{int(task[1:]):02d}-RETRACT-dx{delta}-p{p_len}",
                    "kind": "RETRACT",
                    "delta": delta,
                    "d": 1024 - p_len,
                    "position": Bc.POSITION_BY_P[p_len],
                    "kl_A": 0.0,
                    "kl_B": 0.03,
                    "kl_C": kl_c,
                    "kl_D": kl_c + g,
                }
            )
    return rows


def _fake_g(pair_index: int, cell: str) -> float:
    patterns = {
        0: {
            "short_near": 0.01,
            "short_far": -0.02,
            "long_near": 0.005,
            "long_far": 0.02,
            "long_original_start": -0.03,
        },
        1: {
            "short_near": 0.0,
            "short_far": 0.0005,
            "long_near": -0.0005,
            "long_far": 0.002,
            "long_original_start": 0.0001,
        },
        2: {
            "short_near": -0.004,
            "short_far": 0.004,
            "long_near": -0.006,
            "long_far": 0.001,
            "long_original_start": 0.005,
        },
    }
    if pair_index in patterns:
        return patterns[pair_index][cell]
    # 其余组保持略超/未超参考的确定性模式
    sign = 1.0 if (pair_index % 2 == 0) else -1.0
    base = {"short_near": 0.003, "short_far": 0.004, "long_near": 0.002,
            "long_far": 0.005, "long_original_start": 0.006}[cell]
    return sign * base


def _fake_outcome(json_case, g: float):
    start = len(json_case["prefix_ids"]) + len(json_case["suffix_ids"])
    kl_c = 0.02 + 0.001 * (int(json_case["task_id"][1:]) % 3)
    kl_d = kl_c + g
    kl = {"A": 0.0, "B": 0.03, "C": kl_c, "D": kl_d}
    return {
        "kl": kl,
        "top1": {"A": 0, "B": 0, "C": 0, "D": 0},
        "preferred": {"A": 7, "B": 7, "C": 7, "D": 7},
        "restore_s": {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.1},
        "probe_s": {"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2},
        "question_starts": {gname: start for gname in Bm.GROUPS},
        "logits": {},
    }


def _paired_with_extra(json_case, outcome):
    diag = {
        "kl_D_to_add": 0.001 + abs(outcome["kl"]["D"] - outcome["kl"]["C"]) * 0.01,
        "kl_A_to_add": 0.004 + abs(outcome["kl"]["D"] - outcome["kl"]["C"]) * 0.02,
        "kv_restore_delta": outcome["kl"]["D"] - outcome["kl"]["C"],
    }
    extra = dict(diag)
    extra.update(
        {
            "pair_id": json_case["pair_id"],
            "cell": json_case["cell"],
            "dist": json_case["dist"],
            "fact_start": json_case["fact_start"],
            "fact_end": json_case["fact_end"],
            "source_case_id": json_case.get("source_case_id"),
            "group_role": json_case["source"]["pair_role"],
        }
    )
    return Bm.make_paired_row(json_case, outcome, extra=extra)


def _build_fake_rows(cases_json, g_fn=_fake_g):
    group_rows = []
    paired_rows = []
    pair_idx = {g["pair_id"]: i for i, g in enumerate(Sp.PAIR_GROUPS)}
    for json_case in cases_json:
        g = g_fn(pair_idx[json_case["pair_id"]], json_case["cell"])
        outcome = _fake_outcome(json_case, g)
        group_rows.extend(Bm.make_group_rows(json_case, outcome))
        paired_rows.append(_paired_with_extra(json_case, outcome))
    return group_rows, paired_rows


def _metrics_paired_rows(g_fn=_fake_g, tau: float = 0.001):
    rows = []
    pair_idx = {g["pair_id"]: i for i, g in enumerate(Sp.PAIR_GROUPS)}
    for group in Sp.PAIR_GROUPS:
        for cell in Sp.CELL_ORDER:
            g = float(g_fn(pair_idx[group["pair_id"]], cell))
            row = {
                "task_id": group["task_id"],
                "case_id": f"{group['pair_id']}-{cell}",
                "pair_id": group["pair_id"],
                "cell": cell,
                "role": group["role"],
                "kl_A": 0.0,
                "kl_B": 0.03,
                "kl_C": 0.02,
                "kl_D": 0.02 + g,
                "kl_D_to_add": 0.001 + abs(g) * 0.01,
                "kl_A_to_add": 0.004 + abs(g) * 0.02,
                "kv_restore_delta": g,
                "source_case_id": (
                    f"m{int(group['task_id'][1:]):02d}-RETRACT-dx1024-p{group['p_len']}"
                    if cell == Sp.ENDPOINT_CELL
                    else None
                ),
            }
            rows.append(row)
    return rows


class TestPositionDesign(unittest.TestCase):
    def test_constants_and_selection_plan(self):
        self.assertEqual(Sp.EXPECTED_TASKS, 9)
        self.assertEqual(Sp.EXPECTED_PAIRS, 11)
        self.assertEqual(Sp.EXPECTED_CASES, 55)
        self.assertEqual(Sp.EXPECTED_GROUP_RECORDS, 220)
        self.assertEqual(len(Sp.PAIR_GROUPS), 11)
        self.assertEqual(len({g["task_id"] for g in Sp.PAIR_GROUPS}), 9)
        self.assertEqual(len({g["pair_id"] for g in Sp.PAIR_GROUPS}), 11)
        roles = [g["role"] for g in Sp.PAIR_GROUPS]
        self.assertEqual(roles.count("reversal"), 6)
        self.assertEqual(roles.count("counterexample"), 2)
        self.assertEqual(roles.count("control"), 3)
        expected = {
            ("t04", 128), ("t07", 128), ("t10", 128), ("t13", 128),
            ("t16", 128), ("t19", 128), ("t04", 896), ("t13", 512),
            ("t01", 128), ("t00", 128), ("t02", 128),
        }
        self.assertEqual({(g["task_id"], g["p_len"]) for g in Sp.PAIR_GROUPS}, expected)
        self.assertEqual(Sp.ORTHOGONAL_CELLS, ("short_near", "short_far", "long_near", "long_far"))
        self.assertEqual(Sp.ENDPOINT_CELL, "long_original_start")
        self.assertEqual(len(Sp.CELL_ORDER), 5)
        self.assertEqual(Sp.CELL_SPECS["short_near"]["delta"], 256)
        self.assertEqual(Sp.CELL_SPECS["short_near"]["dist"], 32)
        self.assertEqual(Sp.CELL_SPECS["long_far"]["delta"], 1024)
        self.assertEqual(Sp.CELL_SPECS["long_far"]["dist"], 192)
        self.assertFalse(Sp.CELL_SPECS[Sp.ENDPOINT_CELL]["orthogonal"])

    def test_selection_validation_roles_and_errors(self):
        rows = _selection_rows()
        out = Sp.validate_selection_groups(rows, 0.001)
        self.assertEqual(len(out["groups"]), 11)
        self.assertEqual(out["distinct_tasks"], ["t00", "t01", "t02", "t04", "t07", "t10", "t13", "t16", "t19"])
        by_id = {g["pair_id"]: g for g in out["groups"]}
        self.assertEqual(by_id["pos-t04-p128"]["role"], "reversal")
        self.assertEqual(by_id["pos-t04-p128"]["b2_G_classes"]["64"], "worsen")
        self.assertEqual(by_id["pos-t13-p512"]["role"], "counterexample")
        self.assertEqual(by_id["pos-t01-p128"]["role"], "control")

        bad = copy.deepcopy(rows)
        # 反转组三档全正 -> 不满足反转
        for r in bad:
            if r["task_id"] == "t04" and r["d"] == 896:
                r["kl_D"] = r["kl_C"] + 0.01
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

        bad = copy.deepcopy(rows)
        for r in bad:
            if r["task_id"] == "t04" and r["d"] == 128:
                r["kl_D"] = r["kl_C"] - 0.01
                break
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

        bad = copy.deepcopy(rows)
        for r in bad:
            if r["task_id"] == "t00" and r["delta"] == 64:
                r["kl_D"] = r["kl_C"] - 0.02
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

        bad = [r for r in rows if not (r["task_id"] == "t07" and r["delta"] == 1024)]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

        bad = copy.deepcopy(rows) + [copy.deepcopy(rows[0])]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

        bad = copy.deepcopy(rows)
        bad[0]["kl_D"] = float("nan")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_selection_groups(bad, 0.001)

    def test_g_class_boundaries_and_signs(self):
        tau = 0.25
        self.assertEqual(Sp.g_class(0.2500000001, tau), "improve")
        self.assertEqual(Sp.g_class(0.25, tau), "neutral")
        self.assertEqual(Sp.g_class(-0.25, tau), "neutral")
        self.assertEqual(Sp.g_class(-0.2500000001, tau), "worsen")
        self.assertEqual(Sp.sign_label(0.0), "zero")
        self.assertEqual(Sp.sign_label(1e-9), "positive")
        self.assertEqual(Sp.sign_label(-1e-9), "negative")
        self.assertEqual(Sp._g_value({"kl_D": 0.4, "kl_C": 0.1, "kv_restore_delta": 0.3}), 0.3)
        self.assertAlmostEqual(Sp._g_value({"kl_D": 0.4, "kl_C": 0.1}), 0.3)


class TestPositionCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.b2 = [Bc.to_json_ready(c) for c in Bc.matrix_cases(cls.tok, seed=42)]
        cls.cases = Sp.build_position_cases(cls.tok, cls.b2, seed=42)
        cls.json_cases = [Sp.to_position_json_ready(c) for c in cls.cases]
        cls.by_id = {c["case_id"]: c for c in cls.json_cases}
        cls.b2_by_id = {c["case_id"]: c for c in cls.b2}

    def test_failed_gates_keep_frozen_inputs_and_record_status(self):
        for stage, expected, error in (
            ("smoke", "invalid", Sp.SupplementInvalidError),
            ("budget", "blocked", Sp.SupplementBlockedError),
        ):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                out = run / "supplement" / "position"
                (run / "report.md").write_text("history\n")
                U.write_jsonl(run / "b/matrix/cases.jsonl", self.b2)
                pre = {"config_path": "unused", "manifest": {"seed": 42}}
                smoke = {"pass": stage != "smoke", "cases": [{"elapsed_s": 1.0}],
                         "short_case_seconds": 1.0, "long_case_seconds": 2.0,
                         "estimated_full_seconds": 88.0}
                budget = {"fits_budget": False, "remaining_hours": 0, "estimated_full_hours": 1}
                with (
                    patch.multiple(Bm, preflight_a=Mock(return_value=pre), validate_b2=Mock(),
                                   validate_b1=Mock(return_value={"tau_kl": 0.001}),
                                   _read_csv_dicts=Mock(return_value=_selection_rows())),
                    patch.object(Sp.ModelConfig, "load"),
                    patch.multiple(Sp.R, load=Mock(return_value=(None, self.tok)),
                                   describe=Mock(), rope_spec=Mock()),
                    patch.object(Sp, "build_position_manifest", return_value={"seed": 42}),
                    patch.object(Sp, "run_position_smoke", return_value=smoke),
                    patch.object(Sp, "_read_position_budget", return_value=budget) as check_budget,
                    patch.object(Sp, "_execute_position_case") as measure,
                    self.assertRaises(error),
                ):
                    Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT))
                measure.assert_not_called()
                self.assertEqual(check_budget.called, stage == "budget")
                status = U.read_json(out / "status.json")
                self.assertEqual(status["stage"], stage)
                self.assertEqual(status["status"], expected)
                self.assertEqual(status["measurement_status"], expected)
                self.assertEqual(status["report_status"], "not_started")
                self.assertTrue(status["failures"])
                self.assertEqual(status["smoke"], smoke)
                if stage == "budget":
                    self.assertEqual(status["budget"], budget)
                self.assertEqual((run / "report.md").read_text(), "history\n")
                before = {p.name: U.sha256_file(p) for p in out.iterdir()}
                self.assertEqual(set(before), {"cases.jsonl", "manifest.json", "status.json"})
                with self.assertRaisesRegex(Sp.SupplementError, "拒绝覆盖"):
                    Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT))
                self.assertEqual(before, {p.name: U.sha256_file(p) for p in out.iterdir()})

    def test_real_tokenizer_55_cases_boundaries(self):
        self.assertEqual(len(self.json_cases), 55)
        info = Sp.validate_position_cases_structure(self.json_cases)
        self.assertEqual(info["n_cases"], 55)
        self.assertEqual(info["n_pairs"], 11)
        self.assertEqual(info["n_tasks"], 9)
        self.assertTrue(all(v == 11 for v in info["cells"].values()))
        endpoint_dists = []
        for group in Sp.PAIR_GROUPS:
            pair_id = group["pair_id"]
            p_len = group["p_len"]
            task_id = group["task_id"]
            ref = self.b2_by_id[f"m{int(task_id[1:]):02d}-RETRACT-dx1024-p{p_len}"]
            f_len = None
            for cell in Sp.CELL_ORDER:
                c = self.by_id[f"{pair_id}-{cell}"]
                self.assertEqual(c["task_id"], task_id)
                self.assertEqual(c["kind"], "RETRACT")
                self.assertEqual(c["split"], "explore")
                self.assertEqual(c["prefix_ids"], ref["prefix_ids"])
                self.assertEqual(c["suffix_ids"], ref["suffix_ids"])
                self.assertEqual(c["query_ids"], ref["query_ids"])
                self.assertEqual(c["gold"], ref["gold"])
                self.assertEqual(c["stale"], ref["stale"])
                self.assertEqual(len(c["prefix_ids"]) + len(c["suffix_ids"]), 1024)
                self.assertEqual(c["d"], len(c["suffix_ids"]))
                self.assertEqual(c["delta"], Sp.CELL_SPECS[cell]["delta"])
                self.assertEqual(len(c["removed_ids"]), c["delta"])
                fact_len = c["fact_end"] - c["fact_start"]
                if f_len is None:
                    f_len = fact_len
                self.assertEqual(fact_len, f_len)
                f_ids = ref["removed_ids"][:fact_len]
                self.assertEqual(c["removed_ids"][c["fact_start"]:c["fact_end"]], f_ids)
                positions = Sp._find_subsequence(c["removed_ids"], f_ids)
                self.assertEqual(positions, [c["fact_start"]])
                self.assertEqual(c["dist"], c["delta"] - c["fact_end"])
                if cell == Sp.ENDPOINT_CELL:
                    src = f"m{int(task_id[1:]):02d}-RETRACT-dx1024-p{p_len}"
                    self.assertEqual(c["source_case_id"], src)
                    self.assertEqual(c["removed_ids"], self.b2_by_id[src]["removed_ids"])
                    self.assertEqual(c["fact_start"], 0)
                    self.assertEqual(c["dist"], 1024 - f_len)
                    endpoint_dists.append((c["task_id"], c["dist"], c["source"]["family"]))
                    self.assertTrue(1003 <= c["dist"] <= 1008)
                else:
                    self.assertIsNone(c["source_case_id"])
                    self.assertEqual(c["dist"], Sp.CELL_SPECS[cell]["dist"])
                    self.assertEqual(c["fact_end"], c["delta"] - c["dist"])
                    self.assertEqual(c["fact_start"], c["delta"] - c["dist"] - f_len)
        self.assertTrue(endpoint_dists)
        tests_dists = [d for t, d, fam in endpoint_dists if fam == "tests"]
        self.assertTrue(tests_dists)
        self.assertTrue(all(1007 <= d <= 1008 for d in tests_dists))
        self.assertTrue(all(1003 <= d <= 1008 for _, d, _ in endpoint_dists))
        # 第五格文本/Token 与原 B2 四段一致
        for group in Sp.PAIR_GROUPS:
            c = self.by_id[f"{group['pair_id']}-{Sp.ENDPOINT_CELL}"]
            src = self.b2_by_id[c["source_case_id"]]
            for key in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
                self.assertEqual(c[key], src[key])

    def test_case_builder_errors_on_invalid_b2(self):
        # 重复 case_id
        bad = copy.deepcopy(self.b2)
        bad[1]["case_id"] = bad[0]["case_id"]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_position_cases(self.tok, bad, seed=42)
        # 缺少选中组三档
        bad = [c for c in copy.deepcopy(self.b2) if not (c["task_id"] == "t07" and c["kind"] == "RETRACT" and c["delta"] == 256)]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_position_cases(self.tok, bad, seed=42)
        # 第五格 removed_ids 被篡改
        bad = copy.deepcopy(self.b2)
        target = next(
            c for c in bad
            if c["case_id"] == "m04-RETRACT-dx1024-p128"
        )
        target["removed_ids"][-1] = int(target["removed_ids"][-1]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_position_cases(self.tok, bad, seed=42)
        # 同组三档 P/S/Q 不一致
        bad = copy.deepcopy(self.b2)
        target = next(c for c in bad if c["case_id"] == "m04-RETRACT-dx256-p128")
        target["suffix_ids"][0] = int(target["suffix_ids"][0]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_position_cases(self.tok, bad, seed=42)
        # gold/stale 异常
        bad = copy.deepcopy(self.b2)
        target = next(c for c in bad if c["case_id"] == "m04-RETRACT-dx256-p128")
        target["gold"] = "99999"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_position_cases(self.tok, bad, seed=42)

    def test_structure_validation_rejects_corruption(self):
        cases = self.json_cases
        # 缺一例
        bad = copy.deepcopy(cases[:-1])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_cases_structure(bad)
        # 重复 cell
        bad = copy.deepcopy(cases)
        bad[1]["cell"] = bad[0]["cell"]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_cases_structure(bad)
        # 第五格误入前四格 dist 口径
        bad = copy.deepcopy(cases)
        target = next(c for c in bad if c["cell"] == Sp.ENDPOINT_CELL)
        target["source_case_id"] = None
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_cases_structure(bad)
        # 同组 P 不同
        bad = copy.deepcopy(cases)
        target = next(c for c in bad if c["pair_id"] == "pos-t04-p128" and c["cell"] == "short_far")
        target["prefix_ids"][0] = int(target["prefix_ids"][0]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_cases_structure(bad)
        # 重复 Token 四元组
        bad = copy.deepcopy(cases)
        target = next(c for c in bad if c["pair_id"] == "pos-t04-p128" and c["cell"] == "short_far")
        target["removed_ids"] = list(bad[0]["removed_ids"])
        with self.assertRaises((Sp.SupplementInvalidError, ValueError)):
            Sp.validate_position_cases_structure(bad)


class TestPositionMetricsAndChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.b2 = [Bc.to_json_ready(c) for c in Bc.matrix_cases(cls.tok, seed=42)]
        cls.cases = Sp.build_position_cases(cls.tok, cls.b2, seed=42)
        cls.json_cases = [Sp.to_position_json_ready(c) for c in cls.cases]

    def test_measurement_validation_and_errors(self):
        group_rows, paired_rows = _build_fake_rows(self.json_cases)
        info = Sp.validate_position_measurements(self.json_cases, group_rows, paired_rows)
        self.assertEqual(info["n_cases"], 55)
        self.assertEqual(info["n_group_records"], 220)
        self.assertEqual(info["anomalies"], [])

        bad = copy.deepcopy(paired_rows)
        bad[0]["kl_D_to_add"] = -0.1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, group_rows, bad)

        bad_group = copy.deepcopy(group_rows)
        bad_group[0]["question_start_position"] += 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, bad_group, paired_rows)

        bad_group = copy.deepcopy(group_rows)
        bad_group[0]["kl"] += 0.01
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, bad_group, paired_rows)

        bad = copy.deepcopy(paired_rows)
        bad[0]["interaction"] += 0.01
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, group_rows, bad)

        bad = copy.deepcopy(paired_rows)
        bad[0]["kv_D"] = bad[0]["kl_D"]
        bad[0]["kl_D"] = float("inf")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, group_rows, bad)

        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_position_measurements(self.json_cases, group_rows[:-1], paired_rows)

    def test_metrics_effects_and_reversal_counts(self):
        rows = _metrics_paired_rows()
        summary = Sp.build_position_metrics(rows, 0.001)
        rev = summary["reversal"]
        self.assertEqual(rev["groups_both_directions_first4"], 2)
        self.assertEqual(rev["groups_both_directions_all5"], 2)
        self.assertEqual(rev["opposite_cell_pairs_first4"], 5)
        self.assertEqual(rev["opposite_cell_pairs_all5"], 10)
        self.assertEqual(rev["pairs_with_both_directions_first4"], ["pos-t04-p128", "pos-t10-p128"])
        pair0 = next(p for p in summary["pairs"] if p["pair_id"] == "pos-t04-p128")
        self.assertAlmostEqual(pair0["effects_raw"]["far_minus_near_delta256"], -0.03, places=12)
        self.assertAlmostEqual(pair0["effects_raw"]["far_minus_near_delta1024"], 0.015, places=12)
        self.assertAlmostEqual(pair0["effects_raw"]["long_minus_short_dist32"], -0.005, places=12)
        self.assertAlmostEqual(pair0["effects_raw"]["long_minus_short_dist192"], 0.04, places=12)
        self.assertAlmostEqual(pair0["effects_raw"]["interaction_did"], 0.045, places=12)
        self.assertEqual(pair0["effects"]["far_minus_near_delta256"]["direction"], "negative")
        self.assertEqual(pair0["effects"]["interaction_did"]["direction"], "positive")
        self.assertEqual(pair0["g_classes"]["short_near"], "improve")
        self.assertEqual(pair0["g_classes"]["short_far"], "worsen")

        pair1 = next(p for p in summary["pairs"] if p["pair_id"] == "pos-t07-p128")
        self.assertFalse(pair1["pair_reversal_4"])
        self.assertFalse(pair1["pair_reversal_5"])
        self.assertEqual(pair1["g_classes"]["short_far"], "neutral")
        self.assertEqual(pair1["g_classes"]["long_far"], "improve")

        scopes = {(r["scope"], r["key"]): r for r in summary["metrics_rows"]}
        self.assertEqual(scopes[("all", "all")]["n_cases"], 55)
        self.assertEqual(scopes[("all", "all")]["n_tasks"], 9)
        self.assertEqual(scopes[("all", "all")]["n_pairs"], 11)
        self.assertEqual(scopes[("orthogonal", "first_four_cells")]["n_cases"], 44)
        self.assertEqual(scopes[("endpoint", Sp.ENDPOINT_CELL)]["n_cases"], 11)
        self.assertEqual(scopes[("cell", "short_near")]["n_cases"], 11)
        pair_row = scopes[("pair", "pos-t04-p128")]
        self.assertEqual(pair_row["n_cases"], 5)
        self.assertEqual(pair_row["n_pairs"], 1)
        self.assertEqual(pair_row["pair_reversal_4"], 1)
        self.assertEqual(pair_row["endpoint_source_case_id"], "m04-RETRACT-dx1024-p128")
        task_t04 = scopes[("task", "t04")]
        self.assertEqual(task_t04["n_cases"], 10)
        self.assertEqual(task_t04["n_pairs"], 2)
        self.assertEqual(task_t04["roles"], "counterexample;reversal")
        self.assertEqual(task_t04["p_lens"], "128,896")
        # 逐任务合并后的 G 统计与中位数校验
        vals = [r["kv_restore_delta"] for r in rows if r["task_id"] == "t04"]
        self.assertAlmostEqual(task_t04["G_median"], statistics.median(vals), places=12)
        self.assertAlmostEqual(task_t04["G_mean"], sum(vals) / len(vals), places=12)
        self.assertEqual(
            scopes[("all", "all")]["G_gt_tau"] + scopes[("all", "all")]["G_lt_neg_tau"]
            + scopes[("all", "all")]["G_neutral"],
            55,
        )

    def test_endpoint_excluded_from_orthogonal_stats(self):
        def g_mod(pair_index, cell):
            if pair_index == 0 and cell == Sp.ENDPOINT_CELL:
                return -10.0
            return _fake_g(pair_index, cell)

        base = Sp.build_position_metrics(_metrics_paired_rows(), 0.001)
        mod = Sp.build_position_metrics(_metrics_paired_rows(g_mod), 0.001)
        base_orth = next(r for r in base["metrics_rows"] if r["scope"] == "orthogonal")
        mod_orth = next(r for r in mod["metrics_rows"] if r["scope"] == "orthogonal")
        for key in (
            "G_median", "G_mean", "G_gt_tau", "G_lt_neg_tau", "G_neutral",
            "groups_both_dir_4", "opposite_pairs_4",
        ):
            self.assertEqual(base_orth[key], mod_orth[key])
        base_p = next(p for p in base["pairs"] if p["pair_id"] == "pos-t04-p128")
        mod_p = next(p for p in mod["pairs"] if p["pair_id"] == "pos-t04-p128")
        self.assertEqual(base_p["effects_raw"], mod_p["effects_raw"])
        self.assertTrue(base_p["pair_reversal_4"])
        self.assertTrue(mod_p["pair_reversal_5"])
        self.assertNotEqual(base_p["g_values"][Sp.ENDPOINT_CELL], mod_p["g_values"][Sp.ENDPOINT_CELL])

    def test_endpoint_consistency_checks(self):
        tau = 0.001
        pos = {
            "case_id": "pos-t04-p128-long_original_start",
            "source_case_id": "m04-RETRACT-dx1024-p128",
            "preferred_token_A": 10, "preferred_token_B": 11,
            "preferred_token_C": 12, "preferred_token_D": 13,
            "top1_A": 0, "top1_B": 0, "top1_C": 0, "top1_D": 0,
            "kl_A": 0.0, "kl_B": 0.1, "kl_C": 0.2, "kl_D": 0.25,
        }
        b2 = {
            "case_id": "m04-RETRACT-dx1024-p128",
            "preferred_token_A": "10", "preferred_token_B": "11",
            "preferred_token_C": "12", "preferred_token_D": "13",
            "top1_A": "0", "top1_B": "0", "top1_C": "0", "top1_D": "0",
            "kl_A": 0.0, "kl_B": 0.1, "kl_C": 0.2, "kl_D": 0.25,
        }
        rec = Sp.compare_endpoint_to_b2(pos, b2, tau)
        self.assertTrue(rec["consistent"])
        self.assertTrue(rec["G_sign_match"] and rec["G_class_match"])
        self.assertEqual(rec["max_kl_abs_diff"], 0.0)
        self.assertAlmostEqual(rec["G_position"], 0.05, places=12)
        self.assertAlmostEqual(rec["G_b2"], 0.05, places=12)

        bad = dict(pos, preferred_token_B=99)
        rec = Sp.compare_endpoint_to_b2(bad, b2, tau)
        self.assertFalse(rec["consistent"])
        self.assertFalse(rec["preferred_match"]["B"])

        bad = dict(pos, kl_D=0.15)
        rec = Sp.compare_endpoint_to_b2(bad, b2, tau)
        self.assertFalse(rec["consistent"])
        self.assertFalse(rec["G_sign_match"])

        bad = dict(pos, kl_B=0.1000011)
        rec = Sp.compare_endpoint_to_b2(bad, b2, tau)
        self.assertFalse(rec["consistent"])
        self.assertGreater(rec["max_kl_abs_diff"], Sp.ENDPOINT_KL_TOL)

        bad = dict(pos, top1_C=1)
        rec = Sp.compare_endpoint_to_b2(bad, b2, tau)
        self.assertFalse(rec["consistent"])
        self.assertFalse(rec["top1_match"]["C"])

    def test_budget_assessment(self):
        a = {"budget": {"available_hours": 40.0}}
        b1 = {"timing": {"smoke_wall_seconds": 3600.0}}
        b2 = {"wall_seconds": 3600.0}
        b3 = {"wall_seconds": 3600.0}
        c = {"wall_seconds": 3600.0}
        b = Sp.assess_position_budget(a, b1, b2, b3, c, estimated_seconds=7200.0, smoke_seconds=120.0)
        self.assertAlmostEqual(b["remaining_hours"], 36.0, places=12)
        self.assertAlmostEqual(b["estimated_full_hours"], 2.0, places=12)
        self.assertTrue(b["fits_budget"])
        a_small = {"budget": {"available_hours": 5.0}}
        b = Sp.assess_position_budget(a_small, b1, b2, b3, c, estimated_seconds=7200.0, smoke_seconds=120.0)
        self.assertFalse(b["fits_budget"])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.assess_position_budget(a, b1, {"wall_seconds": float("nan")}, b3, c, 7200.0, 120.0)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.assess_position_budget(a, b1, b2, b3, c, -1.0, 120.0)


class TestPositionReportAndGuard(unittest.TestCase):
    def _manifest_and_status(self, run: Path, summary, endpoint_records):
        report_pre = Sp._report_precheck(run)
        manifest = {
            "version": Sp.SUPPLEMENT_VERSION,
            "run_id": run.name,
            "seed": 42,
            "tau_kl_frozen": 0.001,
            "tau_head_count": 768,
            "undetermined_heads": [],
            "inputs": {
                rel: "0" * 64
                for rel in (
                    "a/status.json", "a/manifest.json", "b/smoke/noise.json",
                    "b/matrix/cases.jsonl", "b/matrix/paired.csv", "b/distance/status.json",
                    "c/status.json", "d/status.json", "d/decision.json",
                )
            },
            "model": {
                "hf_id": "models/qwen35-4b",
                "tokenizer_class": "Tokenizer",
                "device": "cuda:0",
                "attn_implementation": "sdpa",
                "revision": {"revision": "rev"},
            },
            "design": {"pair_groups": [dict(g) for g in Sp.PAIR_GROUPS]},
            "report_pre_append": report_pre,
        }
        status = {
            "status": "pass",
            "counts": {
                "actual_cases": 55,
                "actual_group_records": 220,
                "actual_paired_rows": 55,
            },
            "checks": {"endpoint_consistency": True},
            "diagnostic_corrections_count": 0,
            "artifacts": {
                "cases.jsonl": "a" * 64,
                "manifest.json": "b" * 64,
                "groups.jsonl": "c" * 64,
                "paired.csv": "d" * 64,
                "metrics.csv": "e" * 64,
            },
            "smoke": {
                "cases": [{
                    "case_id": "pos-t04-p128-short_near", "label": "short_delta256",
                    "delta": 256, "elapsed_s": 1.0, "pass": True,
                    "kl": {"A": 0.0, "B": 0.07, "C": 0.2550972104072571, "D": 0.012518968433141708},
                    "diagnostics": {"kl_A_to_add": 0.02, "kl_D_to_add": 0.01},
                }, {
                    "case_id": "pos-t04-p128-long_original_start", "label": "long_delta1024_endpoint",
                    "delta": 1024, "elapsed_s": 2.0, "pass": True,
                    "kl": {"A": 0.0, "B": 0.06, "C": 0.004970324691385031, "D": 0.050562772899866104},
                    "diagnostics": {"kl_A_to_add": 0.08, "kl_D_to_add": 0.002},
                }]
            },
            "endpoint_consistency": endpoint_records,
            "failures": [],
            "budget": {
                "estimated_full_seconds": 100.0,
                "estimated_full_hours": 100.0 / 3600.0,
                "remaining_hours": 36.0,
                "fits_budget": True,
            },
            "batch_seconds": 10.0,
            "wall_seconds": 12.0,
        }
        return manifest, status

    def test_append_only_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            old = "# report\n\nold history\n<!-- begin:A -->\nA\n<!-- end:A -->\n"
            (run / "report.md").write_text(old, encoding="utf-8")
            (run / "supplement" / "position").mkdir(parents=True)
            (run / "supplement" / "position" / "status.json").write_text("{}\n", encoding="utf-8")
            rows = _metrics_paired_rows()
            summary = Sp.build_position_metrics(rows, 0.001)
            # 构造一条端点记录供报告表格展示
            pos = {
                "case_id": "pos-t04-p128-long_original_start",
                "source_case_id": "m04-RETRACT-dx1024-p128",
                "preferred_token_A": 1, "preferred_token_B": 1,
                "preferred_token_C": 1, "preferred_token_D": 1,
                "top1_A": 0, "top1_B": 0, "top1_C": 0, "top1_D": 0,
                "kl_A": 0.0, "kl_B": 0.1, "kl_C": 0.2, "kl_D": 0.25,
            }
            b2 = dict(pos)
            rec = Sp.compare_endpoint_to_b2(pos, b2, 0.001)
            manifest, status = self._manifest_and_status(run, summary, [rec])
            info = Sp.append_position_report(run, manifest, status, summary, [rec])
            new_text = (run / "report.md").read_text(encoding="utf-8")
            self.assertTrue(new_text.startswith(old))
            self.assertIn(Sp.REPORT_HEADING, new_text)
            self.assertEqual(info["old_sha256"], hashlib.sha256(old.encode()).hexdigest())
            self.assertEqual(info["new_sha256"], U.sha256_file(run / "report.md"))
            self.assertIn("### 6. 第五格与原 B2 端点一致性", new_text)
            self.assertIn("### 9. 产物与哈希", new_text)
            self.assertIn("G=-0.24257824。", new_text)
            self.assertIn("G=0.04559245。", new_text)
            self.assertNotIn("G=。", new_text)
            # 再次调用必须拒绝，且报告保持不变
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.append_position_report(run, manifest, status, summary, [rec])
            self.assertEqual(new_text, (run / "report.md").read_text(encoding="utf-8"))

    def test_report_failure_does_not_publish_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            report = run / "report.md"
            report.write_text("history\n")
            path = run / "supplement/position/status.json"
            summary = Sp.build_position_metrics(_metrics_paired_rows(), 0.001)
            manifest, status = self._manifest_and_status(run, summary, [])

            def fail_format(*args):
                pending = U.read_json(path)
                self.assertEqual(pending["status"], "pending")
                self.assertEqual(pending["report_status"], "pending")
                raise KeyError("paired_rows")

            with (
                patch.object(Sp, "_measure_position", return_value=(manifest, status, summary)),
                patch.object(Sp, "_format_position_report", side_effect=fail_format),
                self.assertRaisesRegex(KeyError, "paired_rows"),
            ):
                Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT))
            failed = U.read_json(path)
            self.assertEqual(failed["status"], "invalid")
            self.assertEqual(failed["measurement_status"], "pass")
            self.assertEqual(failed["report_status"], "failed")
            self.assertIn("paired_rows", failed["failures"][0])
            self.assertEqual(failed["artifacts"], status["artifacts"])
            self.assertEqual(report.read_text(), "history\n")

    def test_missing_upstream_input_blocks_before_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Bm.PreflightError):
                Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT))
            out = Path(tmp) / "supplement/position"
            status = U.read_json(out / "status.json")
            self.assertEqual(status["status"], "blocked")
            self.assertEqual(status["stage"], "preflight")
            self.assertIn("a/status.json", status["failures"][0])
            self.assertFalse((out / "cases.jsonl").exists())

    def test_report_references_final_status_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            report = run / "report.md"
            report.write_text("history\n")
            summary = Sp.build_position_metrics(_metrics_paired_rows(), 0.001)
            manifest, status = self._manifest_and_status(run, summary, [])
            with patch.object(Sp, "_measure_position", return_value=(manifest, status, summary)):
                self.assertEqual(Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT)), 0)
            path = run / "supplement/position/status.json"
            final = U.read_json(path)
            self.assertEqual(final["status"], "pass")
            self.assertEqual(final["measurement_status"], "pass")
            self.assertEqual(final["report_status"], "complete")
            self.assertIn(U.sha256_file(path), report.read_text())

    def test_report_precheck_rejects_existing_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("old\n" + Sp.REPORT_HEADING + "\n", encoding="utf-8")
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp._report_precheck(run)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Sp.SupplementBlockedError):
                Sp._report_precheck(Path(tmp))

    def test_append_rejects_changed_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("old\n", encoding="utf-8")
            pre = Sp._report_precheck(run)
            (run / "report.md").write_text("changed\n", encoding="utf-8")
            rows = _metrics_paired_rows()
            summary = Sp.build_position_metrics(rows, 0.001)
            manifest, status = self._manifest_and_status(run, summary, [])
            manifest["report_pre_append"] = pre
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.append_position_report(run, manifest, status, summary, [])

    def test_refuse_existing_output_and_bad_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            out = run / "supplement" / "position"
            out.mkdir(parents=True)
            target = out / "status.json"
            target.write_text("existing\n", encoding="utf-8")
            with self.assertRaises(Sp.SupplementError):
                Sp.run_position(str(run), str(fixtures.RESEARCH_ROOT), seed=42)
            self.assertEqual(target.read_text(encoding="utf-8"), "existing\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.run_position(tmp, str(fixtures.RESEARCH_ROOT), seed=7)


if __name__ == "__main__":
    unittest.main()
