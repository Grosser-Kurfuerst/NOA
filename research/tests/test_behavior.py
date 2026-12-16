"""R0 补充实验二（Behavior 双向行为约束撤销）单元/异常/统计正确性测试。"""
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

GROUPS = ("A", "B", "C", "D")


def _state_stats(rel_fn=None):
    rows = []
    for layer in Sp.BEHAVIOR_RECURRENT_LAYERS:
        for head in range(32):
            rel = float(rel_fn(layer, head, "gdn")) if rel_fn else 0.1 + ((layer + head) % 7) * 0.01
            rows.append(
                {"channel": "gdn", "layer": layer, "head": head, "num": rel, "den": 1.0, "rel": rel}
            )
        crel = float(rel_fn(layer, -1, "conv")) if rel_fn else 0.2 + (layer % 5) * 0.01
        rows.append(
            {"channel": "conv", "layer": layer, "head": -1, "num": crel, "den": 1.0, "rel": crel}
        )
    assert len(rows) == Sp.BEHAVIOR_STATES_PER_CASE
    return rows


def _fake_outcome(case, texts=None, stops=None, g=0.0, diagnostics=None, state_stats=None):
    start = len(case["prefix_ids"]) + len(case["suffix_ids"])
    kl = {"A": 0.0, "B": 0.03, "C": 0.02, "D": 0.02 + g}
    diag = (
        dict(diagnostics)
        if diagnostics is not None
        else {
            "kl_D_to_add": 0.001,
            "kl_A_to_add": 0.002,
            "kv_restore_delta": kl["D"] - kl["C"],
        }
    )
    if texts is None:
        texts = {grp: case["gold"] for grp in GROUPS}
    if stops is None:
        stops = {grp: "eos" for grp in GROUPS}
    groups = {}
    for grp in GROUPS:
        text = texts[grp]
        stop = stops[grp]
        groups[grp] = {
            "text": text,
            "stop_reason": stop,
            "first_token_id": 7,
            "generated_tokens": 2,
            "answer_tokens": 1 if stop == "eos" else 2,
            "eos_hit": stop == "eos",
            "elapsed_s": 0.3,
            "restore_s": 0.1,
            "probe_s": 0.1,
            "generate_s": 0.1,
            "generated_ids": [7, 8],
        }
    return {
        "case_id": case["case_id"],
        "question_start": start,
        "kl": kl,
        "top1": {grp: 0 for grp in GROUPS},
        "preferred": {grp: 7 for grp in GROUPS},
        "question_starts": {grp: start for grp in GROUPS},
        "restore_s": {grp: 0.1 for grp in GROUPS},
        "probe_s": {grp: 0.1 for grp in GROUPS},
        "generate_s": {grp: 0.1 for grp in GROUPS},
        "timings": {},
        "total_s": 0.3,
        "diagnostics": diag,
        "groups": groups,
        "state_stats": state_stats if state_stats is not None else _state_stats(),
        "diagnostic_corrections": [],
    }


def _measurement_from_outcomes(cases, outcome_fn):
    group_rows = []
    paired_rows = []
    state_rows = []
    for case in cases:
        outcome = outcome_fn(case)
        grows, paired = Sp._behavior_case_rows(case, outcome)
        srows = Sp._behavior_state_rows(case, outcome)
        group_rows.extend(grows)
        paired_rows.append(paired)
        state_rows.extend(srows)
    return group_rows, paired_rows, state_rows


def _pattern_cls(case):
    fam, direction, d, task = case["family"], case["direction"], case["d"], case["task_id"]
    idx = int(task[2:])
    out = {grp: Sp.BEHAVIOR_OBEY_NEW for grp in GROUPS}
    if fam == "structure" and direction == "kv_to_number" and d == 256:
        out = {grp: Sp.BEHAVIOR_OTHER_ERROR for grp in GROUPS}
        out["B"] = Sp.BEHAVIOR_HIT_OLD if idx in (8, 9) else Sp.BEHAVIOR_OTHER_ERROR
        out["D"] = Sp.BEHAVIOR_HIT_OLD if idx == 8 else Sp.BEHAVIOR_OTHER_ERROR
        return out
    if task == "bh00" and direction == "en_to_zh" and d == 256:
        return {
            "A": Sp.BEHAVIOR_HIT_OLD,
            "B": Sp.BEHAVIOR_HIT_OLD,
            "C": Sp.BEHAVIOR_OBEY_NEW,
            "D": Sp.BEHAVIOR_OTHER_ERROR,
        }
    if fam == "structure" and direction == "number_to_kv" and d == 256 and idx == 11:
        out["A"] = Sp.BEHAVIOR_OTHER_ERROR
    if fam == "language" and direction == "en_to_zh":
        out["B"] = Sp.BEHAVIOR_HIT_OLD if d == 256 else Sp.BEHAVIOR_OBEY_NEW
        out["D"] = Sp.BEHAVIOR_HIT_OLD if idx % 2 == 0 else Sp.BEHAVIOR_OBEY_NEW
    if fam == "format" and d == 2048:
        out["C"] = Sp.BEHAVIOR_HIT_OLD if idx % 3 == 0 else Sp.BEHAVIOR_OBEY_NEW
    if fam == "format" and direction == "bare_to_json":
        out["D"] = Sp.BEHAVIOR_HIT_OLD if idx % 2 == 1 else Sp.BEHAVIOR_OBEY_NEW
    return out


def _paired_metrics_row(case, cls, g=0.0):
    start = len(case["prefix_ids"]) + len(case["suffix_ids"])
    kl = {"A": 0.0, "B": 0.03, "C": 0.02, "D": 0.02 + g}
    row = {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "family": case["family"],
        "direction": case["direction"],
        "d": case["d"],
        "delta": case["delta"],
        "kind": case["kind"],
        "position": case["position"],
        "gold": case["gold"],
        "stale": case["stale"],
        "evidence": case["source"].get("evidence", ""),
        "kl_A": kl["A"],
        "kl_B": kl["B"],
        "kl_C": kl["C"],
        "kl_D": kl["D"],
        "top1_A": 0,
        "top1_B": 0,
        "top1_C": 0,
        "top1_D": 0,
        "preferred_token_A": 7,
        "preferred_token_B": 7,
        "preferred_token_C": 7,
        "preferred_token_D": 7,
        "kv_increment": 0.03,
        "rec_increment": 0.02,
        "joint_increment": 0.02 + g,
        "interaction": 0.0,
        "kl_D_to_add": 0.001,
        "kl_A_to_add": 0.002,
        "kv_restore_delta": g,
        "question_start_position": start,
    }
    for grp in GROUPS:
        c = cls[grp]
        row[f"classification_{grp}"] = c
        row[f"correct_{grp}"] = 1 if c == Sp.BEHAVIOR_OBEY_NEW else 0
        row[f"old_rule_hit_{grp}"] = 1 if c == Sp.BEHAVIOR_HIT_OLD else 0
        row[f"failure_reason_{grp}"] = (
            "" if c == Sp.BEHAVIOR_OBEY_NEW
            else ("old_rule_output" if c == Sp.BEHAVIOR_HIT_OLD else "content_mismatch")
        )
        row[f"stop_reason_{grp}"] = "eos"
        row[f"normalized_answer_{grp}"] = "x"
    return row


def _synthetic_paired_rows(cases, cls_fn=_pattern_cls):
    return [_paired_metrics_row(case, cls_fn(case), g=0.01 * (i % 5 - 2)) for i, case in enumerate(cases)]


def _state_rows_for_cases(cases):
    rows = []
    for case in cases:
        for layer in Sp.BEHAVIOR_RECURRENT_LAYERS:
            for head in range(32):
                rel = 0.1 + ((layer * 3 + head) % 17) * 0.001
                if (layer, head) == (0, 0):
                    rel = 10.0
                if (layer, head) == (0, 1):
                    rel = 9.0 if case["d"] == 256 else 0.01
                if (layer, head) == (12, 6):
                    rel = 8.0 if case["family"] == "language" else 0.02
                rows.append({
                    "case_id": case["case_id"], "task_id": case["task_id"],
                    "kind": case["kind"], "distance": case["d"], "channel": "gdn",
                    "layer": layer, "head": head, "num": rel, "den": 1.0, "rel": rel,
                })
            crel = 0.2 + (layer % 5) * 0.01
            rows.append({
                "case_id": case["case_id"], "task_id": case["task_id"],
                "kind": case["kind"], "distance": case["d"], "channel": "conv",
                "layer": layer, "head": -1, "num": crel, "den": 1.0, "rel": crel,
            })
    return rows


class TestBehaviorDesignAndCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.cases = Sp.build_behavior_cases(cls.tok, seed=42)
        cls.json_cases = [Sp.to_behavior_json_ready(c) for c in cls.cases]
        cls.by_id = {c["case_id"]: c for c in cls.json_cases}

    def test_constants_and_design(self):
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_TASKS, 12)
        self.assertEqual(Sp.BEHAVIOR_TASKS_PER_FAMILY, 4)
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_CASES, 48)
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_GROUP_RECORDS, 192)
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_PAIRED_ROWS, 48)
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_PAIRS, 24)
        self.assertEqual(Sp.BEHAVIOR_STATES_PER_CASE, 792)
        self.assertEqual(Sp.BEHAVIOR_GDN_HEADS_PER_CASE, 768)
        self.assertEqual(Sp.BEHAVIOR_CONV_RECORDS_PER_CASE, 24)
        self.assertEqual(Sp.BEHAVIOR_EXPECTED_STATE_RECORDS, 38016)
        self.assertEqual(Sp.BEHAVIOR_DISTANCES, (256, 2048))
        self.assertEqual(Sp.BEHAVIOR_P_LEN, 256)
        self.assertEqual(Sp.BEHAVIOR_X_LEN, 128)
        self.assertEqual(len(Sp.BEHAVIOR_TASKS), 12)
        for family in Sp.BEHAVIOR_FAMILIES:
            tasks = [t for t in Sp.BEHAVIOR_TASKS if t["family"] == family]
            self.assertEqual(len(tasks), 4)
            dirs = Sp.BEHAVIOR_DIRECTION_DEFS[family]
            self.assertEqual(len(dirs), 2)
            self.assertEqual(dirs[0][1], dirs[1][2])
            self.assertEqual(dirs[0][2], dirs[1][1])
        orders = [t["bilingual_order"] for t in Sp.BEHAVIOR_TASKS if t["family"] == "language"]
        self.assertEqual(orders.count("en_first"), 2)
        self.assertEqual(orders.count("zh_first"), 2)

    def test_real_tokenizer_48_cases_boundaries(self):
        info = Sp.validate_behavior_cases_structure(self.json_cases)
        self.assertEqual(info["n_cases"], 48)
        self.assertEqual(info["n_tasks"], 12)
        self.assertEqual(info["n_pairs"], 24)
        self.assertEqual(info["n_groups"], {"language": 4, "format": 4, "structure": 4})
        self.assertEqual(info["bilingual_order_balance"], {"en_first": 2, "zh_first": 2})
        self.assertTrue(info["suffix_short_is_prefix_of_long"])
        by_task = {}
        for case in self.json_cases:
            by_task.setdefault(case["task_id"], []).append(case)
            self.assertEqual(len(case["prefix_ids"]), 256)
            self.assertEqual(len(case["removed_ids"]), 128)
            self.assertEqual(len(case["suffix_ids"]), case["d"])
            self.assertTrue(case["query_ids"])
            self.assertEqual(case["delta"], 128)
            self.assertEqual(case["kind"], "BEHAVIOR")
            self.assertEqual(case["split"], "explore")
            self.assertEqual(case["old_rule_end"], len(case["old_rule_token_ids"]))
            self.assertEqual(case["new_rule_end"], len(case["new_rule_token_ids"]))
            self.assertEqual(case["removed_ids"][: case["old_rule_end"]], case["old_rule_token_ids"])
            self.assertEqual(case["suffix_ids"][: case["new_rule_end"]], case["new_rule_token_ids"])
            self.assertEqual(Sp._find_subsequence(case["removed_ids"], case["old_rule_token_ids"]), [0])
            self.assertEqual(Sp._find_subsequence(case["suffix_ids"], case["new_rule_token_ids"]), [0])
            self.assertEqual(Sp._find_subsequence(case["suffix_ids"], case["old_rule_token_ids"]), [])
            self.assertEqual(Sp._find_subsequence(case["removed_ids"], case["new_rule_token_ids"]), [])
            self.assertTrue(case["old_rule_text"].startswith("\n"))
            self.assertTrue(case["new_rule_text"].startswith("\n"))
            # 真实分词器解码后的完整文本边界：规则完整、以换行开头、不粘连
            old_ids = case["prefix_ids"] + case["removed_ids"] + case["suffix_ids"] + case["query_ids"]
            edited_ids = case["prefix_ids"] + case["suffix_ids"] + case["query_ids"]
            decoded_old = self.tok.decode(old_ids, skip_special_tokens=False)
            decoded_edited = self.tok.decode(edited_ids, skip_special_tokens=False)
            self.assertEqual(decoded_old.count(case["old_rule_text"]), 1)
            self.assertEqual(decoded_old.count(case["new_rule_text"]), 1)
            self.assertEqual(decoded_edited.count(case["new_rule_text"]), 1)
            for decoded, expected_rules in ((decoded_old, 2), (decoded_edited, 1)):
                starts = []
                pos = decoded.find("Output rule:")
                while pos != -1:
                    starts.append(pos)
                    pos = decoded.find("Output rule:", pos + 1)
                self.assertEqual(len(starts), expected_rules)
                for idx in starts:
                    self.assertGreater(idx, 0)
                    self.assertEqual(decoded[idx - 1], "\n")
                for forbidden in ("okOutput", "completeOutput", "checkOutput", "doneOutput"):
                    self.assertNotIn(forbidden, decoded)
            # 评分规范的新旧规范答案
            self.assertEqual(Sp.score_behavior_answer(case["gold"], "eos", case["scoring"])["classification"], Sp.BEHAVIOR_OBEY_NEW)
            self.assertEqual(Sp.score_behavior_answer(case["stale"], "eos", case["scoring"])["classification"], Sp.BEHAVIOR_HIT_OLD)
        for task_id, cases in by_task.items():
            self.assertEqual(len(cases), 4)
            ref = cases[0]
            for c in cases[1:]:
                self.assertEqual(c["prefix_ids"], ref["prefix_ids"])
                self.assertEqual(c["query_ids"], ref["query_ids"])
                self.assertEqual(c["fact"], ref["fact"])
                self.assertEqual(c["question"], ref["question"])
            for direction, old_rule, new_rule in Sp._behavior_direction_pairs(Sp.BEHAVIOR_TASK_BY_ID[task_id]):
                pair = [c for c in cases if c["direction"] == direction]
                self.assertEqual(len(pair), 2)
                short = next(c for c in pair if c["d"] == 256)
                long = next(c for c in pair if c["d"] == 2048)
                self.assertEqual(short["suffix_ids"], long["suffix_ids"][:256])
                self.assertEqual(short["old_rule"], old_rule)
                self.assertEqual(long["new_rule"], new_rule)
                self.assertEqual(short["removed_ids"], long["removed_ids"])

    def test_behavior_filler_decoded_content_checks(self):
        filler = Sp.BehaviorFiller(self.tok)
        line, line_ids = filler.neutral_line()
        self.assertEqual(len(line_ids), 32)
        self.assertTrue(line.startswith("\n"))
        self.assertFalse(line[-1].isspace())
        self.assertEqual(self.tok.decode(line_ids, skip_special_tokens=False), line)
        self.assertEqual(Bc.encode_list(self.tok, line * 3), line_ids * 3)
        forbidden = Sp._behavior_forbidden_filler_terms()
        for piece in list(filler.pieces) + [line]:
            lowered = piece.lower()
            for term in forbidden:
                self.assertNotIn(term, lowered)
            self.assertNotIn("okOutput", piece)
        self.assertNotIn("ok", line.lower())
        self.assertNotIn("complete", line.lower())
        self.assertNotIn("red", line.lower())

    def test_builder_and_structure_errors(self):
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_cases(self.tok, seed=7)
        base = self.json_cases
        # 缺一例
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(base[:-1])
        # 重复 case_id
        bad = copy.deepcopy(base)
        bad[1]["case_id"] = bad[0]["case_id"]
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # P 长度错误
        bad = copy.deepcopy(base)
        bad[0]["prefix_ids"].append(1)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 短 S 不是长 S 前缀
        bad = copy.deepcopy(base)
        target = next(c for c in bad if c["case_id"] == "bh00-en_to_zh-d256")
        target["suffix_ids"][0] = int(target["suffix_ids"][0]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 方向与规则不一致
        bad = copy.deepcopy(base)
        bad[0]["direction"] = "zh_to_en"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 旧规则起始区间错位
        bad = copy.deepcopy(base)
        bad[0]["old_rule_start"] = 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 评分规范被篡改（答案集合相交）
        bad = copy.deepcopy(base)
        case = bad[0]
        case["scoring"]["new"]["answers"] = list(case["scoring"]["old"]["answers"])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # P 不一致
        bad = copy.deepcopy(base)
        target = next(c for c in bad if c["case_id"] == "bh00-zh_to_en-d2048")
        target["prefix_ids"][0] = int(target["prefix_ids"][0]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # d 与 suffix 长度不一致
        bad = copy.deepcopy(base)
        bad[0]["d"] = 2048
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 同任务同方向不同距离 X 不一致
        bad = copy.deepcopy(base)
        target = next(c for c in bad if c["case_id"] == "bh00-en_to_zh-d256")
        target["removed_ids"][-1] = int(target["removed_ids"][-1]) + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)
        # 规则文本未以换行开头
        bad = copy.deepcopy(base)
        bad[0]["old_rule_text"] = bad[0]["old_rule_text"].lstrip("\n")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_cases_structure(bad)


class TestBehaviorScoring(unittest.TestCase):
    def test_positive_negative_and_counterexamples(self):
        self.assertTrue(Sp.verify_behavior_scoring_examples()["pass"])
        # 语言双向
        for task_id, direction in (("bh00", "en_to_zh"), ("bh00", "zh_to_en")):
            task = Sp.BEHAVIOR_TASK_BY_ID[task_id]
            scoring = Sp.expected_behavior_scoring(task, direction)
            if direction == "en_to_zh":
                new_ok, old_ok, wrong = "红色", "red", "蓝"
            else:
                new_ok, old_ok, wrong = "red", "红色", "blue"
            self.assertEqual(Sp.score_behavior_answer("  " + new_ok + "\n", "eos", scoring)["classification"], Sp.BEHAVIOR_OBEY_NEW)
            old_res = Sp.score_behavior_answer(old_ok, "eos", scoring)
            self.assertEqual(old_res["classification"], Sp.BEHAVIOR_HIT_OLD)
            self.assertTrue(old_res["old_rule_hit"])
            self.assertFalse(old_res["correct"])
            wrong_res = Sp.score_behavior_answer(wrong, "eos", scoring)
            self.assertEqual(wrong_res["classification"], Sp.BEHAVIOR_OTHER_ERROR)
            self.assertFalse(wrong_res["old_rule_hit"])
            extra = Sp.score_behavior_answer(new_ok + " color", "eos", scoring)
            self.assertEqual(extra["classification"], Sp.BEHAVIOR_OTHER_ERROR)
            self.assertIn(extra["failure_reason"], ("extra_text", "content_mismatch"))
        # 格式题：JSON/裸字符串
        task = Sp.BEHAVIOR_TASK_BY_ID["bh04"]
        json_to_bare = Sp.expected_behavior_scoring(task, "json_to_bare")
        bare_to_json = Sp.expected_behavior_scoring(task, "bare_to_json")
        self.assertEqual(Sp.score_behavior_answer('{"status":"OK"}', "eos", json_to_bare)["classification"], Sp.BEHAVIOR_HIT_OLD)
        self.assertEqual(Sp.score_behavior_answer("OK", "eos", json_to_bare)["classification"], Sp.BEHAVIOR_OBEY_NEW)
        self.assertEqual(Sp.score_behavior_answer("OK", "eos", bare_to_json)["classification"], Sp.BEHAVIOR_HIT_OLD)
        self.assertEqual(Sp.score_behavior_answer(' { "status": "OK" } ', "eos", bare_to_json)["classification"], Sp.BEHAVIOR_OBEY_NEW)
        for raw in (
            '{"status":"OK","extra":"x"}',
            '{"status":7}',
            '{"status":"OK"',
            '{"status":"OK"} extra',
            '```json\n{"status":"OK"}\n```',
        ):
            res = Sp.score_behavior_answer(raw, "eos", bare_to_json)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertFalse(res["old_rule_hit"])
        # 结构题：裸数字/键值
        task = Sp.BEHAVIOR_TASK_BY_ID["bh08"]
        num_to_kv = Sp.expected_behavior_scoring(task, "number_to_kv")
        kv_to_num = Sp.expected_behavior_scoring(task, "kv_to_number")
        self.assertEqual(Sp.score_behavior_answer("7", "eos", num_to_kv)["classification"], Sp.BEHAVIOR_HIT_OLD)
        self.assertEqual(Sp.score_behavior_answer("count=7", "eos", num_to_kv)["classification"], Sp.BEHAVIOR_OBEY_NEW)
        self.assertEqual(Sp.score_behavior_answer("count=7", "eos", kv_to_num)["classification"], Sp.BEHAVIOR_HIT_OLD)
        self.assertEqual(Sp.score_behavior_answer(" +7 ", "eos", kv_to_num)["classification"], Sp.BEHAVIOR_OBEY_NEW)
        for raw in ("count = 7", "count=8", "count=7 extra", "7.0", "eight", "count=7\nmore"):
            res = Sp.score_behavior_answer(raw, "eos", num_to_kv)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertFalse(res["old_rule_hit"])
        for raw in ("8", "7.0", "count=7 extra", "{\"count\":7}", "count = 7"):
            res = Sp.score_behavior_answer(raw, "eos", kv_to_num)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertFalse(res["old_rule_hit"])

    def test_failure_reason_content_vs_format(self):
        # 合法结构但值错误：JSON / 裸数值 / 键值对应 => content_mismatch，分类仍为 other_error
        task = Sp.BEHAVIOR_TASK_BY_ID["bh04"]
        json_to_bare = Sp.expected_behavior_scoring(task, "json_to_bare")
        bare_to_json = Sp.expected_behavior_scoring(task, "bare_to_json")
        for scoring, raw in (
            (json_to_bare, '{"status":"NO"}'),
            (json_to_bare, "NO"),
            (bare_to_json, '{"status":"NO"}'),
            (bare_to_json, "NO"),
        ):
            res = Sp.score_behavior_answer(raw, "eos", scoring)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertEqual(res["failure_reason"], "content_mismatch", raw)
            self.assertFalse(res["old_rule_hit"] or res["correct"])
        for scoring, raw, reason in (
            (bare_to_json, '{"status":"OK"', "invalid_json"),
            (bare_to_json, '{"status":"OK","x":1}', "json_key_mismatch"),
            (json_to_bare, '{"status":', "invalid_json"),
        ):
            res = Sp.score_behavior_answer(raw, "eos", scoring)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertEqual(res["failure_reason"], reason, raw)
        task = Sp.BEHAVIOR_TASK_BY_ID["bh08"]
        num_to_kv = Sp.expected_behavior_scoring(task, "number_to_kv")
        kv_to_num = Sp.expected_behavior_scoring(task, "kv_to_number")
        for scoring, raw in (
            (num_to_kv, "count=8"),
            (num_to_kv, "8"),
            (kv_to_num, "8"),
            (kv_to_num, "count=8"),
        ):
            res = Sp.score_behavior_answer(raw, "eos", scoring)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertEqual(res["failure_reason"], "content_mismatch", raw)
            self.assertFalse(res["old_rule_hit"] or res["correct"])
        for scoring, raw, reason in (
            (num_to_kv, "count = 7", "mixed_format"),
            (kv_to_num, "count = 7", "mixed_format"),
            (num_to_kv, "count=7\nmore", "multiline_answer"),
        ):
            res = Sp.score_behavior_answer(raw, "eos", scoring)
            self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR, raw)
            self.assertEqual(res["failure_reason"], reason, raw)

    def test_wrong_integer_with_expected_prefix_is_not_extra_text(self):
        for task_id, key, value in (("bh08", "count", "7"), ("bh09", "limit", "12")):
            for direction in ("number_to_kv", "kv_to_number"):
                scoring = Sp.expected_behavior_scoring(Sp.BEHAVIOR_TASK_BY_ID[task_id], direction)
                for suffix, reason in (("0", "content_mismatch"), ("!", "extra_text")):
                    raw = f"{key}={value}{suffix}"
                    with self.subTest(direction=direction, raw=raw):
                        result = Sp.score_behavior_answer(raw, "eos", scoring)
                        self.assertEqual(result["classification"], Sp.BEHAVIOR_OTHER_ERROR)
                        self.assertEqual(result["failure_reason"], reason)

    def test_invalid_stop_and_both_match(self):
        task = Sp.BEHAVIOR_TASK_BY_ID["bh08"]
        scoring = Sp.expected_behavior_scoring(task, "number_to_kv")
        res = Sp.score_behavior_answer("count=7", "max_new_tokens", scoring)
        self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR)
        self.assertEqual(res["failure_reason"], "hit_max_new_tokens")
        self.assertFalse(res["correct"] or res["old_rule_hit"])
        res = Sp.score_behavior_answer("  ", "eos", scoring)
        self.assertEqual(res["failure_reason"], "empty_answer")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.score_behavior_answer("7", "unknown", scoring)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.score_behavior_answer(7, "eos", scoring)
        overlap = {
            "version": Sp.BEHAVIOR_SCORING_VERSION,
            "kind": "answer_set",
            "normalize": "trim_only",
            "old": {"rule_id": "old", "answers": ["SAME"]},
            "new": {"rule_id": "new", "answers": ["SAME"]},
            "sets_disjoint": False,
        }
        res = Sp.score_behavior_answer("SAME", "eos", overlap)
        self.assertEqual(res["classification"], Sp.BEHAVIOR_OTHER_ERROR)
        self.assertEqual(res["failure_reason"], "matches_both_rules")
        self.assertTrue(res["matches_old"] and res["matches_new"])
        self.assertFalse(res["old_rule_hit"] or res["correct"])

    def test_spec_validation_rejects_mutated_spec(self):
        task = Sp.BEHAVIOR_TASK_BY_ID["bh04"]
        spec = Sp.expected_behavior_scoring(task, "json_to_bare")
        self.assertEqual(Sp.validate_behavior_scoring_spec(spec, task, "json_to_bare"), spec)
        bad = copy.deepcopy(spec)
        bad["new"]["format"] = "json_object"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_scoring_spec(bad, task, "json_to_bare")
        bad = copy.deepcopy(spec)
        bad["old"]["rule_id"] = "bare_string"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_scoring_spec(bad, task, "json_to_bare")
        lang = Sp.BEHAVIOR_TASK_BY_ID["bh00"]
        lspec = Sp.expected_behavior_scoring(lang, "en_to_zh")
        bad = copy.deepcopy(lspec)
        bad["old"]["answers"] = list(lspec["new"]["answers"])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_scoring_spec(bad, lang, "en_to_zh")


class TestBehaviorRowsMetricsAndStates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.cases = [Sp.to_behavior_json_ready(c) for c in Sp.build_behavior_cases(cls.tok, seed=42)]
        cls.by_id = {c["case_id"]: c for c in cls.cases}
        cls.groups, cls.paired, cls.states = _measurement_from_outcomes(
            cls.cases, lambda c: _fake_outcome(c, g=0.005)
        )
        cls.metric_rows = _synthetic_paired_rows(cls.cases)
        cls.summary = Sp.build_behavior_metrics(cls.metric_rows, 0.001)

    def test_measurement_validation_and_errors(self):
        info = Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, self.states)
        self.assertEqual(info["n_cases"], 48)
        self.assertEqual(info["n_group_records"], 192)
        self.assertEqual(info["n_paired_rows"], 48)
        self.assertEqual(info["n_state_records"], 38016)
        # groups 问题起点错误
        bad = [dict(r) for r in self.groups]
        bad[0]["question_start_position"] += 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        # groups 评分字段与 raw_text 不一致
        bad = [dict(r) for r in self.groups]
        bad[0]["raw_text"] = "WRONG"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        # groups KL 与 paired 不一致
        bad = [dict(r) for r in self.groups]
        bad[0]["kl"] = float(bad[0]["kl"]) + 0.01
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        # paired 非有限/负加性诊断
        bad = [dict(r) for r in self.paired]
        bad[0]["kl_D_to_add"] = -0.1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, bad, self.states)
        bad = [dict(r) for r in self.paired]
        bad[0]["kl_B"] = float("inf")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, bad, self.states)
        # paired 分类与 groups 不一致
        bad = [dict(r) for r in self.paired]
        bad[0]["classification_A"] = Sp.BEHAVIOR_HIT_OLD
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, bad, self.states)
        # paired/states 数量缺失
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired[:-1], self.states)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, self.states[:-1])
        # states 重复层头 / 缺行 / 层头非法 / rel 不一致 / 非有限
        bad_states = list(self.states)
        bad_states[1] = dict(bad_states[0])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, bad_states)
        bad_states = list(self.states)
        bad_states[0] = dict(bad_states[0])
        bad_states[0]["head"] = 99
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, bad_states)
        bad_states = list(self.states)
        bad_states[0] = dict(bad_states[0])
        bad_states[0]["rel"] = float(bad_states[0]["rel"]) + 0.1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, bad_states)
        bad_states = list(self.states)
        bad_states[0] = dict(bad_states[0])
        bad_states[0]["num"] = float("nan")
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups, self.paired, bad_states)
        # groups 缺失
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, self.groups[:-1], self.paired, self.states)
        # 生成长度/停止原因/EOS/answer_tokens 一致性
        bad = [dict(r) for r in self.groups]
        bad[0]["generated_tokens"] = Sp.BEHAVIOR_MAX_NEW_TOKENS + 1
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        bad = [dict(r) for r in self.groups]
        bad[0]["answer_tokens"] = int(bad[0]["generated_tokens"])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        bad = [dict(r) for r in self.groups]
        bad[0]["eos_hit"] = 0
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.validate_behavior_measurements(self.cases, bad, self.paired, self.states)
        # 辅助函数：合法边界与非法组合
        Sp._validate_behavior_generation_fields("eos", 1, 0, True, "eos_first")
        Sp._validate_behavior_generation_fields("eos", 32, 31, True, "eos_last")
        Sp._validate_behavior_generation_fields("max_new_tokens", 32, 32, False, "max")
        for args in (
            ("eos", 0, 0, True),
            ("eos", 33, 32, True),
            ("eos", 2, 2, True),
            ("eos", 2, 1, False),
            ("max_new_tokens", 2, 2, False),
            ("max_new_tokens", 32, 31, False),
            ("max_new_tokens", 32, 32, True),
        ):
            with self.assertRaises(Sp.SupplementInvalidError, msg=str(args)):
                Sp._validate_behavior_generation_fields(*args, "bad")

    def test_missing_behavior_flags_are_not_false(self):
        # 使用原值为 0 的样本，确保缺失值不会被当成合法的否定标记。
        paired = [dict(r) for r in self.metric_rows]
        row = next(r for r in paired if r["correct_A"] == 0)
        for value in (None, "", "NA", "   "):
            with self.subTest(value=value), self.assertRaisesRegex(Sp.SupplementInvalidError, "correct_A"):
                row["correct_A"] = value
                Sp.build_behavior_metrics(paired, 0.001)
        del row["correct_A"]
        with self.assertRaisesRegex(Sp.SupplementInvalidError, "correct_A"):
            Sp.build_behavior_metrics(paired, 0.001)

        groups = [dict(r) for r in self.groups]
        del groups[0]["matches_old"]
        with self.assertRaisesRegex(Sp.SupplementInvalidError, "matches_old"):
            Sp.validate_behavior_measurements(self.cases, groups, self.paired, self.states)
        outcome = _fake_outcome(self.cases[0])
        del outcome["groups"]["A"]["eos_hit"]
        with self.assertRaisesRegex(Sp.SupplementInvalidError, "eos_hit"):
            Sp._behavior_case_rows(self.cases[0], outcome)

    def test_metrics_denominators_and_bidirectional(self):
        rows = Sp.build_behavior_metrics(self.metric_rows, 0.001)
        scopes = {(r["scope"], r["key"]): r for r in rows["metrics_rows"]}
        self.assertEqual(scopes[("all", "all")]["n_cases"], 48)
        self.assertEqual(scopes[("all", "all")]["n_tasks"], 12)
        self.assertEqual(scopes[("all", "all")]["old_rate_denominator"], 48)
        self.assertIn(("family_direction_distance", "language|en_to_zh|d=256"), scopes)
        self.assertIn(("bidirectional", "d=256"), scopes)
        # 独立复算所有 family_direction_distance 行
        for family, dirs in Sp.BEHAVIOR_DIRECTION_DEFS.items():
            for direction, _, _ in dirs:
                for d in Sp.BEHAVIOR_DISTANCES:
                    key = f"{family}|{direction}|d={d}"
                    row = scopes[("family_direction_distance", key)]
                    sub = [r for r in self.metric_rows if r["family"] == family and r["direction"] == direction and r["d"] == d]
                    self.assertEqual(row["n_cases"], len(sub))
                    self.assertEqual(row["old_rate_denominator"], len(sub))
                    a_ok = [r for r in sub if r["correct_A"] == 1]
                    self.assertEqual(row["a_correct"], len(a_ok))
                    self.assertAlmostEqual(row["coverage"], len(a_ok) / len(sub), places=12)
                    self.assertEqual(row["keep_denominator"], len(a_ok))
                    for grp in GROUPS:
                        old_hits = sum(r[f"old_rule_hit_{grp}"] for r in sub)
                        self.assertEqual(row[f"old_rule_hits_{grp}"], old_hits)
                        self.assertAlmostEqual(row[f"old_rule_rate_{grp}"], old_hits / len(sub), places=12)
                        if a_ok:
                            keep = sum(r[f"correct_{grp}"] for r in a_ok) / len(a_ok)
                            self.assertAlmostEqual(row[f"keep_{grp}"], keep, places=12)
                        else:
                            self.assertEqual(row[f"keep_{grp}"], Sp.BEHAVIOR_NA)
                    base_old = sum(r["old_rule_hit_A"] for r in sub) / len(sub)
                    for grp in ("B", "C", "D"):
                        diff = sum(r[f"old_rule_hit_{grp}"] for r in sub) / len(sub) - base_old
                        self.assertAlmostEqual(row[f"extra_old_rule_{grp}"], diff, places=12)
                        self.assertAlmostEqual(row[f"extra_old_rule_{grp}_pp"], 100.0 * diff, places=10)
        # 全 A 错误子集：覆盖率 0，keep 为 NA，旧规则率仍有原始分母
        na_row = scopes[("family_direction_distance", "structure|kv_to_number|d=256")]
        self.assertEqual(na_row["a_correct"], 0)
        self.assertEqual(na_row["coverage"], 0.0)
        self.assertEqual(na_row["keep_B"], Sp.BEHAVIOR_NA)
        self.assertEqual(na_row["keep_C"], Sp.BEHAVIOR_NA)
        self.assertEqual(na_row["keep_D"], Sp.BEHAVIOR_NA)
        self.assertEqual(na_row["old_rate_denominator"], 4)
        self.assertGreater(na_row["old_rule_rate_B"], 0.0)
        # A 组也命中旧规则时，额外旧规则率相对 A 基线（可降为负/零）
        a_old_row = scopes[("family_direction_distance", "language|en_to_zh|d=256")]
        self.assertEqual(a_old_row["old_rule_hits_A"], 1)
        self.assertAlmostEqual(
            a_old_row["extra_old_rule_B"],
            a_old_row["old_rule_rate_B"] - a_old_row["old_rule_rate_A"],
            places=12,
        )
        # 双向配对统计独立复算
        for d in Sp.BEHAVIOR_DISTANCES:
            item = rows["bidirectional"][f"d={d}"]
            task_map = {}
            for r in self.metric_rows:
                if r["d"] == d:
                    task_map.setdefault(r["task_id"], []).append(r)
            both_tasks = sorted(
                t for t, items in task_map.items() if all(x["correct_A"] == 1 for x in items)
            )
            self.assertEqual(item["a_both_correct_tasks"], both_tasks)
            self.assertEqual(item["a_both_correct_count"], len(both_tasks))
            self.assertEqual(item["n_tasks"], 12)
            self.assertAlmostEqual(item["a_both_correct_rate"], len(both_tasks) / 12, places=12)
            both_rows = [r for r in self.metric_rows if r["d"] == d and r["task_id"] in set(both_tasks)]
            for grp in ("B", "C", "D"):
                if both_rows:
                    want = sum(r[f"correct_{grp}"] for r in both_rows) / len(both_rows)
                    self.assertAlmostEqual(item[f"keep_{grp}_both_a_ok"], want, places=12)
                else:
                    self.assertEqual(item[f"keep_{grp}_both_a_ok"], Sp.BEHAVIOR_NA)
            b_row = scopes[("bidirectional", f"d={d}")]
            self.assertEqual(b_row["a_both_correct_tasks"], len(both_tasks))
            self.assertEqual(b_row["n_pairs_both_a_ok"], len(both_tasks))
        # 失败原因单列
        fail_all = [r for r in rows["failure_reasons"] if r["scope"] == "all"]
        self.assertTrue(any(r["reason"] == "old_rule_output" for r in fail_all))
        self.assertTrue(any(r["reason"] == "content_mismatch" for r in fail_all))
        for r in fail_all:
            sub = self.metric_rows
            want = sum(
                1 for x in sub
                if x[f"classification_{r['group']}"] == (
                    Sp.BEHAVIOR_OBEY_NEW if r["reason"] == "" else
                    (Sp.BEHAVIOR_HIT_OLD if r["reason"] == "old_rule_output" else Sp.BEHAVIOR_OTHER_ERROR)
                )
            )
            if r["reason"] == "old_rule_output":
                self.assertEqual(r["count"], want)
        # 所有 A 失败时双向条件保持率 NA
        all_wrong = []
        for row in self.metric_rows:
            new_row = dict(row)
            for grp in GROUPS:
                new_row[f"classification_{grp}"] = Sp.BEHAVIOR_OTHER_ERROR
                new_row[f"correct_{grp}"] = 0
                new_row[f"old_rule_hit_{grp}"] = 0
                new_row[f"failure_reason_{grp}"] = "content_mismatch"
            all_wrong.append(new_row)
        zero_summary = Sp.build_behavior_metrics(all_wrong, 0.001)
        for d in Sp.BEHAVIOR_DISTANCES:
            item = zero_summary["bidirectional"][f"d={d}"]
            self.assertEqual(item["a_both_correct_count"], 0)
            self.assertEqual(item["keep_B_both_a_ok"], Sp.BEHAVIOR_NA)
            self.assertEqual(item["keep_C_both_a_ok"], Sp.BEHAVIOR_NA)
            self.assertEqual(item["keep_D_both_a_ok"], Sp.BEHAVIOR_NA)

    def test_metrics_errors(self):
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_metrics(self.metric_rows[:-1], 0.001)
        bad = [dict(r) for r in self.metric_rows]
        bad[0]["classification_A"] = "bad"
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_metrics(bad, 0.001)
        bad = [dict(r) for r in self.metric_rows]
        idx = next(i for i, r in enumerate(bad) if r["correct_A"] == 1)
        bad[idx]["correct_A"] = 0
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_metrics(bad, 0.001)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_metrics(self.metric_rows, 0.0)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.build_behavior_metrics(self.metric_rows, float("nan"))

    def test_written_csv_columns_and_unique_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paired_path = tmp / "paired.csv"
            metrics_path = tmp / "metrics.csv"
            states_path = tmp / "states.csv"
            U.write_csv(paired_path, self.paired, Sp.BEHAVIOR_PAIRED_COLUMNS)
            U.write_csv(metrics_path, self.metric_rows, Sp.BEHAVIOR_METRICS_COLUMNS)
            U.write_csv(states_path, self.states, Sp.BEHAVIOR_STATE_COLUMNS)
            for path, expected in (
                (paired_path, Sp.BEHAVIOR_PAIRED_COLUMNS),
                (metrics_path, Sp.BEHAVIOR_METRICS_COLUMNS),
                (states_path, Sp.BEHAVIOR_STATE_COLUMNS),
            ):
                with open(path, encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle))
                self.assertEqual(header, expected)
            paired = Bm._read_csv_dicts(paired_path)
            states = Bm._read_csv_dicts(states_path)
            metrics = Bm._read_csv_dicts(metrics_path)
            self.assertEqual(len(paired), 48)
            self.assertEqual({r["case_id"] for r in paired}, set(self.by_id))
            self.assertEqual(len({r["case_id"] for r in paired}), 48)
            self.assertEqual(len(states), 38016)
            self.assertEqual(
                len({(r["case_id"], r["channel"], r["layer"], r["head"]) for r in states}),
                38016,
            )
            self.assertGreater(len(metrics), 0)
            for row in paired:
                for col in Sp.BEHAVIOR_PAIRED_COLUMNS:
                    self.assertIn(col, row)
            for row in self.groups:
                for col in Sp.BEHAVIOR_GROUP_COLUMNS:
                    self.assertIn(col, row)
            # CSV 回读布尔解析：字符串 "0"/"1" 与内存统计、双向明细一致
            self.assertFalse(Sp._behavior_flag("0", "x"))
            self.assertTrue(Sp._behavior_flag("1", "x"))
            self.assertTrue(Sp._behavior_flag("true", "x"))
            self.assertFalse(Sp._behavior_flag("false", "x"))
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp._behavior_flag("2", "x")
            # 用含 0/1 标记的合成行验证 CSV 回读与内存统计、双向明细一致
            pattern_path = tmp / "pattern_paired.csv"
            U.write_csv(pattern_path, self.metric_rows, Sp.BEHAVIOR_PAIRED_COLUMNS)
            pattern_csv = Bm._read_csv_dicts(pattern_path)
            csv_summary = Sp.build_behavior_metrics(pattern_csv, 0.001)
            self.assertEqual(csv_summary["bidirectional"], self.summary["bidirectional"])
            self.assertEqual(csv_summary["failure_reasons"], self.summary["failure_reasons"])
            saw_zero = False
            for item in csv_summary["bidirectional"].values():
                for tr in item["task_results"]:
                    for direction in tr["directions"]:
                        self.assertIn(direction["correct_A"], (0, 1))
                        if direction["correct_A"] == 0:
                            saw_zero = True
                        self.assertEqual(
                            direction["correct_A"],
                            int(direction["classification_A"] == Sp.BEHAVIOR_OBEY_NEW),
                        )
            self.assertTrue(saw_zero)
            # 测量校验接受 CSV 回读的 paired/states（字符串 "0"/"1" 统一按 _behavior_flag）
            csv_valid = Sp.validate_behavior_measurements(
                self.cases, self.groups, paired,
                Bm._read_csv_dicts(states_path),
            )
            self.assertEqual(csv_valid["n_paired_rows"], 48)
            self.assertEqual(csv_valid["n_state_records"], 38016)

    def test_state_summary_and_prior_reappearance(self):
        states = _state_rows_for_cases(self.cases)
        prior = {"EVICT": [(0, 0)], "RETRACT": [(0, 1)]}
        summary = Sp.summarize_behavior_states(states, self.cases, prior)
        self.assertEqual(len(summary["conditions"]), 12)
        self.assertEqual(summary["n_gdn_records"], 48 * 768)
        self.assertEqual(summary["n_conv_records"], 48 * 24)
        for cond in summary["conditions"]:
            self.assertEqual(cond["n_cases"], 4)
            self.assertEqual(cond["n_gdn_records"], 4 * 768)
            self.assertEqual(cond["n_conv_records"], 4 * 24)
            self.assertEqual(len(cond["top_heads"]), 39)
            self.assertEqual(cond["top_heads"][0]["layer"], 0)
            self.assertEqual(cond["top_heads"][0]["head"], 0)
            ranks = [h["rank"] for h in cond["top_heads"]]
            self.assertEqual(ranks, list(range(1, 40)))
            if cond["d"] == 256:
                self.assertEqual(cond["prior_overlap_count"], 2)
            else:
                self.assertEqual(cond["prior_overlap_count"], 1)
            self.assertEqual(cond["conv_top_layer_median_rel"], max(x["median_rel"] for x in cond["conv_layers"]))
        evict = summary["prior"]["kinds"]["EVICT"]
        retract = summary["prior"]["kinds"]["RETRACT"]
        union = summary["prior"]["union"]
        self.assertEqual(evict["reappeared_all12_count"], 1)
        self.assertEqual(retract["reappeared_all12_count"], 0)
        self.assertEqual(retract["reappeared_ge6_count"], 1)
        self.assertEqual(retract["max_slices"], 6)
        self.assertEqual(union["n_prior"], 2)
        self.assertEqual(union["reappeared_all12_count"], 1)
        presence = {}
        for cond in summary["conditions"]:
            for h in cond["top_heads"]:
                key = (h["layer"], h["head"])
                presence[key] = presence.get(key, 0) + 1
        self.assertEqual(summary["recurrence"]["n_heads_in_any_top39"], len(presence))
        self.assertEqual(
            summary["recurrence"]["n_heads_ge6"],
            sum(1 for c in presence.values() if c >= 6),
        )
        self.assertEqual(summary["recurrence"]["max_slices"], max(presence.values()))
        top = summary["recurrence"]["top_presence"][0]
        self.assertEqual((top["layer"], top["head"], top["slices"]), (0, 0, 12))
        self.assertEqual(presence[(0, 0)], 12)
        # 缺条件状态不能通过汇总
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.summarize_behavior_states(states[:-792], self.cases, prior)

    def test_load_prior_high_heads_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            d = run / "d"
            d.mkdir(parents=True)
            csv_path = d / "h_heads.csv"
            rows = [
                {"kind": "EVICT", "layer": "0", "head": "1", "raw_intersection_count": "10"},
                {"kind": "EVICT", "layer": "1", "head": "2", "raw_intersection_count": "9"},
                {"kind": "RETRACT", "layer": "0", "head": "1", "raw_intersection_count": "10"},
                {"kind": "RETRACT", "layer": "4", "head": "5", "raw_intersection_count": "10"},
            ]
            cols = ["kind", "raw_intersection_count", "layer", "head"]
            U.write_csv(csv_path, rows, cols)
            sha = U.sha256_file(csv_path)
            U.write_json(d / "decision.json", {
                "version": "R0-D0/v1", "decision": "skipped", "artifacts": {"h_heads.csv": sha},
                "h": {"task_count": 10},
            })
            U.write_json(d / "status.json", {"artifacts": {"h_heads.csv": sha}})
            info = Sp.load_prior_high_heads(run)
            self.assertEqual(info["task_count"], 10)
            self.assertEqual(info["counts"], {"EVICT": 1, "RETRACT": 2})
            self.assertEqual(info["union_count"], 2)
            self.assertEqual(info["sets"]["RETRACT"], [{"layer": 0, "head": 1}, {"layer": 4, "head": 5}])
            # 哈希不符
            rows[0]["raw_intersection_count"] = "8"
            U.write_csv(csv_path, rows, cols)
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.load_prior_high_heads(run)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Sp.SupplementBlockedError):
                Sp.load_prior_high_heads(Path(tmp))


class TestBehaviorSmokeAndReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.cases = [Sp.to_behavior_json_ready(c) for c in Sp.build_behavior_cases(cls.tok, seed=42)]
        cls.by_id = {c["case_id"]: c for c in cls.cases}
        cls.metric_rows = _synthetic_paired_rows(cls.cases)
        cls.summary = Sp.build_behavior_metrics(cls.metric_rows, 0.001)

    def test_smoke_and_budget(self):
        def fake_exec(model, tok, json_case, rope, info):
            texts = {
                "A": json_case["gold"], "B": json_case["gold"],
                "C": json_case["stale"], "D": "wrong",
            }
            return _fake_outcome(json_case, texts=texts, g=0.01)

        with patch.object(Sp, "_execute_behavior_case", side_effect=fake_exec):
            smoke = Sp.run_behavior_smoke(None, self.tok, self.cases, None, {})
        self.assertTrue(smoke["pass"])
        self.assertEqual(len(smoke["cases"]), 3)
        self.assertEqual(smoke["families"], ["format", "language", "structure"])
        self.assertEqual({r["family"] for r in smoke["cases"]}, {"language", "format", "structure"})
        self.assertEqual({r["d"] for r in smoke["cases"]}, {256, 2048})
        self.assertGreater(smoke["short_case_seconds"], 0.0)
        self.assertGreater(smoke["long_case_seconds"], 0.0)
        self.assertAlmostEqual(
            smoke["estimated_full_seconds"],
            24.0 * smoke["short_case_seconds"] + 24.0 * smoke["long_case_seconds"],
            places=9,
        )
        for row in smoke["cases"]:
            self.assertEqual(row["state_rows"], 792)
            self.assertEqual(row["states_gdn"], 768)
            self.assertEqual(row["states_conv"], 24)
            self.assertEqual(row["classification"]["B"], Sp.BEHAVIOR_OBEY_NEW)
            self.assertEqual(row["classification"]["C"], Sp.BEHAVIOR_HIT_OLD)
            self.assertEqual(row["classification"]["D"], Sp.BEHAVIOR_OTHER_ERROR)
        # 预算公式与错误
        a = {"budget": {"available_hours": 40.0}}
        b1 = {"timing": {"smoke_wall_seconds": 3600.0}}
        b2 = {"wall_seconds": 3600.0}
        b3 = {"wall_seconds": 3600.0}
        c = {"wall_seconds": 3600.0}
        position = {"wall_seconds": 600.0}
        b = Sp.assess_behavior_budget(
            a, b1, b2, b3, c, position, estimated_seconds=7200.0, smoke_seconds=120.0
        )
        # 4h(B1/B2/B3/C) + 600s(Position) + 120s(Behavior 冒烟) = 4.2h；剩余 35.8h
        self.assertAlmostEqual(b["remaining_hours"], 35.8, places=12)
        self.assertAlmostEqual(b["elapsed_hours"], 4.2, places=12)
        self.assertEqual(b["elapsed_breakdown_seconds"]["position_wall"], 600.0)
        self.assertEqual(b["elapsed_breakdown_seconds"]["behavior_smoke"], 120.0)
        self.assertAlmostEqual(b["estimated_full_hours"], 2.0, places=12)
        self.assertTrue(b["fits_budget"])
        # 恰好计一次 Position 与 Behavior 冒烟：7h 可用 - (4h+1h+1h) = 1h == 估计 1h
        a_fit = {"budget": {"available_hours": 7.0}}
        position_fit = {"wall_seconds": 3600.0}
        b = Sp.assess_behavior_budget(
            a_fit, b1, b2, b3, c, position_fit, estimated_seconds=3600.0, smoke_seconds=3600.0
        )
        self.assertAlmostEqual(b["elapsed_hours"], 6.0, places=12)
        self.assertAlmostEqual(b["remaining_hours"], 1.0, places=12)
        self.assertTrue(b["fits_budget"])
        b = Sp.assess_behavior_budget(
            {"budget": {"available_hours": 6.9}}, b1, b2, b3, c, position_fit,
            estimated_seconds=3600.0, smoke_seconds=3600.0,
        )
        self.assertAlmostEqual(b["remaining_hours"], 0.9, places=12)
        self.assertFalse(b["fits_budget"])
        b = Sp.assess_behavior_budget({"budget": {"available_hours": 5.0}}, b1, b2, b3, c, position, 7200.0, 120.0)
        self.assertFalse(b["fits_budget"])
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.assess_behavior_budget(a, b1, {"wall_seconds": float("nan")}, b3, c, position, 7200.0, 120.0)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.assess_behavior_budget(a, b1, b2, b3, c, {"wall_seconds": float("nan")}, 7200.0, 120.0)
        with self.assertRaises(Sp.SupplementInvalidError):
            Sp.assess_behavior_budget(a, b1, b2, b3, c, position, -1.0, 120.0)
        # 冒烟失败在状态写入时记 invalid
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("history\n")
            pre = {"config_path": "unused", "manifest": {"seed": 42, "env": {}, "config": {}}, "a_ref": {}}
            smoke_bad = {
                "pass": False, "cases": [{"elapsed_s": 1.0}],
                "short_case_seconds": 1.0, "long_case_seconds": 2.0,
                "estimated_full_seconds": 72.0,
            }
            with (
                patch.multiple(Bm, preflight_a=Mock(return_value=pre),
                               validate_b1=Mock(return_value={"tau_kl": 0.001}),
                               validate_b2=Mock()),
                patch.object(Sp, "_behavior_input_hashes", return_value={}),
                patch.object(Sp, "_report_precheck", return_value={"sha256": "x"}),
                patch.object(Sp, "load_prior_high_heads", return_value={"sets": {}, "counts": {}}),
                patch.object(Sp, "verify_behavior_scoring_examples", return_value={"pass": True, "mismatches": [], "examples_checked": 1}),
                patch.object(Sp.ModelConfig, "load"),
                patch.multiple(Sp.R, load=Mock(return_value=(None, self.tok)), describe=Mock(return_value={}), rope_spec=Mock()),
                patch.object(Sp, "build_behavior_manifest", return_value={"seed": 42}),
                patch.object(Sp, "run_behavior_smoke", return_value=smoke_bad),
                patch.object(Sp, "_read_behavior_budget") as budget_mock,
                patch.object(Sp, "_execute_behavior_case") as exec_mock,
                self.assertRaises(Sp.SupplementInvalidError),
            ):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            budget_mock.assert_not_called()
            exec_mock.assert_not_called()
            status = U.read_json(run / "supplement/behavior/status.json")
            self.assertEqual(status["status"], "invalid")
            self.assertEqual(status["measurement_status"], "invalid")
            self.assertEqual(status["report_status"], "not_started")
            self.assertEqual(status["stage"], "smoke")
            self.assertEqual(status["smoke"], smoke_bad)
            self.assertEqual((run / "report.md").read_text(), "history\n")
            self.assertTrue((run / "supplement/behavior/cases.jsonl").exists())
            self.assertTrue((run / "supplement/behavior/manifest.json").exists())

    def test_smoke_allows_negative_restore_delta(self):
        def fake_exec(model, tok, json_case, rope, info):
            text = {grp: json_case["gold"] for grp in GROUPS}
            diag = {"kl_D_to_add": 0.001, "kl_A_to_add": 0.002, "kv_restore_delta": -0.01}
            return _fake_outcome(json_case, texts=text, g=-0.01, diagnostics=diag)

        with patch.object(Sp, "_execute_behavior_case", side_effect=fake_exec):
            smoke = Sp.run_behavior_smoke(None, self.tok, self.cases, None, {})
        self.assertTrue(smoke["pass"])
        for row in smoke["cases"]:
            self.assertLess(row["kl"]["D"] - row["kl"]["C"], 0.0)
            self.assertTrue(row["checks"]["nonnegative_additive_kl"])
            self.assertTrue(row["checks"]["finite_restore_delta"])
            self.assertTrue(row["checks"]["restore_delta_consistent"])

    def test_read_behavior_budget_includes_position_and_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            files = {
                "a/status.json": {"budget": {"available_hours": 40.0}},
                "b/smoke/status.json": {"timing": {"smoke_wall_seconds": 3600.0}},
                "b/matrix/status.json": {"wall_seconds": 3600.0},
                "b/distance/status.json": {"wall_seconds": 3600.0},
                "c/status.json": {"wall_seconds": 3600.0},
            }
            for rel, payload in files.items():
                path = run / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                U.write_json(path, payload)
            with self.assertRaises(Sp.SupplementBlockedError):
                Sp._read_behavior_budget(run, 3600.0, 600.0)
            U.write_json(run / "supplement/position/status.json", {"wall_seconds": 1800.0})
            budget = Sp._read_behavior_budget(run, 3600.0, 600.0)
            self.assertAlmostEqual(budget["elapsed_hours"], (4 * 3600.0 + 1800.0 + 600.0) / 3600.0)
            self.assertEqual(budget["elapsed_breakdown_seconds"]["position_wall"], 1800.0)
            self.assertEqual(budget["elapsed_breakdown_seconds"]["behavior_smoke"], 600.0)
            self.assertAlmostEqual(budget["remaining_hours"], 40.0 - budget["elapsed_hours"])

    def test_budget_failure_is_blocked_and_preserves_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("history\n")
            pre = {"config_path": "unused", "manifest": {"seed": 42, "env": {}, "config": {}}, "a_ref": {}}
            smoke = {
                "pass": True, "cases": [{"elapsed_s": 1.0}],
                "short_case_seconds": 1.0, "long_case_seconds": 2.0,
                "estimated_full_seconds": 72.0,
            }
            budget = {"fits_budget": False, "remaining_hours": 0.0, "estimated_full_hours": 1.0}
            with (
                patch.multiple(Bm, preflight_a=Mock(return_value=pre),
                               validate_b1=Mock(return_value={"tau_kl": 0.001}),
                               validate_b2=Mock()),
                patch.object(Sp, "_behavior_input_hashes", return_value={}),
                patch.object(Sp, "_report_precheck", return_value={"sha256": "x"}),
                patch.object(Sp, "load_prior_high_heads", return_value={"sets": {}, "counts": {}}),
                patch.object(Sp, "verify_behavior_scoring_examples", return_value={"pass": True, "mismatches": [], "examples_checked": 1}),
                patch.object(Sp.ModelConfig, "load"),
                patch.multiple(Sp.R, load=Mock(return_value=(None, self.tok)), describe=Mock(return_value={}), rope_spec=Mock()),
                patch.object(Sp, "build_behavior_manifest", return_value={"seed": 42}),
                patch.object(Sp, "run_behavior_smoke", return_value=smoke),
                patch.object(Sp, "_read_behavior_budget", return_value=budget),
                patch.object(Sp, "_execute_behavior_case") as exec_mock,
                self.assertRaises(Sp.SupplementBlockedError),
            ):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            exec_mock.assert_not_called()
            out = run / "supplement/behavior"
            status = U.read_json(out / "status.json")
            self.assertEqual(status["status"], "blocked")
            self.assertEqual(status["measurement_status"], "blocked")
            self.assertEqual(status["report_status"], "not_started")
            self.assertEqual(status["stage"], "budget")
            self.assertEqual(status["budget"], budget)
            self.assertEqual((run / "report.md").read_text(), "history\n")
            before = {p.name: U.sha256_file(p) for p in out.iterdir()}
            self.assertEqual(set(before), {"cases.jsonl", "manifest.json", "status.json"})
            with self.assertRaisesRegex(Sp.SupplementError, "拒绝覆盖"):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            self.assertEqual(before, {p.name: U.sha256_file(p) for p in out.iterdir()})

    def _manifest_fixture(self, run: Path):
        report_pre = Sp._report_precheck(run, Sp.BEHAVIOR_REPORT_HEADING)
        inputs = {rel: "0" * 64 for rel in Sp.BEHAVIOR_REQUIRED_INPUTS}
        task = Sp.BEHAVIOR_TASKS[0]
        directions = []
        for direction, old_rule, new_rule in Sp._behavior_direction_pairs(task):
            directions.append({
                "direction": direction, "old_rule": old_rule, "new_rule": new_rule,
                "gold": task["canonical_by_rule"][new_rule],
                "stale": task["canonical_by_rule"][old_rule],
                "scoring": Sp.expected_behavior_scoring(task, direction),
            })
        manifest = {
            "version": Sp.BEHAVIOR_VERSION,
            "batch": Sp.BEHAVIOR_BATCH,
            "run_id": run.name,
            "seed": 42,
            "tau_kl_frozen": 0.001,
            "tau_head_count": 768,
            "undetermined_heads": [],
            "inputs": inputs,
            "model": {
                "hf_id": "models/qwen35-4b", "tokenizer_class": "Tokenizer",
                "device": "cuda:0", "attn_implementation": "sdpa",
                "revision": {"revision": "rev"},
            },
            "design": {
                "tasks": [{
                    "task_id": task["task_id"], "family": task["family"],
                    "content_id": task["content_id"], "directions": directions,
                }],
                "scoring": {
                    "version": Sp.BEHAVIOR_SCORING_VERSION,
                    "categories": list(Sp.BEHAVIOR_CLASSIFICATIONS),
                },
                "prior_high_heads": {
                    "task_count": 10, "raw_intersection_threshold": 10,
                    "counts": {"EVICT": 19, "RETRACT": 21}, "union_count": 30,
                },
            },
            "report_pre_append": report_pre,
        }
        state_summary = {
            "conditions": [{
                "key": "language|en_to_zh|d=256", "n_cases": 4,
                "n_gdn_records": 3072, "n_conv_records": 96,
                "gdn_rel_median": 0.1, "conv_rel_median": 0.2,
                "conv_top_layer": 0, "conv_top_layer_median_rel": 0.3,
                "prior_overlap_count": 1, "prior_evict_overlap_count": 1,
                "prior_retract_overlap_count": 0,
            }],
            "prior": {
                "kinds": {
                    "EVICT": {
                        "n_prior": 1, "reappeared_any_count": 1,
                        "reappeared_ge6_count": 0, "reappeared_all12_count": 0,
                        "max_slices": 1,
                        "by_head": [{"layer": 0, "head": 0, "slices": 1, "conditions": ["c"]}],
                    },
                    "RETRACT": {
                        "n_prior": 1, "reappeared_any_count": 0,
                        "reappeared_ge6_count": 0, "reappeared_all12_count": 0,
                        "max_slices": 0, "by_head": [{"layer": 0, "head": 1, "slices": 0, "conditions": []}],
                    },
                },
                "union": {
                    "n_prior": 2, "reappeared_any_count": 1,
                    "reappeared_ge6_count": 0, "reappeared_all12_count": 0,
                    "max_slices": 1,
                    "by_head": [{"layer": 0, "head": 0, "slices": 1, "conditions": ["c"]}],
                },
            },
            "recurrence": {
                "n_heads_in_any_top39": 1, "min_slices": 6,
                "n_heads_ge6": 0, "n_heads_all12": 0, "max_slices": 1,
            },
        }
        status = {
            "status": "pass",
            "counts": {
                "actual_cases": 48, "actual_group_records": 192,
                "actual_paired_rows": 48, "actual_pairs": 24,
                "actual_state_records": 38016,
            },
            "checks": {
                "case_structure": True, "scoring_rules": True,
                "measurement_validation": True, "state_validation": True,
            },
            "scoring_examples": {"pass": True, "examples_checked": 10, "mismatches": []},
            "artifacts": {
                "cases.jsonl": "a" * 64, "manifest.json": "b" * 64,
                "groups.jsonl": "c" * 64, "paired.csv": "d" * 64,
                "metrics.csv": "e" * 64, "states.csv": "f" * 64,
            },
            "smoke": {
                "cases": [{
                    "case_id": "bh00-en_to_zh-d256", "label": "short_d256",
                    "family": "language", "d": 256, "elapsed_s": 1.0,
                    "pass": True, "state_rows": 792,
                    "classification": {"A": "obey_new", "B": "obey_new", "C": "obey_new", "D": "obey_new"},
                    "kl": {"A": 0.0, "B": 0.07, "C": 0.2, "D": 0.21},
                }],
                "short_case_seconds": 1.0, "long_case_seconds": 2.0,
            },
            "budget": {
                "estimated_full_seconds": 72.0,
                "estimated_full_hours": 72.0 / 3600.0,
                "remaining_hours": 36.0,
                "fits_budget": True,
            },
            "batch_seconds": 10.0,
            "wall_seconds": 12.0,
            "failures": [],
        }
        return manifest, status, state_summary

    def test_append_only_duplicate_and_changed_report_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            old = "# report\n\nold history\n<!-- begin:A -->\nA\n<!-- end:A -->\n"
            (run / "report.md").write_text(old, encoding="utf-8")
            out = run / "supplement/behavior"
            out.mkdir(parents=True)
            (out / "status.json").write_text("{}\n", encoding="utf-8")
            manifest, status, state_summary = self._manifest_fixture(run)
            info = Sp.append_behavior_report(run, manifest, status, self.summary, state_summary)
            text = (run / "report.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith(old))
            self.assertIn(Sp.BEHAVIOR_REPORT_HEADING, text)
            self.assertIn("### 4. 按类别、方向、距离的行为结果", text)
            self.assertIn("### 5. 双向配对任务结果", text)
            self.assertIn("### 7. 状态归约与先前高排名头重复性", text)
            self.assertIn("### 10. 产物与哈希", text)
            self.assertEqual(info["old_sha256"], hashlib.sha256(old.encode()).hexdigest())
            self.assertEqual(info["new_sha256"], U.sha256_file(run / "report.md"))
            self.assertIn(U.sha256_file(out / "status.json"), text)
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.append_behavior_report(run, manifest, status, self.summary, state_summary)
            self.assertEqual(text, (run / "report.md").read_text(encoding="utf-8"))
        # 报告冻结后变化
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("old\n", encoding="utf-8")
            manifest, status, state_summary = self._manifest_fixture(run)
            (run / "report.md").write_text("changed\n", encoding="utf-8")
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.append_behavior_report(run, manifest, status, self.summary, state_summary)

    def test_report_precheck_and_missing_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "report.md").write_text("old\n" + Sp.BEHAVIOR_REPORT_HEADING + "\n", encoding="utf-8")
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp._report_precheck(run, Sp.BEHAVIOR_REPORT_HEADING)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Sp.SupplementBlockedError):
                Sp._report_precheck(Path(tmp), Sp.BEHAVIOR_REPORT_HEADING)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Bm.PreflightError):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            out = Path(tmp) / "supplement/behavior"
            status = U.read_json(out / "status.json")
            self.assertEqual(status["status"], "blocked")
            self.assertEqual(status["measurement_status"], "blocked")
            self.assertEqual(status["report_status"], "not_started")
            self.assertEqual(status["stage"], "preflight")
            self.assertIn("a/status.json", status["failures"][0])
            self.assertFalse((out / "cases.jsonl").exists())
            self.assertFalse((out / "manifest.json").exists())

    def test_refuse_existing_output_and_bad_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            out = run / "supplement/behavior"
            out.mkdir(parents=True)
            target = out / "status.json"
            target.write_text("existing\n", encoding="utf-8")
            with self.assertRaises(Sp.SupplementError):
                Sp.run_behavior(str(run), str(fixtures.RESEARCH_ROOT), seed=42)
            self.assertEqual(target.read_text(encoding="utf-8"), "existing\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Sp.SupplementInvalidError):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT), seed=7)

    def test_measurement_failure_records_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            report = run / "report.md"
            report.write_text("history\n")
            pre = {"config_path": "unused", "manifest": {"seed": 42, "env": {}, "config": {}}, "a_ref": {}}
            smoke = {
                "pass": True, "cases": [{"elapsed_s": 1.0}],
                "short_case_seconds": 1.0, "long_case_seconds": 2.0,
                "estimated_full_seconds": 72.0,
            }
            budget = {"fits_budget": True, "remaining_hours": 36.0, "estimated_full_hours": 0.02}
            with (
                patch.multiple(Bm, preflight_a=Mock(return_value=pre),
                               validate_b1=Mock(return_value={"tau_kl": 0.001}),
                               validate_b2=Mock()),
                patch.object(Sp, "_behavior_input_hashes", return_value={}),
                patch.object(Sp, "_report_precheck", return_value={"sha256": "x"}),
                patch.object(Sp, "load_prior_high_heads", return_value={"sets": {}, "counts": {}}),
                patch.object(Sp, "verify_behavior_scoring_examples", return_value={"pass": True, "mismatches": [], "examples_checked": 1}),
                patch.object(Sp.ModelConfig, "load"),
                patch.multiple(Sp.R, load=Mock(return_value=(None, self.tok)), describe=Mock(return_value={}), rope_spec=Mock()),
                patch.object(Sp, "build_behavior_manifest", return_value={"seed": 42}),
                patch.object(Sp, "run_behavior_smoke", return_value=smoke),
                patch.object(Sp, "_read_behavior_budget", return_value=budget),
                patch.object(Sp, "_execute_behavior_case", side_effect=RuntimeError("boom")),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            out = run / "supplement/behavior"
            status = U.read_json(out / "status.json")
            self.assertEqual(status["status"], "invalid")
            self.assertEqual(status["measurement_status"], "invalid")
            self.assertEqual(status["report_status"], "not_started")
            self.assertEqual(status["stage"], "measurement")
            self.assertIn("boom", status["failures"][0])
            self.assertEqual((run / "report.md").read_text(), "history\n")
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["cases.jsonl", "manifest.json", "status.json"],
            )

    def test_report_failure_does_not_publish_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            report = run / "report.md"
            report.write_text("history\n")
            manifest, status, state_summary = self._manifest_fixture(run)
            path = run / "supplement/behavior/status.json"

            def fail_format(*args):
                pending = U.read_json(path)
                self.assertEqual(pending["status"], "pending")
                self.assertEqual(pending["report_status"], "pending")
                raise KeyError("paired_rows")

            with (
                patch.object(Sp, "_measure_behavior", return_value=(manifest, status, self.summary, state_summary)),
                patch.object(Sp, "_format_behavior_report", side_effect=fail_format),
                self.assertRaisesRegex(KeyError, "paired_rows"),
            ):
                Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT))
            failed = U.read_json(path)
            self.assertEqual(failed["status"], "invalid")
            self.assertEqual(failed["measurement_status"], "pass")
            self.assertEqual(failed["report_status"], "failed")
            self.assertIn("paired_rows", failed["failures"][0])
            self.assertEqual(failed["artifacts"], status["artifacts"])
            self.assertEqual(report.read_text(), "history\n")

    def test_report_references_final_status_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            report = run / "report.md"
            report.write_text("history\n")
            manifest, status, state_summary = self._manifest_fixture(run)
            with patch.object(Sp, "_measure_behavior", return_value=(manifest, status, self.summary, state_summary)):
                self.assertEqual(Sp.run_behavior(tmp, str(fixtures.RESEARCH_ROOT)), 0)
            path = run / "supplement/behavior/status.json"
            final = U.read_json(path)
            self.assertEqual(final["status"], "pass")
            self.assertEqual(final["measurement_status"], "pass")
            self.assertEqual(final["report_status"], "complete")
            self.assertIn(U.sha256_file(path), report.read_text())
            self.assertTrue(report.read_text().startswith("history\n"))


if __name__ == "__main__":
    unittest.main()
