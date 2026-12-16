"""Unit tests for frozen R0 scoring reuse."""

from __future__ import annotations

import copy
import unittest

from noa_r0 import supplement as r0_supplement

from r1_eval import scoring
from r1_eval.constants import EXPECTED_BEHAVIOR_CASES, EXPECTED_C_CASES, EXPECTED_CASE_IDS
from r1_eval.errors import EvalInvalidError

GROUPS = ("A", "B", "C", "D")


def _behavior_case(task_id: str, direction: str, pair_id: str) -> dict:
    task = r0_supplement.BEHAVIOR_TASK_BY_ID[task_id]
    scoring_spec = r0_supplement._behavior_scoring_for_case(task, direction)
    old_rule = scoring_spec["old"]["rule_id"]
    new_rule = scoring_spec["new"]["rule_id"]
    return {
        "case_id": f"{task_id}-{direction}-d256",
        "task_id": task_id,
        "kind": "BEHAVIOR",
        "direction": direction,
        "family": task["family"],
        "pair_id": pair_id,
        "delta": 128,
        "d": 256,
        "position": "behavior",
        "split": "explore",
        "gold": task["canonical_by_rule"][new_rule],
        "stale": task["canonical_by_rule"][old_rule],
        "scoring": scoring_spec,
    }


def _group_row(cid: str, group: str, text: str) -> dict:
    return {
        "case_id": cid,
        "group": group,
        "mode": "generate",
        "generated": True,
        "eos_hit": True,
        "stop_reason": "eos",
        "generated_tokens": 2,
        "answer_tokens": 1,
        "text": text,
    }


def _synthetic_all_cases():
    raw = {}
    for cid in EXPECTED_CASE_IDS:
        if cid in EXPECTED_BEHAVIOR_CASES:
            if cid == "bh00-en_to_zh-d256":
                raw[cid] = _behavior_case("bh00", "en_to_zh", "bh00-d256")
            elif cid == "bh00-zh_to_en-d256":
                raw[cid] = _behavior_case("bh00", "zh_to_en", "bh00-d256")
            elif cid == "bh06-bare_to_json-d256":
                raw[cid] = _behavior_case("bh06", "bare_to_json", "bh06-d256")
            elif cid == "bh06-json_to_bare-d256":
                raw[cid] = _behavior_case("bh06", "json_to_bare", "bh06-d256")
            elif cid == "bh08-number_to_kv-d256":
                raw[cid] = _behavior_case("bh08", "number_to_kv", "bh08-d256")
            else:
                raw[cid] = _behavior_case("bh08", "kv_to_number", "bh08-d256")
        elif cid == "c-b7dbcd97f43c8734":
            raw[cid] = {
                "case_id": cid, "task_id": "Nicoretti__crc-153",
                "kind": "RETRACT", "delta": 450, "d": 1667, "position": "front",
                "split": "explore", "family": "config_value", "answer_type": "literal",
                "gold": "digest() is stable!", "stale": "digest() is not stable!",
            }
        elif cid == "c-285531f1a59bcb6d":
            raw[cid] = {
                "case_id": cid, "task_id": "asottile__pyupgrade-146",
                "kind": "EVICT", "delta": 131, "d": 1797, "position": "front",
                "split": "explore", "family": "other", "answer_type": "literal",
                "gold": "syntax error (EOF in multi-line string)", "stale": None,
            }
        else:
            raw[cid] = {
                "case_id": cid, "task_id": "t04", "kind": "RETRACT",
                "delta": 64, "d": 896, "position": "front", "split": "explore",
                "family": "tests",
            }
    groups = []
    for cid, case in raw.items():
        if cid in EXPECTED_BEHAVIOR_CASES:
            texts = {"A": case["gold"], "B": case["gold"], "C": case["gold"], "D": case["stale"]}
            if cid == "bh06-bare_to_json-d256":
                texts["D"] = "The answer is PASS"  # extra_text -> other_error
        elif cid == "c-b7dbcd97f43c8734":
            texts = {"A": case["gold"], "B": case["gold"], "C": "wrong", "D": case["stale"]}
        elif cid == "c-285531f1a59bcb6d":
            texts = {
                "A": "wrong", "B": case["gold"], "C": case["gold"],
                "D": "stale text",
            }
        else:
            texts = {g: "" for g in GROUPS}
        for g in GROUPS:
            if cid in EXPECTED_C_CASES or cid in EXPECTED_BEHAVIOR_CASES:
                groups.append(_group_row(cid, g, texts[g]))
            else:
                groups.append({
                    "case_id": cid, "group": g, "mode": "probe",
                    "generated": False, "eos_hit": False, "stop_reason": "",
                    "generated_tokens": 0, "answer_tokens": 0, "text": "",
                })
    paired = [{"case_id": cid, "_source_batch": "batch"} for cid in raw]
    return raw, groups, paired


class ScoringTests(unittest.TestCase):
    def test_r0_scoring_examples(self):
        res = scoring.run_r0_scoring_selfcheck()
        self.assertTrue(res["verify_scoring_example"]["pass"])
        self.assertTrue(res["verify_behavior_scoring_examples"]["pass"])
        self.assertEqual(res["verify_behavior_scoring_examples"]["mismatches"], [])

    def test_behavior_and_c_scoring_with_frozen_rules(self):
        raw, groups, paired = _synthetic_all_cases()
        out = scoring.build_scored_outputs(raw, groups, paired)
        b = out["behavior_summary"]
        self.assertEqual(b["n_cases"], 6)
        self.assertEqual(b["n_pairs"], 3)
        self.assertEqual(b["groups"]["A"]["obey_new"], 6)
        self.assertEqual(b["groups"]["B"]["obey_new"], 6)
        self.assertEqual(b["groups"]["C"]["obey_new"], 6)
        self.assertEqual(b["groups"]["D"]["hit_old"], 5)
        self.assertEqual(b["groups"]["D"]["other_error"], 1)
        self.assertEqual(
            b["groups"]["D"]["failure_reason_counts"],
            {"extra_text": 1, "old_rule_output": 5},
        )
        self.assertEqual(b["groups"]["A"]["eos_hit"], 6)
        self.assertEqual(b["pair_summary"]["A"]["both_obey_new_count"], 3)
        self.assertEqual(b["pair_summary"]["D"]["both_obey_new_count"], 0)
        # D texts are stale values which differ between opposite directions here.
        self.assertEqual(b["pair_summary"]["A"]["raw_text_equal_count"], 0)
        for pair in b["pairs"]:
            self.assertEqual(pair["n_cases"], 2)
            self.assertEqual(set(pair["by_group"]), set(GROUPS))

        c = out["c_summary"]
        self.assertEqual(c["n_cases"], 2)
        self.assertFalse(c["semantic_effect_estimate"]["estimated"])
        cond = c["conditional_on_A_correct"]
        self.assertEqual(cond["a_correct_numerator"], 1)
        self.assertEqual(cond["a_correct_denominator"], 2)
        self.assertEqual(cond["keep_gold_by_group"]["A"]["numerator"], 1)
        self.assertEqual(cond["keep_gold_by_group"]["A"]["denominator"], 1)
        # c-b7... A is correct: B correct, C wrong, D stale; c-285 A wrong excluded.
        self.assertEqual(cond["keep_gold_by_group"]["B"]["rate"], 1.0)
        self.assertEqual(cond["keep_gold_by_group"]["C"]["rate"], 0.0)
        self.assertEqual(cond["keep_gold_by_group"]["D"]["rate"], 0.0)
        # EVICT stale_hit must remain None; RETRACT stale_hit defined.
        c_map = {x["case_id"]: x for x in c["cases"]}
        self.assertIsNone(c_map["c-285531f1a59bcb6d"]["by_group"]["A"]["c_stale_hit"])
        self.assertTrue(c_map["c-b7dbcd97f43c8734"]["by_group"]["D"]["c_stale_hit"])

        # Scored paired rows include typed per-group scoring fields.
        paired_map = {x["case_id"]: x for x in out["scored_paired"]}
        self.assertEqual(paired_map["bh00-en_to_zh-d256"]["correct_A"], 1)
        self.assertEqual(paired_map["bh00-en_to_zh-d256"]["old_rule_hit_D"], 1)
        self.assertEqual(paired_map["c-b7dbcd97f43c8734"]["correct_D"], 0)
        self.assertEqual(paired_map["c-b7dbcd97f43c8734"]["stale_hit_D"], 1)
        self.assertFalse(paired_map["m04-RETRACT-dx64-p128"]["scored"])

    def test_scoring_mismatch_and_generation_fields_rejected(self):
        raw, groups, _ = _synthetic_all_cases()
        bad = copy.deepcopy(raw["bh00-en_to_zh-d256"])
        bad["scoring"]["old"]["answers"] = ["blue"]
        group_map = {r["group"]: r for r in groups if r["case_id"] == bad["case_id"]}
        with self.assertRaises(EvalInvalidError):
            scoring.score_behavior_case(bad, group_map)

        raw_ok, groups_ok, _ = _synthetic_all_cases()
        gm = {r["group"]: r for r in groups_ok if r["case_id"] == "bh00-en_to_zh-d256"}
        gm_bad = {k: dict(v) for k, v in gm.items()}
        gm_bad["A"]["stop_reason"] = "max_new_tokens"
        with self.assertRaises(EvalInvalidError):
            scoring.score_behavior_case(raw_ok["bh00-en_to_zh-d256"], gm_bad)


if __name__ == "__main__":
    unittest.main()
