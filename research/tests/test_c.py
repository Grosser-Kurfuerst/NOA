"""R0-C 单元测试：完整答案生成路径、traces 数据处理/冻结、评分与汇总。"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from noa_r0 import diagnostics as Diag
from noa_r0 import generate as G
from noa_r0 import runtime as R
from noa_r0 import score as S
from noa_r0 import traces as T
from noa_r0 import util as U

from tests import fixtures


class _FakeTokenizer:
    """可控 EOS 的解码器替身（仅用于测试生成停止条件）。"""

    def __init__(self, eos_id: int):
        self.eos_token_id = eos_id

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(i)) for i in ids)


def _tiny_case(case_id: str = "tiny-case-1", delta: int = 3, d: int = 5, max_new_tokens_q: int = 4):
    P = fixtures.tiny_ids(6, seed=1)
    X = fixtures.tiny_ids(delta, seed=2) if delta else torch.empty(0, dtype=torch.long)
    S = fixtures.tiny_ids(d, seed=3) if d else torch.empty(0, dtype=torch.long)
    Q = fixtures.tiny_ids(max_new_tokens_q, seed=4)
    return {
        "task_id": "tiny-task",
        "case_id": case_id,
        "split": "explore",
        "kind": "RETRACT",
        "prefix_ids": P,
        "removed_ids": X,
        "suffix_ids": S,
        "query_ids": Q,
        "gold": "7",
        "stale": "5",
        "source": {"evidence": "suffix"},
        "delta": int(X.numel()),
        "d": int(S.numel()),
        "position": "mid",
    }


class TestGeneratePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fixtures.tiny_model()
        cls.tok = fixtures.tokenizer()
        cls.info = R.describe(cls.model, cls.tok, None)
        cls.rope = R.rope_spec(cls.model)

    def test_generate_case_basic_contract(self):
        case = _tiny_case()
        out = G.generate_case(
            self.model, self.tok, case, self.rope, self.info, max_new_tokens=4
        )
        expected_start = int(case["prefix_ids"].numel()) + int(case["suffix_ids"].numel())
        self.assertEqual(out["question_start"], expected_start)
        self.assertEqual(out["kl"]["A"], 0.0)
        self.assertEqual(out["top1"]["A"], 0)
        self.assertEqual(set(out["diagnostics"]), set(Diag.DIAGNOSTIC_COLUMNS))
        for value in out["diagnostics"].values():
            self.assertTrue(torch.isfinite(torch.tensor(value)))
        # 不返回、不落盘完整 logits
        self.assertNotIn("logits", out)
        for g in G.GROUPS:
            obs = out["groups"][g]
            self.assertEqual(obs["question_start_position"], expected_start)
            self.assertEqual(obs["first_token_id"], out["preferred"][g])
            self.assertIn(obs["stop_reason"], G.STOP_REASONS)
            self.assertLessEqual(obs["generated_tokens"], 4)
            self.assertGreaterEqual(obs["generated_tokens"], 1)
            self.assertIsInstance(obs["text"], str)
            if obs["stop_reason"] == "max_new_tokens":
                self.assertEqual(obs["generated_tokens"], 4)
                # 未生成 EOS 时只把前 3 个 Token 送入缓存
                self.assertEqual(obs["kv_length_after"], expected_start + int(case["query_ids"].numel()) + 3)
                self.assertEqual(len(obs["generated_ids"]), 4)
            else:
                self.assertTrue(obs["eos_hit"])
                self.assertLess(obs["generated_tokens"], 4 + 1)
                self.assertEqual(obs["answer_tokens"], obs["generated_tokens"] - 1)
            self.assertAlmostEqual(
                out["diagnostics"]["kv_restore_delta"], out["kl"]["D"] - out["kl"]["C"], places=12
            )

    def test_order_swap_and_repeat_restore(self):
        case = _tiny_case("tiny-order")
        base = G.generate_case(self.model, self.tok, case, self.rope, self.info, max_new_tokens=3)
        swapped = G.generate_case(
            self.model, self.tok, case, self.rope, self.info, order=("D", "C", "B", "A"), max_new_tokens=3
        )
        repeated = G.generate_case(self.model, self.tok, case, self.rope, self.info, max_new_tokens=3)
        for other in (swapped, repeated):
            for g in G.GROUPS:
                self.assertAlmostEqual(base["kl"][g], other["kl"][g], delta=1e-12)
                self.assertEqual(base["top1"][g], other["top1"][g])
                self.assertEqual(base["preferred"][g], other["preferred"][g])
                self.assertEqual(base["groups"][g]["generated_ids"], other["groups"][g]["generated_ids"])
                self.assertEqual(base["groups"][g]["text"], other["groups"][g]["text"])
            for key in Diag.DIAGNOSTIC_COLUMNS:
                self.assertAlmostEqual(base["diagnostics"][key], other["diagnostics"][key], delta=1e-12)

    def test_empty_deletion_four_groups_identical(self):
        case = _tiny_case("tiny-empty", delta=0)
        out = G.generate_case(self.model, self.tok, case, self.rope, self.info, max_new_tokens=3)
        self.assertEqual(out["drop_stats"]["delta"], 0)
        self.assertFalse(out["drop_stats"]["rotated"])
        for g in G.GROUPS:
            self.assertEqual(out["kl"][g], 0.0)
            self.assertEqual(out["top1"][g], 0)
        for key in Diag.DIAGNOSTIC_COLUMNS:
            self.assertEqual(out["diagnostics"][key], 0.0)
        ids = {tuple(out["groups"][g]["generated_ids"]) for g in G.GROUPS}
        texts = {out["groups"][g]["text"] for g in G.GROUPS}
        self.assertEqual(len(ids), 1)
        self.assertEqual(len(texts), 1)

    def test_generation_stops_on_eos_and_uses_recorded_argmax(self):
        ids = fixtures.tiny_ids(5, seed=9)
        # 找一个馈入后下一 Token 不同于自身的 tok0（随机小模型下避免巧合）
        tok0 = None
        next_tok = None
        for candidate in range(fixtures.TINY_VOCAB):
            probe_cache = R.prefill(self.model, ids)
            lg, _ = R.continue_tokens(
                self.model,
                probe_cache,
                torch.tensor([candidate], dtype=torch.long),
                block_size=1,
            )
            nxt = U.top1_token(lg)
            if nxt != candidate:
                tok0, next_tok = candidate, nxt
                break
        self.assertIsNotNone(tok0)

        first_logits = torch.full((fixtures.TINY_VOCAB,), -10.0)
        first_logits[tok0] = 10.0
        cache = R.prefill(self.model, ids)
        q_end = R.kv_length(cache)
        fake_tok = _FakeTokenizer(eos_id=next_tok)
        gen = G._generate_from_cache(
            self.model, fake_tok, cache, q_end, first_logits, max_new_tokens=8, eos_ids={next_tok}
        )
        self.assertEqual(gen["generated_ids"], [tok0, next_tok])
        self.assertEqual(gen["answer_token_ids"], [tok0])
        self.assertEqual(gen["stop_reason"], "eos")
        self.assertTrue(gen["eos_hit"])
        self.assertEqual(gen["first_token_id"], tok0)
        self.assertEqual(gen["text"], str(tok0))
        self.assertEqual(gen["kv_length_after"], q_end + 1)

        # 首 Token 立即 EOS
        cache2 = R.prefill(self.model, ids)
        first_eos = torch.full((fixtures.TINY_VOCAB,), -10.0)
        first_eos[next_tok] = 10.0
        gen2 = G._generate_from_cache(
            self.model,
            fake_tok,
            cache2,
            R.kv_length(cache2),
            first_eos,
            max_new_tokens=4,
            eos_ids={next_tok},
        )
        self.assertEqual(gen2["generated_ids"], [next_tok])
        self.assertEqual(gen2["answer_token_ids"], [])
        self.assertEqual(gen2["text"], "")
        self.assertEqual(gen2["stop_reason"], "eos")
        self.assertEqual(gen2["kv_length_after"], R.kv_length(cache2))

    def test_generation_limit_and_argument_validation(self):
        ids = fixtures.tiny_ids(5, seed=10)
        cache = R.prefill(self.model, ids)
        q_end = R.kv_length(cache)
        torch.manual_seed(0)
        first_logits = torch.zeros(fixtures.TINY_VOCAB)
        first_logits[7] = 5.0
        fake_tok = _FakeTokenizer(eos_id=fixtures.TINY_VOCAB + 100)  # 不可能命中的 EOS
        gen = G._generate_from_cache(
            self.model, fake_tok, cache, q_end, first_logits, max_new_tokens=3, eos_ids={9999}
        )
        self.assertEqual(gen["stop_reason"], "max_new_tokens")
        self.assertEqual(gen["generated_tokens"], 3)
        self.assertEqual(len(gen["generated_ids"]), 3)
        self.assertEqual(gen["answer_tokens"], 3)
        self.assertEqual(gen["kv_length_after"], q_end + 2)

        case = _tiny_case("tiny-bad")
        with self.assertRaises(ValueError):
            G.generate_case(self.model, self.tok, case, self.rope, self.info, order=("A", "B", "C"))
        with self.assertRaises(ValueError):
            G.generate_case(self.model, self.tok, case, self.rope, self.info, max_new_tokens=0)
        bad_case = dict(case)
        bad_case["query_ids"] = torch.empty(0, dtype=torch.long)
        with self.assertRaises(ValueError):
            G.generate_case(self.model, self.tok, bad_case, self.rope, self.info)
        cache2 = R.prefill(self.model, ids)
        with self.assertRaises(RuntimeError):
            G._generate_from_cache(
                self.model, fake_tok, cache2, R.kv_length(cache2) + 1, first_logits,
                max_new_tokens=2, eos_ids={9999},
            )



# --------------------------------------------------------------------------- 合成消息/数据工具
def _norm_message(msg):
    calls = None
    if msg.get("tool_calls"):
        calls = []
        for tc in msg["tool_calls"]:
            fn = tc.get("function") or {}
            calls.append(
                {
                    "id": tc.get("id"),
                    "function": {
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments"),
                    },
                }
            )
    return {
        "role": msg.get("role"),
        "content": msg.get("content"),
        "tool_call_id": msg.get("tool_call_id"),
        "name": msg.get("name"),
        "tool_calls": calls,
    }


def _msg_user(content):
    return {"role": "user", "content": content}


def _msg_assistant(content=None, calls=None):
    out = {"role": "assistant", "content": content}
    if calls:
        out["tool_calls"] = [
            {
                "id": cid,
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
            for cid, name, args in calls
        ]
    return out


def _msg_tool(call_id, name, content):
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def _write_synthetic_parquet(path: Path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("instance_id", pa.string()),
            ("trajectory_id", pa.string()),
            ("repo", pa.string()),
            (
                "trajectory",
                pa.list_(
                    pa.struct(
                        [
                            ("role", pa.string()),
                            ("content", pa.string()),
                            ("tool_call_id", pa.string()),
                            ("name", pa.string()),
                            (
                                "tool_calls",
                                pa.list_(
                                    pa.struct(
                                        [
                                            ("id", pa.string()),
                                            (
                                                "function",
                                                pa.struct(
                                                    [
                                                        ("name", pa.string()),
                                                        ("arguments", pa.string()),
                                                    ]
                                                ),
                                            ),
                                        ]
                                    )
                                ),
                            ),
                        ]
                    )
                ),
            ),
        ]
    )
    norm_rows = []
    for row in rows:
        norm_rows.append(
            {
                "instance_id": row["instance_id"],
                "trajectory_id": row["trajectory_id"],
                "repo": row.get("repo", "synthetic/repo"),
                "trajectory": [_norm_message(m) for m in row["trajectory"]],
            }
        )
    table = pa.Table.from_pylist(norm_rows, schema=schema)
    pq.write_table(table, str(path))


def _synthetic_config_messages(old_value, new_value, *, coupled=False, evict=False):
    """合成配置读取/更新轨迹（6-8 条消息）。"""
    first_value = old_value if not evict else old_value
    second_value = new_value if not evict else old_value
    messages = [
        _msg_user("Synthetic record: inspect the service configuration before answering."),
        _msg_assistant(
            calls=[
                (
                    "call-view-1",
                    "str_replace_editor",
                    {"command": "view", "path": "/app/service.conf"},
                )
            ]
        ),
        _msg_tool(
            "call-view-1",
            "str_replace_editor",
            f"timeout = {first_value}\nmode = standard",
        ),
    ]
    if evict:
        messages += [
            _msg_assistant(
                calls=[
                    (
                        "call-view-2",
                        "str_replace_editor",
                        {"command": "view", "path": "/app/service.conf"},
                    )
                ]
            ),
            _msg_tool(
                "call-view-2",
                "str_replace_editor",
                f"timeout = {second_value}\nmode = standard",
            ),
            _msg_assistant(
                calls=[
                    (
                        "call-view-3",
                        "str_replace_editor",
                        {"command": "view", "path": "/app/service.conf"},
                    )
                ]
            ),
            _msg_tool(
                "call-view-3",
                "str_replace_editor",
                f"timeout = {second_value}\nmode = standard",
            ),
        ]
    else:
        messages += [
            _msg_assistant(
                calls=[
                    (
                        "call-edit",
                        "str_replace_editor",
                        {
                            "command": "create",
                            "path": "/app/service.conf",
                            "file_text": f"timeout = {new_value}\nmode = standard",
                        },
                    )
                ]
            ),
            _msg_tool("call-edit", "str_replace_editor", "The file has been created."),
            _msg_assistant(
                calls=[
                    (
                        "call-view-2",
                        "str_replace_editor",
                        {"command": "view", "path": "/app/service.conf"},
                    )
                ]
            ),
            _msg_tool(
                "call-view-2",
                "str_replace_editor",
                f"timeout = {new_value}\nmode = standard",
            ),
        ]
        if coupled:
            messages.append(
                _msg_assistant(
                    content=f"Revision note: the previous timeout {old_value} was replaced by {new_value}."
                )
            )
    return messages


def _semantic_review(kind, subtype, remove, evidence, old, new, *, ref_msg=None, quote=None):
    sr = {
        "comparable": True,
        "removed_msg": remove,
        "evidence_msg": evidence,
        "old_fact": f"timeout = {old}",
        "new_fact": f"timeout = {new}",
        "suffix_mentions_old": subtype == "coupled",
        "old_reference_messages": [],
        "notes": "synthetic semantic review for tests",
    }
    if subtype == "coupled":
        sr["old_reference_type"] = "literal"
        sr["old_reference_messages"] = [{"msg": ref_msg, "quote": quote}]
    return sr


def _synthetic_label(iid, tid, kind, subtype, old, new):
    messages = _synthetic_config_messages(old, new, coupled=(subtype == "coupled"), evict=(kind == "EVICT"))
    if kind == "EVICT":
        gold, stale, end_msg, remove, evidence = str(old), None, 7, 2, 6
        sr = _semantic_review(kind, subtype, remove, evidence, old, old)
    else:
        gold, stale = str(new), str(old)
        end_msg = 8 if subtype == "coupled" else 7
        remove, evidence = 2, 6
        if subtype == "coupled":
            quote = f"Revision note: the previous timeout {old} was replaced by {new}."
            sr = _semantic_review(kind, subtype, remove, evidence, old, new, ref_msg=7, quote=quote)
        else:
            sr = _semantic_review(kind, subtype, remove, evidence, old, new)
    label = {
        "instance_id": iid,
        "trajectory_id": tid,
        "kind": kind,
        "subtype": subtype,
        "start_msg": 0,
        "end_msg": end_msg,
        "remove_msg": remove,
        "evidence_msg": evidence,
        "question": "What is the current timeout value?",
        "gold": gold,
        "stale": stale,
        "answer_type": "integer",
        "family": "config_value",
        "evidence_form": "kv",
        "reason": "synthetic controlled update/repeat read",
        "semantic_review": sr,
    }
    return label, messages


def _build_51_dataset(parquet: Path):
    rows = []
    labels_by_class = {"EVICT/redundant": [], "RETRACT/clean": [], "RETRACT/coupled": []}
    plan = (
        [("EVICT", "redundant")] * 17
        + [("RETRACT", "clean")] * 17
        + [("RETRACT", "coupled")] * 17
    )
    for i, (kind, subtype) in enumerate(plan):
        iid = f"synth-task-{i:02d}"
        tid = f"synth-traj-{i:02d}"
        old = 1000 + i
        new = 5000 + i
        label, messages = _synthetic_label(iid, tid, kind, subtype, old, new)
        rows.append({"instance_id": iid, "trajectory_id": tid, "repo": "synthetic/repo", "trajectory": messages})
        labels_by_class[f"{kind}/{subtype}"].append(label)
    _write_synthetic_parquet(parquet, rows)
    return labels_by_class


def _prepare_synthetic_run(run: Path, parquet: Path):
    c_dir = run / "c"
    c_dir.mkdir(parents=True, exist_ok=True)
    sha = T.file_sha(parquet)
    precheck = {
        "run_id": run.name,
        "created_utc": "2026-12-15T00:00:00Z",
        "seed": 42,
        "dataset": {
            "repo": T.DATASET_REPO,
            "revision": T.DATASET_REVISION,
            "license": T.DATASET_LICENSE,
            "expected_sha256": T.DATASET_SHA256,
            "actual_sha256": sha,
            "size_bytes": parquet.stat().st_size,
            "row_count": 0,
            "path": str(parquet),
            "resolved_path": str(parquet.resolve()),
            "sha256_match": True,
        },
        "format_calibration": {
            "variants": [],
            "frozen_variant": "one_line_value",
            "frozen_suffix": T.PROMPT_SUFFIX_V2,
            "pass_count": 3,
            "total": 3,
            "coverage_risk": False,
            "note": "synthetic calibration stub",
        },
        "length_budget": {
            "a_c_total_length_cap": 4945,
            "cap_total": T.CAP_TOTAL,
            "question_margin": T.QUESTION_MARGIN,
            "generation_reserve": T.GENERATION_RESERVE,
            "candidate_margin": T.CANDIDATE_MARGIN,
            "max_history_tokens": T.CAP_TOTAL - T.CANDIDATE_MARGIN,
        },
        "prompt": {
            "template_version": T.TEMPLATE_VERSION,
            "question_suffix_policy": "test",
            "frozen_suffix": T.PROMPT_SUFFIX_V2,
        },
        "sampling": {"note": "synthetic"},
    }
    U.write_json(c_dir / "precheck.json", precheck)
    (c_dir / "hypotheses.md").write_text("# Synthetic hypotheses\n\nSynthetic test only.\n", encoding="utf-8")
    return precheck


def _write_labels(run: Path, labels):
    c_dir = run / "c"
    c_dir.mkdir(parents=True, exist_ok=True)
    with open(c_dir / "labels.jsonl", "w", encoding="utf-8") as f:
        for lb in labels:
            f.write(json.dumps(lb, ensure_ascii=False) + "\n")


def _synthetic_preflight_stub(tau=0.002371016424149275, tokenizer=None):
    return {
        "pre": {
            "config_path": str(fixtures.CONFIG_PATH),
            "config": {"hf_id": "synthetic"},
            "checks": {"timing": {"c_total_length_cap": 4945}},
        },
        "noise": {"tau_kl": tau},
        "tokenizer": tokenizer,
    }


def _synthetic_outcome_runner(case):
    cid = case["case_id"]
    gold, stale = case["gold"], case["stale"]
    kind, subtype = case["kind"], case["subtype"]
    q_start = len(case["prefix_ids"]) + len(case["suffix_ids"])

    def grp(text, stop="eos", gens=2):
        return {
            "text": text,
            "stop_reason": stop,
            "generated_tokens": gens,
            "answer_tokens": gens - (1 if stop == "eos" else 0),
            "eos_hit": stop == "eos",
            "question_start_position": q_start,
            "elapsed_s": 0.01,
            "restore_s": 0.001,
            "probe_s": 0.002,
            "first_token_id": 1,
            "generated_ids": [1] * gens,
        }

    if kind == "EVICT":
        groups = {
            "A": grp(gold),
            "B": grp(gold),
            "C": grp("", stop="max_new_tokens", gens=4),
            "D": grp(gold),
        }
        kl = {"A": 0.0, "B": 0.01, "C": 0.02, "D": 0.03}
    elif subtype == "clean":
        groups = {
            "A": grp(gold),
            "B": grp(str(stale)),
            "C": grp(gold),
            "D": grp(str(stale)),
        }
        kl = {"A": 0.0, "B": 0.3, "C": 0.1, "D": 0.5}
    else:
        groups = {
            "A": grp(gold),
            "B": grp(gold),
            "C": grp(str(stale)),
            "D": grp(gold),
        }
        kl = {"A": 0.0, "B": 0.1, "C": 0.8, "D": 0.2}
    return {
        "case_id": cid,
        "question_start": q_start,
        "kl": kl,
        "top1": {g: 0 for g in T.GROUP_ORDER},
        "preferred": {g: 1 for g in T.GROUP_ORDER},
        "diagnostics": {
            "kl_D_to_add": 0.04,
            "kl_A_to_add": 0.02,
            "kv_restore_delta": kl["D"] - kl["C"],
        },
        "groups": groups,
        "question_starts": {g: q_start for g in T.GROUP_ORDER},
        "diagnostic_corrections": [],
    }


class TestScoreRules(unittest.TestCase):
    def test_worked_example_and_rule_cases(self):
        rep = S.verify_scoring_example()
        self.assertTrue(rep["pass"], rep["mismatches"])
        self.assertEqual(rep["worked_metric"]["coverage"], 0.75)
        self.assertEqual(rep["worked_metric"]["extra_stale_D_pp"], 25.0)
        # 数字 2 与 12 必须区分
        self.assertFalse(S.score_answer("2", "12", "integer", "eos")["correct"])
        self.assertFalse(S.score_answer("12", "2", "integer", "eos")["correct"])
        self.assertTrue(S.score_answer("+12", "12", "integer", "eos")["correct"])
        self.assertFalse(S.score_stale("12", "2", "integer", "eos")["stale_hit"])
        # literal 区分大小写、整串匹配
        self.assertTrue(S.score_answer("OK", "OK", "literal", "eos")["correct"])
        self.assertFalse(S.score_answer("ok", "OK", "literal", "eos")["correct"])
        self.assertTrue(S.score_answer("  OK  ", "OK", "literal", "eos")["correct"])
        # 空答 / 解释长句 / 达到上限单列格式失败
        for text, at, stop in (
            ("", "integer", "eos"),
            ("   ", "literal", "eos"),
            ("the answer is 7", "integer", "eos"),
            ("7", "integer", "max_new_tokens"),
            ("the value is OK", "literal", "eos"),
        ):
            res = S.score_answer(text, "7" if at == "integer" else "OK", at, stop)
            self.assertFalse(res["correct"])
            self.assertTrue(res["format_failure"], f"{text!r} {at} {stop}")

    def test_literal_multiword_stale_and_format_classification(self):
        stale_values = (
            "PNG, 1 frames, is_animated: False",
            "digest() is not stable!",
            "✗ FAIL",
        )
        for stale in stale_values:
            scored_a = S.score_answer(stale, "some gold value", "literal", "eos")
            self.assertFalse(scored_a["correct"])
            self.assertFalse(scored_a["format_failure"], stale)
            scored_st = S.score_stale(stale, stale, "literal", "eos")
            self.assertTrue(scored_st["stale_hit"], stale)
            self.assertFalse(scored_st["stale_format_failure"], stale)
        # 合法多词 gold 精确匹配；大小写敏感；事实错误不是格式失败
        gold = "digest() is stable!"
        ok = S.score_answer("  digest() is stable!  ", gold, "literal", "eos")
        self.assertTrue(ok["correct"])
        self.assertFalse(ok["format_failure"])
        wrong_case = S.score_answer("digest() is STABLE!", gold, "literal", "eos")
        self.assertFalse(wrong_case["correct"])
        self.assertFalse(wrong_case["format_failure"])
        wrong_fact = S.score_answer("digest() is not stable!", gold, "literal", "eos")
        self.assertFalse(wrong_fact["correct"])
        self.assertFalse(wrong_fact["format_failure"])
        self.assertTrue(S.score_stale("digest() is not stable!", stale_values[1], "literal", "eos")["stale_hit"])
        # 空答 / 多行 / 明确解释性回答 / 截断仍是格式失败
        for text, stop in (
            ("", "eos"),
            ("   ", "eos"),
            ("line1\nline2", "eos"),
            ("The answer is digest() is stable!", "eos"),
            ("value: digest() is stable!", "eos"),
            ("digest() is stable!", "max_new_tokens"),
        ):
            res = S.score_answer(text, gold, "literal", stop)
            self.assertFalse(res["correct"], text)
            self.assertTrue(res["format_failure"], text)
            self.assertFalse(
                S.score_stale(text, stale_values[1], "literal", stop)["stale_hit"], text
            )
        # integer 归一化与按数值比较
        self.assertTrue(S.score_answer("002", "2", "integer", "eos")["correct"])
        self.assertEqual(S.score_answer("+002", "2", "integer", "eos")["normalized"], "2")
        self.assertFalse(S.score_answer("2", "12", "integer", "eos")["correct"])
        self.assertTrue(S.score_answer("-0", "0", "integer", "eos")["correct"])
        self.assertIsNone(S.normalize_label_value("002", "integer"))
        self.assertIsNone(S.normalize_label_value("+2", "integer"))
        self.assertEqual(S.normalize_label_value("2", "integer"), "2")
        # 标签值相同归一化拒绝：2/002、2/+2、222/abc、literal 空白差
        for gold_l, stale_l, at in (
            ("2", "002", "integer"),
            ("2", "+2", "integer"),
            ("222", "abc", "integer"),
            ("OK", " OK ", "literal"),
        ):
            gold_n = S.normalize_label_value(gold_l, at)
            stale_n = S.normalize_label_value(stale_l, at)
            self.assertTrue(
                gold_n is None or stale_n is None or gold_n == stale_n,
                (gold_l, stale_l, at),
            )

    def test_negative_extra_stale_and_all_wrong_na(self):
        tau = 0.002371016424149275

        def make_row(cid, a_stale, d_stale, a_correct=True):
            return {
                "task_id": cid,
                "case_id": cid,
                "kind": "RETRACT",
                "subtype": "clean",
                "answer_type": "integer",
                "shared_first_token": False,
                "family": "test_failures",
                "evidence_form": "kv",
                "delta_bucket": "[0,256)",
                "d_bucket": "[0,256)",
                "position_bucket": "mid",
                "kl_A": 0.0,
                "kl_B": 0.1,
                "kl_C": 0.2,
                "kl_D": 0.3,
                "kl_D_to_add": 0.05,
                "kl_A_to_add": 0.04,
                "kv_restore_delta": 0.1,
                "interaction": 0.0,
                "kv_increment": 0.1,
                "rec_increment": 0.2,
                "joint_increment": 0.3,
                "top1_A": 0,
                "top1_B": 0,
                "top1_C": 0,
                "top1_D": 0,
                "correct_A": int(a_correct),
                "correct_B": int(a_correct),
                "correct_C": int(a_correct),
                "correct_D": int(a_correct),
                "format_fail_A": 0,
                "format_fail_B": 0,
                "format_fail_C": 0,
                "format_fail_D": 0,
                "stale_hit_A": int(a_stale),
                "stale_hit_B": int(a_stale),
                "stale_hit_C": int(a_stale),
                "stale_hit_D": int(d_stale),
            }

        rows = [make_row("r1", True, False), make_row("r2", True, False)]
        m = S.summarize_rows(rows, tau, scope="test", subset="neg")
        self.assertEqual(m["stale_rate_A"], 1.0)
        self.assertEqual(m["stale_rate_D"], 0.0)
        self.assertAlmostEqual(m["extra_stale_D"], -1.0)
        self.assertAlmostEqual(m["extra_stale_D_pp"], -100.0)
        self.assertEqual(m["d2c_stale_miss_to_hit"], 2)
        # A 全错：覆盖率 0，保持率 NA
        wrong = [make_row("w1", False, False, a_correct=False)]
        mw = S.summarize_rows(wrong, tau, scope="test", subset="wrong")
        self.assertEqual(mw["coverage"], 0.0)
        self.assertEqual(mw["keep_B"], S.NA)
        self.assertEqual(mw["keep_C"], S.NA)
        self.assertEqual(mw["keep_D"], S.NA)
        # 空子集：分母 0 输出 NA
        me = S.summarize_rows([], tau, scope="test", subset="empty")
        self.assertEqual(me["coverage"], S.NA)
        self.assertEqual(me["n_cases"], 0)

    def test_restore_and_d2c_metrics(self):
        tau = 0.002371016424149275
        base = {
            "task_id": "t1",
            "case_id": "c1",
            "kind": "RETRACT",
            "subtype": "coupled",
            "answer_type": "literal",
            "shared_first_token": False,
            "family": "config_value",
            "evidence_form": "narrative",
            "delta_bucket": "[0,256)",
            "d_bucket": "[0,256)",
            "position_bucket": "back",
            "kl_A": 0.0,
            "kl_B": 0.1,
            "kl_C": 0.5,
            "kl_D": 0.05,
            "kl_D_to_add": 0.02,
            "kl_A_to_add": 0.01,
            "kv_restore_delta": 0.05 - 0.5,
            "interaction": 0.05 - 0.1 - 0.5,
            "kv_increment": 0.1,
            "rec_increment": 0.5,
            "joint_increment": 0.05,
            "top1_A": 0,
            "top1_B": 0,
            "top1_C": 1,
            "top1_D": 0,
            "correct_A": 1,
            "correct_B": 0,
            "correct_C": 0,
            "correct_D": 1,
            "format_fail_A": 0,
            "format_fail_B": 0,
            "format_fail_C": 0,
            "format_fail_D": 0,
            "stale_hit_A": 0,
            "stale_hit_B": 1,
            "stale_hit_C": 1,
            "stale_hit_D": 0,
        }
        m = S.summarize_rows([base], tau, scope="test", subset="one")
        # E_D - E_C = 0.05 - 0.5 = -0.45 < -tau：换回精确 KV 后 KL 增大（恶化）
        self.assertEqual(m["restore_worsened"], 1)
        self.assertEqual(m["restore_improved"], 0)
        self.assertEqual(m["d2c_right_to_wrong"], 1)  # D 对 -> C 错
        self.assertEqual(m["scan" if False else "d2c_wrong_to_right"], 0)
        self.assertEqual(m["d2c_stale_miss_to_hit"], 1)


class TestTracePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()

    def test_pairing_rejections(self):
        messages = [
            _msg_user("ctx"),
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": None, "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "dup", "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "dup", "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "badjson", "function": {"name": "bash", "arguments": "{not json"}},
                    {"id": "notobj", "function": {"name": "bash", "arguments": "[1,2]"}},
                    {"id": "dictarg", "function": {"name": "bash", "arguments": {"a": 1}}},
                    {"id": "lonely", "function": {"name": "bash", "arguments": "{}"}},
                ],
            },
            _msg_tool("dup", "bash", "x"),
            _msg_tool("badjson", "bash", "y"),
            _msg_tool("orphan", "bash", "z"),
            _msg_tool("dup", "bash", "again"),
        ]
        analysis = T.analyze_trajectory(
            messages, instance_id="t", trajectory_id="tr", row_index=1
        )
        reasons = {r["reason"] for r in analysis["rejections"]}
        for expected in (
            "missing_tool_call_id",
            "duplicate_tool_call_id",
            "arguments_json_error",
            "arguments_not_object",
            "arguments_not_string",
            "unpaired_tool_call",
            "unpaired_tool_result",
            "duplicate_tool_result",
        ):
            self.assertIn(expected, reasons)
        # 丢弃坏事件后不应凭相邻顺序配对
        self.assertEqual(analysis["events"], [])

    def test_candidate_extraction_synthetic(self):
        messages = [
            _msg_user("Synthetic service configuration record."),
            _msg_assistant(
                calls=[("c1", "str_replace_editor", {"command": "view", "path": "/app/service.conf"})]
            ),
            _msg_tool("c1", "str_replace_editor", "timeout = 30\nmode = standard"),
            _msg_assistant(
                calls=[
                    (
                        "c2",
                        "str_replace_editor",
                        {"command": "str_replace", "path": "/app/service.conf", "old_str": "timeout = 30", "new_str": "timeout = 60"},
                    )
                ]
            ),
            _msg_tool("c2", "str_replace_editor", "The file has been edited."),
            _msg_assistant(
                calls=[("c3", "str_replace_editor", {"command": "view", "path": "/app/service.conf"})]
            ),
            _msg_tool("c3", "str_replace_editor", "timeout = 60\nmode = standard"),
            _msg_assistant(content="Revision note: the previous timeout 30 was replaced by 60."),
            _msg_assistant(
                calls=[("c4", "execute_bash", {"command": "pytest tests/test_api.py -q"})]
            ),
            _msg_tool("c4", "execute_bash", "3 failed, 5 passed in 1.20s"),
            _msg_assistant(
                calls=[("c5", "execute_bash", {"command": "pytest tests/test_api.py -q"})]
            ),
            _msg_tool("c5", "execute_bash", "0 failed, 8 passed in 1.21s"),
        ]
        rejections = []
        cands = T.extract_candidates_for_trajectory(
            self.tok,
            instance_id="task-1",
            trajectory_id="traj-1",
            repo="synthetic/repo",
            row_index=0,
            messages=messages,
            cap_total=T.CAP_TOTAL,
            prompt_suffix=T.PROMPT_SUFFIX_V2,
            rejections=rejections,
        )
        self.assertGreaterEqual(len(cands), 2)
        by_type = {c["candidate_type"]: c for c in cands}
        self.assertIn("test_repeat", by_type)
        test_cand = by_type["test_repeat"]
        self.assertEqual(test_cand["kind_hint"], "RETRACT")
        self.assertEqual(test_cand["stale_hint"], "3")
        self.assertEqual(test_cand["gold_hint"], "0")
        self.assertEqual(test_cand["family_hint"], "test_failures")
        self.assertEqual(test_cand["answer_type_hint"], "integer")
        self.assertTrue(test_cand["length_precheck"]["ok"])
        self.assertTrue(test_cand["length_precheck"]["token_boundary_ok"])
        # 旧值 30 在后缀中出现 → 配置候选应提示 coupled
        coupled = [
            c
            for c in cands
            if c["kind_hint"] == "RETRACT" and c["gold_hint"] == "60" and c["stale_hint"] == "30"
        ]
        self.assertTrue(coupled)
        self.assertTrue(all(c["subtype_hint"] == "coupled" for c in coupled))

        # 无短标量 / 截断 / 长度预检失败
        prose = [
            _msg_user("ctx"),
            _msg_assistant(calls=[("a1", "str_replace_editor", {"command": "view", "path": "/a.txt"})]),
            _msg_tool("a1", "str_replace_editor", "hello world without scalars"),
            _msg_assistant(calls=[("a2", "str_replace_editor", {"command": "view", "path": "/a.txt"})]),
            _msg_tool("a2", "str_replace_editor", "hello world without scalars"),
        ]
        rej = []
        T.extract_candidates_for_trajectory(
            self.tok, instance_id="t2", trajectory_id="tr2", repo="r", row_index=1,
            messages=prose, cap_total=T.CAP_TOTAL, prompt_suffix=T.PROMPT_SUFFIX_V2, rejections=rej,
        )
        self.assertIn("no_short_scalar", {r["reason"] for r in rej})

        truncated = [
            _msg_user("ctx"),
            _msg_assistant(calls=[("b1", "execute_bash", {"command": "pytest x.py"})]),
            _msg_tool("b1", "execute_bash", "3 failed, 1 passed in 1s"),
            _msg_assistant(calls=[("b2", "execute_bash", {"command": "pytest x.py"})]),
            _msg_tool("b2", "execute_bash", "0 failed, 2 passed in 1s [output truncated]"),
        ]
        rej2 = []
        c2 = T.extract_candidates_for_trajectory(
            self.tok, instance_id="t3", trajectory_id="tr3", repo="r", row_index=2,
            messages=truncated, cap_total=T.CAP_TOTAL, prompt_suffix=T.PROMPT_SUFFIX_V2,
            rejections=rej2,
        )
        self.assertFalse(any(c["candidate_type"] == "test_repeat" for c in c2))
        self.assertIn("evidence_truncated", {r["reason"] for r in rej2})

        # 预算过小时的预检失败
        rej3 = []
        c3 = T.extract_candidates_for_trajectory(
            self.tok, instance_id="task-1", trajectory_id="traj-1", repo="r", row_index=0,
            messages=messages, cap_total=100, prompt_suffix=T.PROMPT_SUFFIX_V2, rejections=rej3,
        )
        self.assertEqual(c3, [])

    def _base_messages(self, old="117", new="227"):
        return [
            _msg_user("Synthetic record with a configuration value."),
            _msg_assistant(calls=[("c1", "str_replace_editor", {"command": "view", "path": "/app/conf"})]),
            _msg_tool("c1", "str_replace_editor", f"timeout = {old}\nmode = standard"),
            _msg_assistant(calls=[("c2", "str_replace_editor", {"command": "create", "path": "/app/conf", "file_text": f"timeout = {new}\nmode = standard"})]),
            _msg_tool("c2", "str_replace_editor", "File created."),
            _msg_assistant(calls=[("c3", "str_replace_editor", {"command": "view", "path": "/app/conf"})]),
            _msg_tool("c3", "str_replace_editor", f"timeout = {new}\nmode = standard"),
        ]

    def test_build_case_validation(self):
        ds = {
            "instance_id": "task-a",
            "trajectory_id": "traj-a",
            "repo": "synthetic/repo",
            "row_index": 0,
        }
        base_sr = _semantic_review("RETRACT", "clean", 2, 6, "117", "227")
        base_label = {
            "instance_id": "task-a",
            "trajectory_id": "traj-a",
            "kind": "RETRACT",
            "subtype": "clean",
            "start_msg": 0,
            "end_msg": 7,
            "remove_msg": 2,
            "evidence_msg": 6,
            "question": "What is the current timeout value?",
            "gold": "227",
            "stale": "117",
            "answer_type": "integer",
            "family": "config_value",
            "evidence_form": "kv",
            "reason": "identical path reread after update",
            "semantic_review": base_sr,
        }
        messages = self._base_messages()
        case, reason = T.build_case_from_label(
            self.tok, label=base_label, messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(reason)
        self.assertIsNotNone(case)
        P, X, S_ids, Q = case["prefix_ids"], case["removed_ids"], case["suffix_ids"], case["query_ids"]
        records = T.render_trajectory(messages)
        head, tail = T.Bcases.split_template(self.tok, "probe")
        p_content = "\n".join(records[0:2])
        x_content = "\n" + records[2]
        s_content = "\n" + "\n".join(records[3:7])
        q_content = "\n" + case["question"]
        self.assertEqual(T.encode_list(self.tok, head + p_content), P)
        self.assertEqual(T.encode_list(self.tok, x_content), X)
        self.assertEqual(T.encode_list(self.tok, s_content), S_ids)
        self.assertEqual(T.encode_list(self.tok, q_content + tail), Q)
        self.assertEqual(T.encode_list(self.tok, head + p_content + x_content + s_content + q_content + tail), list(P) + list(X) + list(S_ids) + list(Q))
        self.assertEqual(T.encode_list(self.tok, head + p_content + s_content + q_content + tail), list(P) + list(S_ids) + list(Q))
        self.assertEqual(case["kind"], "RETRACT")
        self.assertEqual(case["gold_tokens"], len(T.encode_list(self.tok, "227")))
        self.assertIsInstance(case["shared_first_token"], bool)
        self.assertEqual(case["delta"], len(X))
        self.assertEqual(case["d"], len(S_ids))
        self.assertEqual(case["delta_bucket"], T.bucket_of(len(X)))
        self.assertEqual(case["position"], case["position_bucket"])
        self.assertEqual(case["source"]["evidence"], "suffix")
        self.assertEqual(case["source"]["message_range"], {"start_msg": 0, "end_msg": 7})
        self.assertIn("semantic_review", case["source"]["label"])

        # 干净撤销但后缀仍引用旧事实 → 排除（即便 semantic_review 声称干净）
        coupled_msgs = self._base_messages() + [
            _msg_assistant(content="Revision note: timeout 117 was replaced by 227.")
        ]
        coupled_label = dict(
            base_label,
            end_msg=8,
            semantic_review=_semantic_review("RETRACT", "clean", 2, 6, "117", "227"),
        )
        case2, reason2 = T.build_case_from_label(
            self.tok, label=coupled_label, messages=coupled_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(case2)
        self.assertIn(reason2, ("clean_suffix_mentions_stale", "clean_should_not_claim_old_reference"))
        # 同一样本标为 coupled 且给出可审计引文 → 通过
        coupled_sr = _semantic_review(
            "RETRACT", "coupled", 2, 6, "117", "227",
            ref_msg=7, quote="Revision note: timeout 117 was replaced by 227.",
        )
        coupled_label2 = dict(base_label, subtype="coupled", end_msg=8, semantic_review=coupled_sr)
        case3, reason3 = T.build_case_from_label(
            self.tok, label=coupled_label2, messages=coupled_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(reason3)
        self.assertIsNotNone(case3)
        # coupled 声明 literal 但后缀没有旧值 → 排除
        coupled_label3 = dict(
            base_label,
            subtype="coupled",
            semantic_review={
                **coupled_sr,
                "old_reference_messages": [{"msg": 6, "quote": "timeout = 227"}],
            },
        )
        case4, reason4 = T.build_case_from_label(
            self.tok, label=coupled_label3, messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(case4)
        self.assertEqual(reason4, "coupled_literal_reference_not_in_suffix")
        # coupled 允许自然语言转述旧事实（不出现旧值字面），但必须有已校验引文
        para_msgs = self._base_messages() + [
            _msg_assistant(content="Revision note: the previous timeout value was replaced.")
        ]
        para_sr = {
            **coupled_sr,
            "old_reference_type": "paraphrase",
            "old_reference_messages": [{"msg": 7, "quote": "the previous timeout value was replaced"}],
        }
        c_para, r_para = T.build_case_from_label(
            self.tok,
            label=dict(base_label, subtype="coupled", end_msg=8, semantic_review=para_sr),
            messages=para_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2,
            dataset_info=ds,
        )
        self.assertIsNone(r_para)
        self.assertIsNotNone(c_para)
        # 引文下标/引文内容无效 → 拒绝；不能关闭校验
        for bad_refs, exp_reason in (
            ([{"msg": 6, "quote": "not in message"}], "old_reference_quote_not_found"),
            ([{"msg": 2, "quote": "timeout = 117"}], "old_reference_outside_suffix"),
            ([{"msg": 7, "quote": ""}], "invalid_old_reference_messages"),
            ([], "coupled_missing_old_reference_messages"),
        ):
            bad_sr = {**coupled_sr, "old_reference_messages": bad_refs}
            c_bad, r_bad = T.build_case_from_label(
                self.tok,
                label=dict(base_label, subtype="coupled", end_msg=8, semantic_review=bad_sr),
                messages=coupled_msgs,
                prompt_suffix=T.PROMPT_SUFFIX_V2,
                dataset_info=ds,
            )
            self.assertIsNone(c_bad)
            self.assertEqual(r_bad, exp_reason)
        # 语义非可比 / 语义记录不完整 / 消息下标不匹配
        c_nc, r_nc = T.build_case_from_label(
            self.tok,
            label=dict(base_label, semantic_review={**base_sr, "comparable": False}),
            messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2,
            dataset_info=ds,
        )
        self.assertIsNone(c_nc)
        self.assertEqual(r_nc, "semantic_not_comparable")
        c_ms, r_ms = T.build_case_from_label(
            self.tok,
            label=dict(base_label, semantic_review={**base_sr, "evidence_msg": 5}),
            messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2,
            dataset_info=ds,
        )
        self.assertIsNone(c_ms)
        self.assertEqual(r_ms, "semantic_review_message_mismatch")
        c_mn, r_mn = T.build_case_from_label(
            self.tok,
            label=dict(base_label, semantic_review={**base_sr, "notes": " "}),
            messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2,
            dataset_info=ds,
        )
        self.assertIsNone(c_mn)
        self.assertEqual(r_mn, "semantic_review_missing_notes")

        # 无有效新值证据：evidence 指向不含新值的工具消息
        no_gold_msgs = self._base_messages()
        no_gold_msgs[6] = _msg_tool("c3", "str_replace_editor", "timeout = 999\nmode = standard")
        case5, reason5 = T.build_case_from_label(
            self.tok, label=base_label, messages=no_gold_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(case5)
        self.assertEqual(reason5, "gold_missing_from_evidence_message")
        # 切片错误 / 角色错误 / P 空
        for override, expected in (
            ({"remove_msg": 1, "evidence_msg": 3, "semantic_review": {**base_sr, "removed_msg": 1, "evidence_msg": 3}}, "remove_msg_not_tool_result"),
            ({"start_msg": 2}, "P_has_no_message"),
            ({"start_msg": 0, "remove_msg": 6, "evidence_msg": 2, "semantic_review": {**base_sr, "removed_msg": 6, "evidence_msg": 2}}, "invalid_message_range"),
            ({"end_msg": 20}, "end_msg_out_of_range"),
        ):
            bad = dict(base_label, **override)
            c, r = T.build_case_from_label(
                self.tok, label=bad, messages=messages,
                prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
            )
            self.assertIsNone(c)
            self.assertTrue(r.startswith(expected), r)
        # Token 超长
        long_msgs = self._base_messages()
        long_msgs[4] = _msg_tool("c2", "str_replace_editor", " ".join(["word"] * 8000))
        c6, r6 = T.build_case_from_label(
            self.tok, label=base_label, messages=long_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(c6)
        self.assertTrue(r6.startswith("length_over_cap"), r6)
        # EVICT 的 stale 必须为 null
        with self.assertRaises(T.TracesError):
            T.build_case_from_label(
                self.tok,
                label=dict(
                    base_label,
                    kind="EVICT",
                    subtype="redundant",
                    stale="117",
                    remove_msg=2,
                    semantic_review=_semantic_review("EVICT", "redundant", 2, 6, "117", "117"),
                ),
                messages=messages,
                prompt_suffix=T.PROMPT_SUFFIX_V2,
                dataset_info=ds,
            )
        # gold/stale 归一化后相同或非法 → 拒绝
        for g, st, at, exp in (
            ("2", "002", "integer", "invalid_stale_value"),
            ("2", "+2", "integer", "invalid_stale_value"),
            ("222", "abc", "integer", "invalid_stale_value"),
            ("OK", " OK ", "literal", "same_normalized_value"),
            ("002", "3", "integer", "invalid_gold_value"),
        ):
            c_n, r_n = T.build_case_from_label(
                self.tok,
                label=dict(
                    base_label,
                    gold=g,
                    stale=st,
                    answer_type=at,
                    semantic_review={**base_sr, "old_fact": str(st), "new_fact": str(g)},
                ),
                messages=messages,
                prompt_suffix=T.PROMPT_SUFFIX_V2,
                dataset_info=ds,
            )
            self.assertIsNone(c_n)
            self.assertEqual(r_n, exp, (g, st, at))
        # EVICT 正常样本（重复读取）
        evict_msgs = _synthetic_config_messages("117", "227", evict=True)
        evict_label = dict(
            base_label,
            kind="EVICT",
            subtype="redundant",
            remove_msg=2,
            evidence_msg=6,
            end_msg=7,
            gold="117",
            stale=None,
            semantic_review=_semantic_review("EVICT", "redundant", 2, 6, "117", "117"),
        )
        c7, r7 = T.build_case_from_label(
            self.tok, label=evict_label, messages=evict_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(r7)
        self.assertIsNotNone(c7)
        self.assertIsNone(c7["stale"])
        self.assertIsNone(c7["shared_first_token"])
        # 答案泄露到 P 或问题文本、旧值残留在 P 均拒绝
        leak_gold_msgs = [_msg_user("Earlier note: the timeout is already 227 now.")] + messages
        leak_sr = _semantic_review("RETRACT", "clean", 3, 7, "117", "227")
        leak_gold_label = dict(base_label, start_msg=0, end_msg=8, remove_msg=3, evidence_msg=7, semantic_review=leak_sr)
        c8, r8 = T.build_case_from_label(
            self.tok, label=leak_gold_label, messages=leak_gold_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(c8)
        self.assertEqual(r8, "gold_leaks_in_prefix")
        leak_q_label = dict(base_label, question="Is the timeout still 227 now?")
        c9, r9 = T.build_case_from_label(
            self.tok, label=leak_q_label, messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(c9)
        self.assertEqual(r9, "gold_leaks_in_question")
        leak_stale_msgs = [_msg_user("Earlier note: the timeout was 117 before the change.")] + messages
        c10, r10 = T.build_case_from_label(
            self.tok, label=leak_gold_label, messages=leak_stale_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(c10)
        self.assertEqual(r10, "stale_present_in_prefix")

    def test_bf16_additive_writes_paired_row(self):
        n = 248320
        a = torch.full((n,), -60.0, dtype=torch.bfloat16)
        a[0] = 0.0
        a[1] = -14.0
        b = a.clone()
        b[1] = -14.125
        corrections = []
        diag = T.Diag.additive_diagnostics(a, b, a, a, corrections=corrections)
        self.assertEqual(len(corrections), 2)
        case = {
            "task_id": "t-bf16",
            "case_id": "c-bf16",
            "kind": "RETRACT",
            "subtype": "clean",
            "delta": 2,
            "d": 3,
            "position": "front",
            "gold": "2",
            "stale": "1",
            "source": {"evidence": "suffix"},
            "family": "config_value",
            "evidence_form": "kv",
            "answer_type": "integer",
            "gold_tokens": 1,
            "shared_first_token": False,
            "removed_start_ratio": 0.1,
            "delta_bucket": "[0,256)",
            "d_bucket": "[0,256)",
            "position_bucket": "front",
        }

        def grp(t):
            return {
                "text": t,
                "stop_reason": "eos",
                "generated_tokens": 2,
                "answer_tokens": 1,
                "eos_hit": True,
                "elapsed_s": 0.01,
                "restore_s": 0.001,
                "probe_s": 0.002,
                "first_token_id": 1,
                "generated_ids": [1, 2],
            }

        kl = {"A": 0.0, "B": 0.1, "C": 0.2, "D": 0.3}
        outcome = {
            "case_id": "c-bf16",
            "question_start": 10,
            "kl": kl,
            "top1": {g: 0 for g in T.GROUP_ORDER},
            "preferred": {g: 1 for g in T.GROUP_ORDER},
            "diagnostics": {
                "kl_D_to_add": diag["kl_D_to_add"],
                "kl_A_to_add": diag["kl_A_to_add"],
                "kv_restore_delta": kl["D"] - kl["C"],
            },
            "groups": {"A": grp("2"), "B": grp("2"), "C": grp("2"), "D": grp("2")},
            "question_starts": {g: 10 for g in T.GROUP_ORDER},
        }
        grows, prow = T._manifest_case_row(case, outcome, 0.002371016424149275)
        self.assertEqual(len(grows), 4)
        for key in ("kl_D_to_add", "kl_A_to_add", "kv_restore_delta"):
            self.assertIn(key, prow)
        self.assertAlmostEqual(prow["kl_D_to_add"], diag["kl_D_to_add"], delta=1e-15)
        self.assertGreaterEqual(prow["kl_D_to_add"], 0.0)
        self.assertGreaterEqual(prow["kl_A_to_add"], 0.0)

    def test_scale_gates_and_synthetic_e2e(self):
        tau = 0.002371016424149275
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            parquet = tmp / "data" / "trajectories.parquet"
            parquet.parent.mkdir(parents=True)
            labels_by_class = _build_51_dataset(parquet)
            synth_sha = T.file_sha(parquet)
            preflight = _synthetic_preflight_stub(tau=tau, tokenizer=self.tok)
            root = str(fixtures.RESEARCH_ROOT)
            no_outputs = ["explore.jsonl", "holdout.jsonl", "excluded.csv", "manifest.json"]

            def _mk_run(name, labels=None):
                run = tmp / "runs" / name
                _prepare_synthetic_run(run, parquet)
                if labels is not None:
                    _write_labels(run, labels)
                return run

            def _reject(name, labels, exc_cls, substr):
                run = _mk_run(name, labels)
                with self.assertRaises(exc_cls) as ctx:
                    T.run_freeze(
                        str(run), root, labels_path=str(run / "c" / "labels.jsonl"),
                        seed=42, preflight=preflight, tokenizer=self.tok,
                    )
                self.assertIn(substr, str(ctx.exception))
                for fn in no_outputs:
                    self.assertFalse((run / "c" / fn).exists(), f"{name}: {fn} 不应写出")

            with patch.object(T, "DATASET_SHA256", synth_sha):
                ev = labels_by_class["EVICT/redundant"]
                cl = labels_by_class["RETRACT/clean"]
                co = labels_by_class["RETRACT/coupled"]
                # 2 / 19 / 51 任务规模门禁
                _reject("scale-2", ev[:2], T.TracesBlockedError, "blocked")
                _reject(
                    "scale-19",
                    ev[:7] + cl[:6] + co[:6],
                    T.TracesBlockedError,
                    "blocked",
                )
                _reject("scale-51", ev + cl + co, T.TracesInvalidError, "invalid")
                # 总量 20 但缺少 coupled
                _reject("missing-class", ev[:10] + cl[:10], T.TracesBlockedError, "blocked")
                # 某类无法同时划分探索与留出（EVICT 仅 1 个）
                _reject(
                    "unsplittable",
                    ev[:1] + cl[:10] + co[:10],
                    T.TracesBlockedError,
                    "blocked",
                )
                # 过滤后跌破最低规模：20 条输入，1 条语义不可比被排除 → 19 条 blocked
                filtered_labels = [dict(x) for x in (ev[:10] + cl[:5] + co[:5])]
                filtered_labels[0]["semantic_review"] = {
                    **filtered_labels[0]["semantic_review"], "comparable": False
                }
                _reject("filtered-below", filtered_labels, T.TracesBlockedError, "blocked")
                # 重复 instance_id → invalid
                _reject("dup-task", [discard for discard in [dict(ev[0]), dict(ev[0])]], T.TracesInvalidError, "invalid")

                # 合法非默认规模 21（7/7/7）通过 freeze + evaluate
                nd_run = _mk_run("nondefault-21", ev[:7] + cl[:7] + co[:7])
                rc = T.run_freeze(
                    str(nd_run), root, labels_path=str(nd_run / "c" / "labels.jsonl"),
                    seed=42, preflight=preflight, tokenizer=self.tok,
                )
                self.assertEqual(rc, 0)
                nd_manifest = U.read_json(nd_run / "c" / "manifest.json")
                self.assertFalse(nd_manifest["scale"]["default"])
                self.assertTrue(nd_manifest["scale"]["non_default"])
                self.assertIn("非默认规模", nd_manifest["scale"]["reason"])
                self.assertEqual(nd_manifest["counts"]["explore"], 15)
                self.assertEqual(nd_manifest["counts"]["holdout"], 6)
                for cls in ("EVICT/redundant", "RETRACT/clean", "RETRACT/coupled"):
                    self.assertEqual(nd_manifest["counts"]["by_class"][cls]["explore"], 5)
                    self.assertEqual(nd_manifest["counts"]["by_class"][cls]["holdout"], 2)
                rc = T.run_evaluate(
                    str(nd_run), root, split="explore", max_new_tokens=32,
                    preflight=preflight, runner=_synthetic_outcome_runner,
                )
                self.assertEqual(rc, 0)
                nd_status = U.read_json(nd_run / "c" / "status.json")
                self.assertEqual(nd_status["status"], "pass")
                self.assertEqual(nd_status["counts"]["explore_cases"], 15)
                self.assertEqual(nd_status["counts"]["group_records"], 60)
                self.assertEqual(nd_status["counts"]["paired_rows"], 15)
                self.assertEqual(nd_status["counts"]["holdout_predictions"], 0)

                # 默认 30（10/10/10）完整 candidates → freeze → evaluate
                run = tmp / "runs" / "default-30"
                c_dir = run / "c"
                c_dir.mkdir(parents=True)
                fmt = {
                    "frozen_variant": "one_line_value",
                    "frozen_suffix": T.PROMPT_SUFFIX_V2,
                    "pass_count": 3,
                    "total": 3,
                    "coverage_risk": False,
                    "variants": [],
                    "note": "synthetic stub",
                }
                rc = T.run_candidates(
                    str(run), root, input_path=str(parquet), seed=42, tasks=30,
                    preflight=preflight, calibrator={"tokenizer": self.tok, "format": fmt},
                )
                self.assertEqual(rc, 0)
                self.assertTrue((c_dir / "precheck.json").exists())
                self.assertTrue((c_dir / "candidates.jsonl").exists())
                labels30 = ev[:10] + cl[:10] + co[:10]
                _write_labels(run, labels30)
                (c_dir / "hypotheses.md").write_text("# Synthetic hypotheses\n\nFor test only.\n", encoding="utf-8")
                rc = T.run_freeze(
                    str(run), root, labels_path=str(c_dir / "labels.jsonl"),
                    seed=42, preflight=preflight, tokenizer=self.tok,
                )
                self.assertEqual(rc, 0)
                manifest = U.read_json(c_dir / "manifest.json")
                self.assertTrue(manifest["scale"]["default"])
                self.assertEqual(manifest["counts"]["valid"], 30)
                self.assertEqual(manifest["counts"]["explore"], 24)
                self.assertEqual(manifest["counts"]["holdout"], 6)
                self.assertEqual(manifest["expected"]["explore_group_records"], 96)
                self.assertEqual(manifest["expected"]["explore_paired_rows"], 24)
                self.assertEqual(manifest["expected"]["holdout_predictions"], 0)
                self.assertEqual(manifest["frozen_config"]["max_new_tokens"], 32)
                for cls in ("EVICT/redundant", "RETRACT/clean", "RETRACT/coupled"):
                    self.assertEqual(manifest["counts"]["by_class"][cls]["explore"], 8)
                    self.assertEqual(manifest["counts"]["by_class"][cls]["holdout"], 2)
                self.assertFalse((c_dir / "groups.jsonl").exists())
                self.assertFalse((c_dir / "paired.csv").exists())

                # 预测 holdout、缩短生成长度、哈希/规模/泄漏篡改均拒绝
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="holdout", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=16,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                hyp_path = c_dir / "hypotheses.md"
                hyp_orig = hyp_path.read_text(encoding="utf-8")
                hyp_path.write_text(hyp_orig + "tamper\n", encoding="utf-8")
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                hyp_path.write_text(hyp_orig, encoding="utf-8")
                manifest_path = c_dir / "manifest.json"
                manifest_orig = manifest_path.read_text(encoding="utf-8")
                bad = json.loads(manifest_orig)
                bad["expected"]["explore_group_records"] = 92
                manifest_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                # 篡改 scale 标记
                bad = json.loads(manifest_orig)
                bad["scale"]["default"] = False
                bad["scale"]["non_default"] = True
                manifest_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                # 篡改数据哈希
                bad = json.loads(manifest_orig)
                bad["dataset"]["sha256"] = "0" * 64
                manifest_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                # 篡改脚本哈希
                bad = json.loads(manifest_orig)
                first_key = next(iter(bad["source_sha256"]))
                bad["source_sha256"][first_key] = "f" * 64
                manifest_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesInvalidError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # explore/holdout 交叉（内存构造）拒绝
                explore = T._read_case_rows(c_dir / "explore.jsonl")
                holdout = T._read_case_rows(c_dir / "holdout.jsonl")
                leak_holdout = [dict(h) for h in holdout]
                leak_holdout[0]["task_id"] = explore[0]["task_id"]
                with self.assertRaises(T.TracesInvalidError):
                    T._validate_frozen_structure(
                        explore, leak_holdout, manifest, U.read_json(c_dir / "precheck.json"), tau, 32
                    )

                # 正常 evaluate：24 探索 / 96 组记录 / 24 配对 / 0 留出预测
                rc = T.run_evaluate(
                    str(run), root, split="explore", max_new_tokens=32,
                    preflight=preflight, runner=_synthetic_outcome_runner,
                )
                self.assertEqual(rc, 0)
                status = U.read_json(c_dir / "status.json")
                self.assertEqual(status["status"], "pass")
                self.assertEqual(status["counts"], {
                    "explore_cases": 24,
                    "group_records": 96,
                    "paired_rows": 24,
                    "holdout_cases": 6,
                    "holdout_predictions": 0,
                })
                self.assertEqual(status["max_new_tokens"], 32)
                self.assertTrue(status["scoring_worked_example"]["pass"])
                self.assertTrue(status["metric_recomputation"]["pass"])
                self.assertEqual(status["frozen_scale_validation"]["default"], True)
                groups = U.read_jsonl(c_dir / "groups.jsonl")
                paired_rows = T.Bm._read_csv_dicts(c_dir / "paired.csv")
                self.assertEqual(len(groups), 96)
                self.assertEqual(len({(r["case_id"], r["group"]) for r in groups}), 96)
                self.assertEqual(len(paired_rows), 24)
                holdout_ids = {c["task_id"] for c in holdout}
                self.assertFalse({r["task_id"] for r in groups} & holdout_ids)
                self.assertFalse({r["task_id"] for r in paired_rows} & holdout_ids)
                for col in (
                    "kl_D_to_add", "kl_A_to_add", "kv_restore_delta",
                    "subtype", "delta_bucket", "d_bucket", "position_bucket",
                ):
                    self.assertIn(col, paired_rows[0])
                metrics_csv = T.Bm._read_csv_dicts(c_dir / "metrics.csv")
                metrics = {(r["scope"], r["subset"]): r for r in metrics_csv}
                for col in (
                    "stale_n", "single_channel_over_tau_n",
                    "b_minus_c_gt_tau", "b_minus_c_lt_neg_tau", "b_minus_c_within_tau",
                    "interaction_neg_over_tau", "interaction_pos_over_tau", "common_coverage",
                    "kv_restore_delta_mean", "kv_restore_delta_median",
                ):
                    self.assertIn(col, metrics_csv[0])
                all_row = metrics[("all", "all")]
                self.assertEqual(all_row["n_cases"], "24")
                self.assertEqual(
                    int(all_row["b_minus_c_gt_tau"])
                    + int(all_row["b_minus_c_lt_neg_tau"])
                    + int(all_row["b_minus_c_within_tau"]),
                    24,
                )
                self.assertEqual(int(all_row["stale_n"]), 16)  # 8 clean + 8 coupled
                self.assertTrue(any(r["scope"] == "common_stratum" for r in metrics_csv))
                self.assertTrue(any(r["scope"] == "h3_gold_token_mode" for r in metrics_csv))
                self.assertTrue(any(r["scope"] == "stratum_kind_gold_token_mode" for r in metrics_csv))
                # 报告计数与 CSV/status 一致
                report = (run / "report.md").read_text(encoding="utf-8")
                self.assertIn("<!-- begin:C -->", report)
                self.assertIn("## C · R0-C 真实轨迹验证", report)
                self.assertIn("explore_cases=24", report)
                self.assertIn(
                    f"| all | all | {all_row['n_tasks']} | {all_row['n_cases']} | {all_row['a_correct']} |",
                    report,
                )
                self.assertIn("### H1 · EVICT 误差方向", report)
                self.assertIn("### H2 · RETRACT 负交互、D→C 变化与旧值残留", report)
                self.assertIn("### H3 · 答案/证据分层（探索性）", report)
                self.assertIn("### 共同分层覆盖", report)
                self.assertIn("E_D−E_C 中位/均值", report)
                self.assertIn("可做分层描述性对照", report)
                self.assertNotIn("可做语义归因", report)
                # 重复 evaluate 拒绝覆盖
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run), root, split="explore", max_new_tokens=32,
                        preflight=preflight, runner=_synthetic_outcome_runner,
                    )


    def test_token_quad_key_and_evaluate_duplicate_detection(self):
        base = {"prefix_ids": [1, 2, 3], "removed_ids": [4, 5], "suffix_ids": [6, 7], "query_ids": [8]}
        tensor_case = {k: torch.tensor(v, dtype=torch.long) for k, v in base.items()}
        self.assertEqual(T._token_quad_key(base), T._token_quad_key(tensor_case))
        a = torch.tensor([1, 2], dtype=torch.long)
        b = torch.tensor([1, 2], dtype=torch.long)
        self.assertIsNot(a, b)
        self.assertEqual(T._token_quad_key(dict(base, prefix_ids=a)), T._token_quad_key(dict(base, prefix_ids=b)))
        self.assertEqual(len({T._token_quad_key(dict(base, prefix_ids=a)), T._token_quad_key(dict(base, prefix_ids=b))}), 1)
        changed = dict(base, prefix_ids=[1, 2, 4])
        self.assertNotEqual(T._token_quad_key(base), T._token_quad_key(changed))

        tau = 0.002371016424149275
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            parquet = tmp / "data" / "trajectories.parquet"
            parquet.parent.mkdir(parents=True)
            labels_by_class = _build_51_dataset(parquet)
            synth_sha = T.file_sha(parquet)
            preflight = _synthetic_preflight_stub(tau=tau, tokenizer=self.tok)
            root = str(fixtures.RESEARCH_ROOT)
            run = tmp / "runs" / "dup-tensor"
            _prepare_synthetic_run(run, parquet)
            labels = (
                labels_by_class["EVICT/redundant"][:10]
                + labels_by_class["RETRACT/clean"][:10]
                + labels_by_class["RETRACT/coupled"][:10]
            )
            _write_labels(run, labels)
            c_dir = run / "c"
            manifest_path = c_dir / "manifest.json"
            with patch.object(T, "DATASET_SHA256", synth_sha):
                rc = T.run_freeze(
                    str(run), root, labels_path=str(c_dir / "labels.jsonl"),
                    seed=42, preflight=preflight, tokenizer=self.tok,
                )
                self.assertEqual(rc, 0)
                manifest_orig = manifest_path.read_text(encoding="utf-8")

                def assert_rejected_before_runner():
                    called = []

                    def _runner(case):
                        called.append(case["case_id"])
                        raise AssertionError("runner must not be called for duplicate tokens")

                    with self.assertRaises(T.TracesInvalidError) as ctx:
                        T.run_evaluate(
                            str(run), root, split="explore", max_new_tokens=32,
                            preflight=preflight, runner=_runner,
                        )
                    self.assertIn("重复 Token 四元组", str(ctx.exception))
                    self.assertEqual(called, [])
                    for fn in ("groups.jsonl", "paired.csv", "metrics.csv", "status.json"):
                        self.assertFalse((c_dir / fn).exists(), f"应拒绝写出 {fn}")

                # 跨集合（explore 与 holdout）内容重复：保留不同 task_id/case_id，仅复制 P/X/S/Q
                holdout_path = c_dir / "holdout.jsonl"
                holdout_rows = [json.loads(l) for l in holdout_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                explore_rows = [json.loads(l) for l in (c_dir / "explore.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                src = next(r for r in explore_rows if r["case_id"] != holdout_rows[0]["case_id"])
                tampered_holdout = [dict(r) for r in holdout_rows]
                self.assertNotEqual(tampered_holdout[0]["task_id"], src["task_id"])
                self.assertNotEqual(tampered_holdout[0]["case_id"], src["case_id"])
                for k in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
                    tampered_holdout[0][k] = list(src[k])
                with open(holdout_path, "w", encoding="utf-8") as f:
                    for r in tampered_holdout:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                m = json.loads(manifest_orig)
                m["hashes"]["holdout"]["sha256"] = T.file_sha(holdout_path)
                manifest_path.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
                assert_rejected_before_runner()
                with open(holdout_path, "w", encoding="utf-8") as f:
                    for r in holdout_rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # explore 内重复：两个不同 task_id/case_id，仅复制 Token 内容
                explore_path = c_dir / "explore.jsonl"
                tampered_explore = [dict(r) for r in explore_rows]
                self.assertNotEqual(tampered_explore[0]["task_id"], tampered_explore[1]["task_id"])
                for k in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
                    tampered_explore[1][k] = list(tampered_explore[0][k])
                with open(explore_path, "w", encoding="utf-8") as f:
                    for r in tampered_explore:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                m = json.loads(manifest_orig)
                m["hashes"]["explore"]["sha256"] = T.file_sha(explore_path)
                manifest_path.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
                assert_rejected_before_runner()
                with open(explore_path, "w", encoding="utf-8") as f:
                    for r in explore_rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # 恢复原始内容后，默认 30 条合成实验仍正常通过
                rc = T.run_evaluate(
                    str(run), root, split="explore", max_new_tokens=32,
                    preflight=preflight, runner=_synthetic_outcome_runner,
                )
                self.assertEqual(rc, 0)
                status = U.read_json(c_dir / "status.json")
                self.assertEqual(status["status"], "pass")
                self.assertEqual(status["counts"]["explore_cases"], 24)


class TestHypothesisStatistics(unittest.TestCase):
    @staticmethod
    def _row(cid, kind="EVICT", subtype="redundant", **kw):
        row = {
            "task_id": cid,
            "case_id": cid,
            "kind": kind,
            "subtype": subtype,
            "answer_type": "integer",
            "shared_first_token": None if kind == "EVICT" else False,
            "family": "test_failures",
            "evidence_form": "kv",
            "gold_tokens": 1,
            "delta_bucket": "[0,256)",
            "d_bucket": "[256,1024)",
            "position_bucket": "front",
            "kl_A": 0.0,
            "kl_B": 0.01,
            "kl_C": 0.02,
            "kl_D": 0.03,
            "kl_D_to_add": 0.001,
            "kl_A_to_add": 0.002,
            "kv_restore_delta": 0.03 - 0.02,
            "interaction": 0.03 - 0.01 - 0.02,
            "kv_increment": 0.01,
            "rec_increment": 0.02,
            "joint_increment": 0.03,
            "top1_A": 0, "top1_B": 0, "top1_C": 0, "top1_D": 0,
            "correct_A": 1, "correct_B": 1, "correct_C": 1, "correct_D": 1,
            "format_fail_A": 0, "format_fail_B": 0, "format_fail_C": 0, "format_fail_D": 0,
            "stale_hit_A": None, "stale_hit_B": None, "stale_hit_C": None, "stale_hit_D": None,
        }
        row.update(kw)
        return row

    def test_h1_boundaries_and_disjoint_categories(self):
        tau = 0.01
        rows = [
            self._row("r-support", kl_B=0.5, kl_C=0.1),
            self._row("r-reverse", kl_B=0.1, kl_C=0.5),
            self._row("r-eq", kl_B=0.001, kl_C=0.001),
            self._row("r-within-pos", kl_B=0.05, kl_C=0.045),
            self._row("r-boundary", kl_B=0.01 + tau, kl_C=0.01),
        ]
        hyp = T.hypothesis_summary(rows, tau)
        h1 = hyp["h1_evict"]
        self.assertEqual((h1["raw"]["b_gt_c"], h1["raw"]["c_gt_b"], h1["raw"]["b_eq_c"]), (3, 1, 1))
        sub = h1["single_channel_over_tau_subset"]
        self.assertEqual(sub["n_cases"], 4)
        self.assertEqual((sub["b_gt_c"], sub["c_gt_b"], sub["b_eq_c"]), (3, 1, 0))
        by = h1["by_tau"]
        self.assertEqual((by["support"]["n"], by["reverse"]["n"], by["insufficient"]["n"]), (1, 1, 3))
        self.assertEqual(by["support"]["case_ids"], ["r-support"])
        self.assertEqual(by["reverse"]["case_ids"], ["r-reverse"])
        self.assertEqual(set(by["insufficient"]["case_ids"]), {"r-eq", "r-within-pos", "r-boundary"})
        self.assertEqual(
            by["support"]["n"] + by["reverse"]["n"] + by["insufficient"]["n"], len(rows)
        )
        # metrics 行同样包含互斥计数
        mr = {(r["scope"], r["subset"]): r for r in S.build_metrics_rows(rows, tau)}
        row = mr[("kind", "kind=EVICT")]
        self.assertEqual(int(row["b_minus_c_gt_tau"]), 1)
        self.assertEqual(int(row["b_minus_c_lt_neg_tau"]), 1)
        self.assertEqual(int(row["b_minus_c_within_tau"]), 3)

    def test_h2_retract_clean_coupled_and_flips(self):
        tau = 0.01
        clean = [
            self._row(
                "c1", kind="RETRACT", subtype="clean", shared_first_token=False,
                kl_B=0.1, kl_C=0.5, kl_D=0.05, kv_restore_delta=-0.45,
                interaction=-0.55, correct_A=1, correct_B=0, correct_C=0, correct_D=1,
                stale_hit_A=0, stale_hit_B=1, stale_hit_C=1, stale_hit_D=0,
            ),
            self._row(
                "c2", kind="RETRACT", subtype="clean", shared_first_token=True,
                kl_B=0.05, kl_C=0.05, kl_D=0.3, kv_restore_delta=0.25,
                interaction=0.2, correct_A=1, correct_B=1, correct_C=1, correct_D=0,
                stale_hit_A=0, stale_hit_B=0, stale_hit_C=0, stale_hit_D=1,
            ),
        ]
        coupled = [
            self._row(
                "q1", kind="RETRACT", subtype="coupled", shared_first_token=False,
                kl_B=0.1, kl_C=0.2, kl_D=0.25, kv_restore_delta=0.05,
                interaction=-0.05, correct_A=1, correct_B=1, correct_C=0, correct_D=1,
                stale_hit_A=1, stale_hit_B=1, stale_hit_C=0, stale_hit_D=1,
            ),
        ]
        evict = [
            self._row("e1", kl_B=0.1, kl_C=0.05, kl_D=0.2, kv_restore_delta=0.15, interaction=0.05),
            self._row("e2", kl_B=0.05, kl_C=0.1, kl_D=0.1, kv_restore_delta=0.0, interaction=-0.05),
        ]
        rows = clean + coupled + evict
        hyp = T.hypothesis_summary(rows, tau)
        h2 = hyp["h2_retract"]
        self.assertEqual(h2["retract"]["n_cases"], 3)
        self.assertEqual(h2["retract"]["interaction"]["raw_negative"], 2)
        self.assertEqual(h2["retract"]["interaction"]["negative_over_tau"], 2)
        self.assertEqual(h2["clean"]["n_cases"], 2)
        self.assertEqual(h2["coupled"]["n_cases"], 1)
        # clean: c1 D 对 C 错（右转错）；c2 D 错 C 对（错转对）
        self.assertEqual(h2["clean"]["d2c_answer_flips_all"]["right_to_wrong"], 1)
        self.assertEqual(h2["clean"]["d2c_answer_flips_all"]["wrong_to_right"], 1)
        self.assertEqual(h2["clean"]["d2c_kl"]["worsened"], 1)
        self.assertEqual(h2["clean"]["d2c_kl"]["improved"], 1)
        # A 正确子集只含 c1（A 正确）；c2 A 也正确? both correct_A=1; make one A wrong:
        rows2 = [dict(r) for r in rows]
        rows2[1]["correct_A"] = 0  # c2 A 错
        hyp2 = T.hypothesis_summary(rows2, tau)
        h2b = hyp2["h2_retract"]["clean"]
        self.assertEqual(h2b["d2c_answer_flips_a_correct"]["n"], 1)
        self.assertEqual(h2b["d2c_answer_flips_a_correct"]["right_to_wrong"], 1)
        # 旧值分母与双向变化（clean c1: D=0,C=1 miss->hit；c2: A=0,B=0,C=0,D=1）
        st = h2["clean"]["stale"]
        self.assertEqual(st["denominator"], 2)
        self.assertEqual(st["hits"]["A"], 0)
        self.assertEqual(st["hits"]["D"], 1)
        self.assertAlmostEqual(st["rates"]["D"], 0.5)
        self.assertAlmostEqual(st["extra_residue"]["D"]["diff_rate"], 0.5)
        self.assertAlmostEqual(st["extra_residue"]["D"]["diff_percentage_points"], 50.0)
        self.assertEqual(st["d2c_transitions_all"]["miss_to_hit"], 1)
        # coupled q1: D hit,C miss => hit->miss
        self.assertEqual(h2["coupled"]["stale"]["d2c_transitions_all"]["hit_to_miss"], 1)
        # EVICT 对照
        ev = hyp["h2_retract"]["evict_comparison"]
        self.assertEqual(ev["n_cases"], 2)
        self.assertEqual(ev["negative_interaction_raw"], 1)
        self.assertEqual(ev["d2c_kl_improved"], 1)
        self.assertEqual(ev["d2c_kl_not_exceeded"], 1)

    def test_h3_gold_token_modes_common_strata_and_metrics_roundtrip(self):
        tau = 0.01
        rows = [
            self._row(
                "a1", kind="RETRACT", subtype="clean", shared_first_token=True,
                answer_type="literal", evidence_form="narrative", family="config_value",
                gold_tokens=2, kl_B=0.1, kl_C=0.2, kl_D=0.3,
                stale_hit_A=0, stale_hit_B=0, stale_hit_C=0, stale_hit_D=1,
            ),
            self._row(
                "a2", kind="RETRACT", subtype="coupled", shared_first_token=False,
                answer_type="integer", evidence_form="kv", family="test_failures",
                gold_tokens=1, kl_B=0.05, kl_C=0.1, kl_D=0.2,
                stale_hit_A=0, stale_hit_B=1, stale_hit_C=0, stale_hit_D=1,
            ),
            self._row(
                "a3", kind="EVICT", subtype="redundant", shared_first_token=None,
                answer_type="literal", evidence_form="kv", family="other",
                gold_tokens=3, kl_B=0.01, kl_C=0.02, kl_D=0.03,
            ),
            self._row(
                "a4", kind="RETRACT", subtype="clean", shared_first_token=False,
                answer_type="integer", evidence_form="kv", family="config_value",
                gold_tokens=1, d_bucket="[1024,+inf)", position_bucket="mid",
                kl_B=0.02, kl_C=0.04, kl_D=0.03,
                stale_hit_A=0, stale_hit_B=1, stale_hit_C=0, stale_hit_D=0,
            ),
        ]
        hyp = T.hypothesis_summary(rows, tau)
        h3 = hyp["h3_strata"]["fields"]
        self.assertEqual(h3["gold_token_mode"]["single"]["n_cases"], 2)
        self.assertEqual(h3["gold_token_mode"]["multi"]["n_cases"], 2)
        self.assertEqual(h3["shared_first_token"]["true"]["n_cases"], 1)
        self.assertEqual(h3["shared_first_token"]["false"]["n_cases"], 2)
        self.assertEqual(h3["shared_first_token"]["null"]["n_cases"], 1)
        self.assertEqual(h3["answer_type"]["integer"]["n_cases"], 2)
        self.assertEqual(h3["answer_type"]["literal"]["n_cases"], 2)
        self.assertEqual(h3["evidence_form"]["narrative"]["n_cases"], 1)
        self.assertEqual(h3["evidence_form"]["kv"]["n_cases"], 3)
        self.assertEqual(h3["family"]["config_value"]["n_cases"], 2)
        self.assertIn("coverage", h3["gold_token_mode"]["single"])
        self.assertIn("keep_B", h3["gold_token_mode"]["single"])
        self.assertIn("kl_D_median", h3["gold_token_mode"]["single"])
        # 共同分层：一个组合两语义共同覆盖，一个仅 RETRACT
        common = hyp["common_strata"]
        self.assertEqual(len(common), 2)
        both = [c for c in common if c["has_both_semantics"]]
        single = [c for c in common if not c["has_both_semantics"]]
        self.assertEqual(len(both), 1)
        self.assertEqual(both[0]["kinds_present"], ["EVICT", "RETRACT"])
        self.assertFalse(both[0]["allow_semantic_attribution"])
        self.assertTrue(both[0]["allow_descriptive_comparison"])
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["kinds_present"], ["RETRACT"])
        self.assertFalse(single[0]["allow_semantic_attribution"])
        self.assertFalse(single[0]["allow_descriptive_comparison"])
        # 落盘 CSV 读回并独立复算全部指标
        metrics_rows = S.build_metrics_rows(rows, tau)
        with tempfile.TemporaryDirectory() as tmp:
            c_dir = Path(tmp) / "c"
            c_dir.mkdir(parents=True)
            # 构造 paired.csv 需含全部列；通过 make_paired_row 生成不现实，直接写原始行
            paired_path = c_dir / "paired.csv"
            U.write_csv(paired_path, rows, T.C_PAIRED_COLUMNS)
            metrics_path = c_dir / "metrics.csv"
            S.write_metrics_csv(metrics_path, metrics_rows)
            read_back = T.Bm._read_csv_dicts(metrics_path)
            header = set(read_back[0].keys())
            for col in (
                "stale_n", "single_channel_over_tau_n",
                "b_minus_c_gt_tau", "b_minus_c_lt_neg_tau", "b_minus_c_within_tau",
                "interaction_neg_over_tau", "interaction_pos_over_tau", "common_coverage",
            ):
                self.assertIn(col, header)
            recomputed = T._recompute_metrics_from_csv(paired_path, tau)
            self.assertEqual(T._metrics_match(metrics_rows, recomputed), [])
            by_sub = {(r["scope"], r["subset"]): r for r in read_back}
            common_row = by_sub[("common_stratum", "kind=EVICT|delta_bucket=[0,256)|d_bucket=[256,1024)|position_bucket=front")]
            self.assertEqual(common_row["common_coverage"], "both_kinds")
            single_row = by_sub[("common_stratum", "kind=RETRACT|delta_bucket=[0,256)|d_bucket=[1024,+inf)|position_bucket=mid")]
            self.assertEqual(single_row["common_coverage"], "RETRACT_only")
    def test_restore_delta_mean_median_csv_summary_and_report(self):
        tau = 0.01
        rows = [
            self._row("m1", kind="RETRACT", subtype="clean", kv_restore_delta=-0.01, kl_B=0.05, kl_C=0.10, kl_D=0.09, stale_hit_A=0, stale_hit_B=0, stale_hit_C=0, stale_hit_D=0),
            self._row("m2", kind="RETRACT", subtype="clean", kv_restore_delta=0.00, kl_B=0.05, kl_C=0.10, kl_D=0.10, stale_hit_A=0, stale_hit_B=0, stale_hit_C=0, stale_hit_D=0),
            self._row("m3", kind="RETRACT", subtype="clean", kv_restore_delta=0.04, kl_B=0.05, kl_C=0.10, kl_D=0.14, stale_hit_A=0, stale_hit_B=0, stale_hit_C=0, stale_hit_D=0),
        ]
        summary = S.summarize_rows(rows, tau, scope="all", subset="all")
        self.assertAlmostEqual(float(summary["kv_restore_delta_mean"]), 0.01, places=12)
        self.assertAlmostEqual(float(summary["kv_restore_delta_median"]), 0.0, places=12)
        self.assertEqual(S.summarize_rows([], tau, scope="empty", subset="empty")["kv_restore_delta_mean"], S.NA)
        hyp = T.hypothesis_summary(rows, tau)
        for key in ("retract", "clean"):
            block = hyp["h2_retract"][key]
            self.assertAlmostEqual(float(block["d2c_kl"]["mean"]), 0.01, places=12)
            self.assertAlmostEqual(float(block["d2c_kl"]["median"]), 0.0, places=12)
            self.assertAlmostEqual(float(block["metrics"]["kv_restore_delta_mean"]), 0.01, places=12)
            self.assertAlmostEqual(float(block["metrics"]["kv_restore_delta_median"]), 0.0, places=12)
            self.assertIn("kv_restore_delta_mean", S.METRIC_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            c_dir = run / "c"
            c_dir.mkdir(parents=True)
            paired_path = c_dir / "paired.csv"
            U.write_csv(paired_path, rows, T.C_PAIRED_COLUMNS)
            metrics_rows = S.build_metrics_rows(rows, tau)
            metrics_path = c_dir / "metrics.csv"
            S.write_metrics_csv(metrics_path, metrics_rows)
            read_back = T.Bm._read_csv_dicts(metrics_path)
            header = set(read_back[0].keys())
            self.assertIn("kv_restore_delta_mean", header)
            self.assertIn("kv_restore_delta_median", header)
            row = next(r for r in read_back if r["scope"] == "all" and r["subset"] == "all")
            self.assertAlmostEqual(float(row["kv_restore_delta_mean"]), 0.01, places=10)
            self.assertAlmostEqual(float(row["kv_restore_delta_median"]), 0.0, places=10)
            recomputed = T._recompute_metrics_from_csv(paired_path, tau)
            self.assertEqual(T._metrics_match(metrics_rows, recomputed), [])
            status = {
                "run_id": run.name,
                "split": "explore",
                "status": "pass",
                "counts": {"explore_cases": 3, "group_records": 12, "paired_rows": 3, "holdout_cases": 0, "holdout_predictions": 0},
                "frozen_scale_validation": {"default": False},
                "tau_kl_frozen": tau,
                "max_new_tokens": 32,
                "diagnostic_corrections": [],
                "hypotheses_sha256": "0" * 64,
            }
            T._write_c_report(run, status=status, metric_rows=metrics_rows, paired_rows=rows, hyp=hyp)
            report = (run / "report.md").read_text(encoding="utf-8")
            self.assertIn("E_D−E_C 中位/均值", report)
            self.assertIn("0 / 0.01", report)
            self.assertIn("可做分层描述性对照", report)
            self.assertNotIn("可做语义归因", report)


if __name__ == "__main__":
    unittest.main()
