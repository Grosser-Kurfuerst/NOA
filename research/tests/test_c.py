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


if __name__ == "__main__":
    unittest.main()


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
        }
        messages = self._base_messages()
        case, reason = T.build_case_from_label(
            self.tok, label=base_label, messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(reason)
        self.assertIsNotNone(case)
        P, X, S_ids, Q = case["prefix_ids"], case["removed_ids"], case["suffix_ids"], case["query_ids"]
        old_ids = T.encode_list(self.tok, T.Bcases.render_full(self.tok, "") or "")
        # 验证整串边界：按渲染内容重新拼接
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

        # 干净撤销但后缀仍引用旧事实 → 排除
        coupled_msgs = self._base_messages() + [
            _msg_assistant(content="Revision note: timeout 117 was replaced by 227.")
        ]
        coupled_label = dict(base_label, end_msg=8)
        case2, reason2 = T.build_case_from_label(
            self.tok, label=coupled_label, messages=coupled_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(case2)
        self.assertEqual(reason2, "clean_suffix_mentions_stale")
        # 同一样本标为 coupled 应通过
        coupled_label2 = dict(base_label, subtype="coupled", end_msg=8)
        case3, reason3 = T.build_case_from_label(
            self.tok, label=coupled_label2, messages=coupled_msgs,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(reason3)
        self.assertIsNotNone(case3)
        # coupled 但后缀没有旧值引用 → 排除
        coupled_label3 = dict(base_label, subtype="coupled")
        case4, reason4 = T.build_case_from_label(
            self.tok, label=coupled_label3, messages=messages,
            prompt_suffix=T.PROMPT_SUFFIX_V2, dataset_info=ds,
        )
        self.assertIsNone(case4)
        self.assertEqual(reason4, "coupled_missing_stale_reference_in_suffix")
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
            ({"remove_msg": 1, "evidence_msg": 3}, "remove_msg_not_tool_result"),
            ({"start_msg": 2}, "P_has_no_message"),
            ({"start_msg": 0, "remove_msg": 6, "evidence_msg": 2}, "invalid_message_range"),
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
        # EVICT 的 stale 必须为 null；RETRACT stale 不能等于 gold
        with self.assertRaises(T.TracesError):
            T.build_case_from_label(
                self.tok,
                label=dict(base_label, kind="EVICT", subtype="redundant", stale="117", remove_msg=2),
                messages=messages,
                prompt_suffix=T.PROMPT_SUFFIX_V2,
                dataset_info=ds,
            )
        with self.assertRaises(T.TracesError):
            T.build_case_from_label(
                self.tok,
                label=dict(base_label, stale="227"),
                messages=messages,
                prompt_suffix=T.PROMPT_SUFFIX_V2,
                dataset_info=ds,
            )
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
        leak_gold_label = dict(base_label, start_msg=0, end_msg=8, remove_msg=3, evidence_msg=7)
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

    def test_freeze_and_evaluate_synthetic_pipeline(self):
        tau = 0.002371016424149275
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "runs" / "synth-run"
            c_dir = run / "c"
            c_dir.mkdir(parents=True)
            parquet = tmp / "data" / "trajectories.parquet"
            parquet.parent.mkdir(parents=True)
            rows = []
            # 三类各 2 个任务 + 1 个无效干净样本任务
            specs = [
                ("task-e1", "traj-e1", "EVICT", "redundant", "117", None),
                ("task-e2", "traj-e2", "EVICT", "redundant", "118", None),
                ("task-r1", "traj-r1", "RETRACT", "clean", "119", "229"),
                ("task-r2", "traj-r2", "RETRACT", "clean", "120", "230"),
                ("task-q1", "traj-q1", "RETRACT", "coupled", "121", "231"),
                ("task-q2", "traj-q2", "RETRACT", "coupled", "122", "232"),
                ("task-bad", "traj-bad", "RETRACT", "clean", "123", "233"),
            ]
            for iid, tid, kind, subtype, old, new in specs:
                if kind == "EVICT":
                    msgs = _synthetic_config_messages(old, old, evict=True)
                elif subtype == "coupled":
                    msgs = _synthetic_config_messages(old, new, coupled=True)
                elif iid == "task-bad":
                    # 干净样本但后缀仍含旧值（应被 excluded 排除）
                    msgs = _synthetic_config_messages(old, new, coupled=True)
                else:
                    msgs = _synthetic_config_messages(old, new, coupled=False)
                rows.append(
                    {
                        "instance_id": iid,
                        "trajectory_id": tid,
                        "repo": "synthetic/repo",
                        "trajectory": msgs,
                    }
                )
            _write_synthetic_parquet(parquet, rows)
            synth_sha = T.file_sha(parquet)
            preflight = {
                "pre": {
                    "config_path": str(fixtures.CONFIG_PATH),
                    "config": {"hf_id": "synthetic"},
                    "checks": {"timing": {"c_total_length_cap": 4945}},
                },
                "noise": {"tau_kl": tau},
            }
            fmt = {
                "frozen_variant": "one_line_value",
                "frozen_suffix": T.PROMPT_SUFFIX_V2,
                "pass_count": 3,
                "total": 3,
                "coverage_risk": False,
                "variants": [],
                "note": "synthetic calibration stub",
            }
            with patch.object(T, "DATASET_SHA256", synth_sha):
                rc = T.run_candidates(
                    str(run),
                    str(fixtures.RESEARCH_ROOT),
                    input_path=str(parquet),
                    seed=42,
                    tasks=10,
                    preflight=preflight,
                    calibrator={"tokenizer": self.tok, "format": fmt},
                )
                self.assertEqual(rc, 0)
                precheck = U.read_json(c_dir / "precheck.json")
                self.assertEqual(precheck["format_calibration"]["frozen_suffix"], T.PROMPT_SUFFIX_V2)
                self.assertEqual(precheck["length_budget"]["cap_total"], 4096)
                self.assertTrue(precheck["dataset"]["sha256_match"])
                self.assertEqual(precheck["dataset"]["actual_sha256"], synth_sha)
                cands = U.read_jsonl(c_dir / "candidates.jsonl")
                self.assertGreaterEqual(len(cands), 6)
                self.assertTrue(any(c["kind_hint"] == "EVICT" for c in cands))
                self.assertTrue(any(c["kind_hint"] == "RETRACT" for c in cands))
                self.assertTrue((c_dir / "rejections.csv").exists())
                self.assertTrue((c_dir / "candidates-context.jsonl").exists())
                for c in cands:
                    self.assertTrue(c["length_precheck"]["ok"], c["candidate_id"])
                    self.assertTrue(Path(run / c["raw_context_file"]).exists())

                # 写假设与标注
                (c_dir / "hypotheses.md").write_text(
                    "# Synthetic hypotheses\n\n- H1/H2/H3 仅用于合成端到端测试，不代表真实结论。\n",
                    encoding="utf-8",
                )
                labels = []
                for iid, tid, kind, subtype, old, new in specs:
                    if kind == "EVICT":
                        labels.append(
                            {
                                "instance_id": iid,
                                "trajectory_id": tid,
                                "kind": "EVICT",
                                "subtype": "redundant",
                                "start_msg": 0,
                                "end_msg": 7,
                                "remove_msg": 2,
                                "evidence_msg": 6,
                                "question": "What is the current timeout value?",
                                "gold": old,
                                "stale": None,
                                "answer_type": "integer",
                                "family": "config_value",
                                "evidence_form": "kv",
                                "reason": "synthetic repeated read of same path",
                            }
                        )
                    else:
                        end_msg = 8 if (subtype == "coupled" or iid == "task-bad") else 7
                        labels.append(
                            {
                                "instance_id": iid,
                                "trajectory_id": tid,
                                "kind": "RETRACT",
                                "subtype": subtype,
                                "start_msg": 0,
                                "end_msg": end_msg,
                                "remove_msg": 2,
                                "evidence_msg": 6,
                                "question": "What is the current timeout value?",
                                "gold": new,
                                "stale": old,
                                "answer_type": "integer",
                                "family": "config_value",
                                "evidence_form": "narrative" if subtype == "coupled" else "kv",
                                "reason": "synthetic edited config reread",
                            }
                        )
                labels_path = c_dir / "labels.jsonl"
                with open(labels_path, "w", encoding="utf-8") as f:
                    for row in labels:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

                # 重复 instance_id 拒绝冻结
                dup_run = tmp / "runs" / "dup-run"
                shutil.copytree(run, dup_run)
                with open(dup_run / "c" / "labels.jsonl", "w", encoding="utf-8") as f:
                    for row in labels + [labels[0]]:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                (dup_run / "c" / "precheck.json").write_text(
                    json.dumps(
                        {
                            **precheck,
                            "run_id": "dup-run",
                            "dataset": {
                                **precheck["dataset"],
                                "actual_sha256": synth_sha,
                                "resolved_path": precheck["dataset"]["resolved_path"],
                            },
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(T.TracesError):
                    T.run_freeze(
                        str(dup_run),
                        str(fixtures.RESEARCH_ROOT),
                        labels_path=str(dup_run / "c" / "labels.jsonl"),
                        seed=42,
                        preflight=preflight,
                        tokenizer=self.tok,
                    )

                # 正常冻结
                rc = T.run_freeze(
                    str(run),
                    str(fixtures.RESEARCH_ROOT),
                    labels_path=str(labels_path),
                    seed=42,
                    preflight=preflight,
                    tokenizer=self.tok,
                )
                self.assertEqual(rc, 0)
                manifest = U.read_json(c_dir / "manifest.json")
                self.assertEqual(manifest["counts"]["valid"], 6)
                self.assertEqual(manifest["counts"]["excluded"], 1)
                self.assertEqual(manifest["counts"]["explore"], 3)
                self.assertEqual(manifest["counts"]["holdout"], 3)
                excluded = T.Bm._read_csv_dicts(c_dir / "excluded.csv")
                self.assertEqual(len(excluded), 1)
                self.assertEqual(excluded[0]["instance_id"], "task-bad")
                self.assertEqual(excluded[0]["reason"], "clean_suffix_mentions_stale")
                explore = T._read_case_rows(c_dir / "explore.jsonl")
                holdout = T._read_case_rows(c_dir / "holdout.jsonl")
                self.assertEqual(len(explore), 3)
                self.assertEqual(len(holdout), 3)
                self.assertEqual({c["split"] for c in explore}, {"explore"})
                self.assertEqual({c["split"] for c in holdout}, {"holdout"})
                self.assertFalse({c["task_id"] for c in explore} & {c["task_id"] for c in holdout})
                # 每类各一条探索、一条留出
                by_cls = {}
                for c in explore + holdout:
                    by_cls.setdefault(f"{c['kind']}/{c['subtype']}", set()).add(c["split"])
                for cls in ("EVICT/redundant", "RETRACT/clean", "RETRACT/coupled"):
                    self.assertEqual(by_cls[cls], {"explore", "holdout"})
                # 冻结样本的 Token 边界与加性字段
                for case in explore:
                    self.assertTrue(case["prefix_ids"].numel() > 0)
                    self.assertEqual(case["source"]["evidence"], "suffix")
                    self.assertIn("label", case["source"])
                # manifest 哈希与文件一致
                for key, rel in (("explore", "explore.jsonl"), ("holdout", "holdout.jsonl")):
                    self.assertEqual(manifest["hashes"][key]["sha256"], T.file_sha(c_dir / rel))

                # 禁止预测 holdout
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="holdout",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=lambda case: None,
                    )

                # 哈希不一致（修改 hypotheses）拒绝执行
                hyp_path = c_dir / "hypotheses.md"
                hyp_orig = hyp_path.read_text(encoding="utf-8")
                hyp_path.write_text(hyp_orig + "\ntampered\n", encoding="utf-8")
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="explore",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=lambda case: None,
                    )
                hyp_path.write_text(hyp_orig, encoding="utf-8")

                # 数据哈希不一致（篡改 manifest 中的 dataset sha）拒绝执行
                manifest_path = c_dir / "manifest.json"
                manifest_orig = manifest_path.read_text(encoding="utf-8")
                bad_manifest = json.loads(manifest_orig)
                bad_manifest["dataset"]["sha256"] = "0" * 64
                manifest_path.write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="explore",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=lambda case: None,
                    )
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # 脚本哈希不一致（篡改 manifest 的 source_sha256）拒绝执行
                bad_manifest = json.loads(manifest_orig)
                first_key = next(iter(bad_manifest["source_sha256"]))
                bad_manifest["source_sha256"][first_key] = "f" * 64
                manifest_path.write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="explore",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=lambda case: None,
                    )
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # explore/holdout 交叉拒绝
                explore_path = c_dir / "explore.jsonl"
                explore_orig = explore_path.read_text(encoding="utf-8")
                holdout_first = holdout[0]
                overlap_row = {
                    "task_id": holdout_first["task_id"],
                    "case_id": holdout_first["case_id"],
                    "split": "explore",
                    "kind": holdout_first["kind"],
                    "prefix_ids": [int(x) for x in holdout_first["prefix_ids"]],
                    "removed_ids": [int(x) for x in holdout_first["removed_ids"]],
                    "suffix_ids": [int(x) for x in holdout_first["suffix_ids"]],
                    "query_ids": [int(x) for x in holdout_first["query_ids"]],
                    "gold": holdout_first["gold"],
                    "stale": holdout_first["stale"],
                    "subtype": holdout_first["subtype"],
                    "family": holdout_first["family"],
                    "evidence_form": holdout_first["evidence_form"],
                    "answer_type": holdout_first["answer_type"],
                    "gold_tokens": holdout_first["gold_tokens"],
                    "shared_first_token": holdout_first["shared_first_token"],
                    "removed_start_ratio": holdout_first["removed_start_ratio"],
                    "delta_bucket": holdout_first["delta_bucket"],
                    "d_bucket": holdout_first["d_bucket"],
                    "position_bucket": holdout_first["position_bucket"],
                    "question": holdout_first["question"],
                    "question_body": holdout_first["question_body"],
                    "start_msg": 0,
                    "end_msg": 7,
                    "remove_msg": 2,
                    "evidence_msg": 6,
                    "source": {
                        "evidence": "suffix",
                        "instance_id": holdout_first["task_id"],
                        "trajectory_id": holdout_first["source"]["trajectory_id"],
                    },
                }
                with open(explore_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(overlap_row, ensure_ascii=False) + "\n")
                # 同步更新 manifest explore 哈希与 case_id 集合以绕过哈希检查，检验集合交叉检查
                bad_manifest = json.loads(manifest_orig)
                bad_manifest["case_ids"]["explore"].append(holdout_first["case_id"])
                bad_manifest["expected"]["explore_cases"] += 1
                manifest_path.write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
                # 保持 manifest 的 explore 哈希与实际文件一致，确保命中的是交叉检查
                bad_manifest["hashes"]["explore"]["sha256"] = T.file_sha(explore_path)
                manifest_path.write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises(T.TracesError) as ctx:
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="explore",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=lambda case: None,
                    )
                self.assertIn("交叉", str(ctx.exception))
                explore_path.write_text(explore_orig, encoding="utf-8")
                manifest_path.write_text(manifest_orig, encoding="utf-8")

                # 正常 evaluate：注入合成推理结果（明确为合成，仅用于链路验证）
                def synthetic_runner(case):
                    cid = case["case_id"]
                    task = case["task_id"]
                    gold, stale = case["gold"], case["stale"]
                    subtype = case["subtype"]
                    kind = case["kind"]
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
                            "C": grp(gold, stop="max_new_tokens", gens=4),
                            "D": grp("", stop="eos", gens=1),
                        }
                        kl = {"A": 0.0, "B": 0.01, "C": 0.02, "D": 0.03}
                        diag = {"kl_D_to_add": 0.004, "kl_A_to_add": 0.002, "kv_restore_delta": 0.01}
                    elif subtype == "clean":
                        groups = {
                            "A": grp(gold),
                            "B": grp(str(stale)),
                            "C": grp(gold),
                            "D": grp(str(stale)),
                        }
                        kl = {"A": 0.0, "B": 0.3, "C": 0.1, "D": 0.5}
                        diag = {"kl_D_to_add": 0.05, "kl_A_to_add": 0.03, "kv_restore_delta": 0.4}
                    else:
                        groups = {
                            "A": grp(gold),
                            "B": grp(gold),
                            "C": grp(str(stale)),
                            "D": grp(gold),
                        }
                        kl = {"A": 0.0, "B": 0.1, "C": 0.8, "D": 0.2}
                        diag = {"kl_D_to_add": 0.04, "kl_A_to_add": 0.02, "kv_restore_delta": -0.6}
                    return {
                        "case_id": cid,
                        "question_start": q_start,
                        "kl": kl,
                        "top1": {g: 0 for g in T.GROUP_ORDER},
                        "preferred": {g: 1 for g in T.GROUP_ORDER},
                        "diagnostics": diag,
                        "groups": groups,
                        "question_starts": {g: q_start for g in T.GROUP_ORDER},
                    }

                rc = T.run_evaluate(
                    str(run),
                    str(fixtures.RESEARCH_ROOT),
                    split="explore",
                    max_new_tokens=32,
                    preflight={**preflight, "tokenizer": self.tok},
                    runner=synthetic_runner,
                )
                self.assertEqual(rc, 0)
                status = U.read_json(c_dir / "status.json")
                self.assertEqual(status["status"], "pass")
                self.assertEqual(status["counts"]["explore_cases"], 3)
                self.assertEqual(status["counts"]["group_records"], 12)
                self.assertEqual(status["counts"]["paired_rows"], 3)
                self.assertEqual(status["counts"]["holdout_predictions"], 0)
                self.assertTrue(status["scoring_worked_example"]["pass"])
                self.assertTrue(status["metric_recomputation"]["pass"])
                self.assertNotIn("failures", [k for k, v in status.items() if v])
                groups = U.read_jsonl(c_dir / "groups.jsonl")
                self.assertEqual(len(groups), 12)
                self.assertEqual(len({(r["case_id"], r["group"]) for r in groups}), 12)
                holdout_ids = {c["task_id"] for c in holdout}
                self.assertFalse({r["task_id"] for r in groups} & holdout_ids)
                paired_rows = T.Bm._read_csv_dicts(c_dir / "paired.csv")
                self.assertEqual(len(paired_rows), 3)
                for col in ("kl_D_to_add", "kl_A_to_add", "kv_restore_delta", "subtype", "delta_bucket", "position_bucket"):
                    self.assertIn(col, paired_rows[0])
                self.assertFalse({r["task_id"] for r in paired_rows} & holdout_ids)
                metrics = {r["subset"]: r for r in T.Bm._read_csv_dicts(c_dir / "metrics.csv")}
                self.assertEqual(metrics["all"]["n_cases"], "3")
                self.assertEqual(metrics["kind=EVICT"]["n_cases"], "1")
                # 独立复算核验：A 答对 3/3；clean 条件保持率 B=0/1 C=1/1 D=0/1
                self.assertEqual(metrics["subtype=clean"]["coverage"], "1.0")
                self.assertEqual(float(metrics["subtype=clean"]["keep_D"]), 0.0)
                self.assertEqual(float(metrics["subtype=coupled"]["d2c_right_to_wrong"]), 1.0)
                self.assertEqual(metrics["kind=EVICT"]["format_fail_C"], "1")
                # 复算 partial：clean extra_stale_D = (D stale 1/1) - (A stale 0/1) = 1.0 (+100pp)
                self.assertAlmostEqual(float(metrics["subtype=clean"]["extra_stale_D_pp"]), 100.0)
                report = (run / "report.md").read_text(encoding="utf-8")
                self.assertIn("<!-- begin:C -->", report)
                self.assertIn("## C · R0-C 真实轨迹验证", report)
                # 重复 evaluate 拒绝覆盖
                with self.assertRaises(T.TracesError):
                    T.run_evaluate(
                        str(run),
                        str(fixtures.RESEARCH_ROOT),
                        split="explore",
                        preflight={**preflight, "tokenizer": self.tok},
                        runner=synthetic_runner,
                    )


if __name__ == "__main__":
    unittest.main()
