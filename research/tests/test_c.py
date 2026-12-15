"""R0-C 单元测试：完整答案生成路径、traces 数据处理/冻结、评分与汇总。"""
from __future__ import annotations

import unittest

import torch

from noa_r0 import diagnostics as Diag
from noa_r0 import generate as G
from noa_r0 import runtime as R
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
        # 单独预填充一份缓存，探测喂入 token 3 后的下一步 logits
        probe_cache = R.prefill(self.model, ids)
        lg, _ = R.continue_tokens(
            self.model, probe_cache, torch.tensor([3], dtype=torch.long), block_size=1
        )
        next_tok = U.top1_token(lg)
        self.assertNotEqual(next_tok, 3)

        first_logits = torch.full((fixtures.TINY_VOCAB,), -10.0)
        first_logits[3] = 10.0
        cache = R.prefill(self.model, ids)
        q_end = R.kv_length(cache)
        fake_tok = _FakeTokenizer(eos_id=next_tok)
        gen = G._generate_from_cache(
            self.model, fake_tok, cache, q_end, first_logits, max_new_tokens=8, eos_ids={next_tok}
        )
        self.assertEqual(gen["generated_ids"], [3, next_tok])
        self.assertEqual(gen["answer_token_ids"], [3])
        self.assertEqual(gen["stop_reason"], "eos")
        self.assertTrue(gen["eos_hit"])
        self.assertEqual(gen["first_token_id"], 3)
        self.assertEqual(gen["text"], "3")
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
