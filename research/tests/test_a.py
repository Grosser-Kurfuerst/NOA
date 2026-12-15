"""R0-A 单元 / 集成测试：运行时、状态操作、快照隔离与指标。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from noa_r0 import check as Acheck
from noa_r0 import runtime as R
from noa_r0 import util as U
from tests import fixtures


class TestTinyRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fixtures.tiny_model()
        cls.info = R.describe(cls.model, None, None)
        cls.rope = R.rope_spec(cls.model)

    def ids(self, n: int, seed: int = 0) -> torch.Tensor:
        return fixtures.tiny_ids(n, seed)

    def test_describe_and_rope_spec(self):
        info = self.info
        self.assertEqual(info["model_class"], "Qwen3_5ForCausalLM")
        self.assertEqual(info["text_model_class"], "Qwen3_5TextModel")
        self.assertEqual(info["dtype"], "bfloat16")
        self.assertTrue(info["device"].startswith("cuda"))
        self.assertEqual(info["num_hidden_layers"], 32)
        self.assertEqual(info["num_attention_layers"], 8)
        self.assertEqual(info["num_recurrent_layers"], 24)
        self.assertEqual(info["head_dim"], 256)
        self.assertEqual(info["linear_num_value_heads"], 32)
        self.assertEqual(self.rope.head_dim, 256)
        self.assertEqual(self.rope.rotary_dim, 64)
        self.assertEqual(tuple(self.rope.inv_freq.shape), (32,))
        self.assertEqual(self.rope.rope_type, "default")

    def test_prefill_probe_and_default_position(self):
        P = self.ids(20, 0)
        Q = self.ids(3, 1)
        live = R.prefill(self.model, P)
        self.assertEqual(R.kv_length(live), 20)
        snap = R.snapshot(live)
        for feed in R.FEEDS:
            c1 = R.restore(self.model, snap, snap)
            c2 = R.restore(self.model, snap, snap)
            lg1, a1 = R.probe(self.model, c1, Q, feed, explicit_position=True)
            lg2, a2 = R.probe(self.model, c2, Q, feed, explicit_position=False)
            self.assertEqual(R.kv_length(a1), 23)
            self.assertEqual(R.kv_length(a2), 23)
            # 显式 position_ids 与模型默认推导位置必须一致
            self.assertLessEqual(U.max_abs_diff(lg1, lg2), 1e-4)
            self.assertEqual(lg1.dtype, torch.float32)
            self.assertEqual(lg1.numel(), fixtures.TINY_VOCAB)
            self.assertTrue(torch.isfinite(lg1).all())

    def test_continue_tokens_block_modes(self):
        P = self.ids(10, 2)
        tail = self.ids(7, 3)
        live = R.prefill(self.model, P)
        R.continue_tokens(self.model, live, tail, block_size=None)
        self.assertEqual(R.kv_length(live), 17)
        live2 = R.prefill(self.model, P)
        for bs in (1, 3):
            cache = R.restore(self.model, R.snapshot(live2), R.snapshot(live2))
            R.continue_tokens(self.model, cache, tail, block_size=bs)
            self.assertEqual(R.kv_length(cache), 17)

    def test_restore_validation_errors(self):
        live = R.prefill(self.model, self.ids(12, 4))
        snap = R.snapshot(live)
        attn_layers, rec_layers = R._cache_layer_kinds(self.model)

        kv = {i: e for i, e in snap.kv.items() if i != attn_layers[0]}
        with self.assertRaises(R.StateValidationError):
            R.restore(self.model, R.CacheSnapshot(kv=kv, rec=snap.rec), snap)

        rec = {i: e for i, e in snap.rec.items() if i != rec_layers[0]}
        with self.assertRaises(R.StateValidationError):
            R.restore(self.model, snap, R.CacheSnapshot(kv=snap.kv, rec=rec))

        rec_bad = {
            i: {
                "recurrent_states": e["recurrent_states"],
                "conv_states": None if i == rec_layers[0] else e["conv_states"],
            }
            for i, e in snap.rec.items()
        }
        with self.assertRaises(R.StateValidationError):
            R.restore(self.model, snap, R.CacheSnapshot(kv=snap.kv, rec=rec_bad))

        kv2 = {i: {"keys": e["keys"], "values": e["values"]} for i, e in snap.kv.items()}
        first = attn_layers[0]
        kv2[first] = {
            "keys": kv2[first]["keys"][..., :-1, :],
            "values": kv2[first]["values"][..., :-1, :],
        }
        with self.assertRaises(R.StateValidationError):
            R.restore(self.model, R.CacheSnapshot(kv=kv2, rec=snap.rec), snap)

        cache = R.restore(self.model, snap, snap)
        with self.assertRaises(RuntimeError):
            R.forward_chunk(self.model, cache, self.ids(1, 5), start=99)

    def test_probe_rejects_bad_feed(self):
        live = R.prefill(self.model, self.ids(4, 6))
        with self.assertRaises(ValueError):
            R.probe(self.model, live, self.ids(2, 7), feed="bad-mode")

    def test_restore_copies_isolated_and_source_unchanged(self):
        live = R.prefill(self.model, self.ids(16, 8))
        snap = R.snapshot(live)
        snap_ref = Acheck.clone_snapshot(snap)
        c1 = R.restore(self.model, snap, snap)
        c2 = R.restore(self.model, snap, snap)
        for i in range(len(c1.layers)):
            for attr in ("keys", "values", "recurrent_states", "conv_states"):
                t1 = getattr(c1.layers[i], attr, None)
                t2 = getattr(c2.layers[i], attr, None)
                if t1 is not None and t2 is not None:
                    self.assertNotEqual(t1.data_ptr(), t2.data_ptr())
        c2_ref = Acheck.clone_snapshot(R.snapshot(c2))
        R.probe(self.model, c1, self.ids(3, 9), "tokenwise")
        ok, reason = Acheck._snapshot_equal(snap, snap_ref)
        self.assertTrue(ok, reason)
        ok2, reason2 = Acheck._snapshot_equal(R.snapshot(c2), c2_ref)
        self.assertTrue(ok2, reason2)


class TestRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tok, cls.info = fixtures.real_model()

    def test_runtime_description_and_layers(self):
        info = self.info
        self.assertEqual(info["model_class"], "Qwen3_5ForCausalLM")
        self.assertEqual(info["text_model_class"], "Qwen3_5TextModel")
        self.assertEqual(info["dtype"], "bfloat16")
        self.assertTrue(info["device"].startswith("cuda"))
        self.assertEqual(info["num_hidden_layers"], 32)
        self.assertEqual(info["num_attention_layers"], 8)
        self.assertEqual(info["num_recurrent_layers"], 24)
        self.assertEqual(info["head_dim"], 256)
        self.assertEqual(info["linear_num_value_heads"], 32)
        self.assertEqual(info["linear_conv_kernel_dim"], 4)
        self.assertEqual(info["layer_types"].count("full_attention"), 8)
        self.assertEqual(info["layer_types"].count("linear_attention"), 24)
        rope = R.rope_spec(self.model)
        self.assertEqual(rope.rotary_dim, 64)
        self.assertEqual(tuple(rope.inv_freq.shape), (32,))

    def test_snapshot_isolation_real_model(self):
        ids = R.encode_ids(self.tok, "Service log: " + "ok " * 40)
        query = R.encode_ids(self.tok, "\nWhat is the status?")
        res = Acheck.snapshot_isolation_checks(self.model, ids, query, self.info)
        self.assertTrue(res["pass"], res["failures"])
        self.assertEqual(res["structure"]["kv_layers"], 8)
        self.assertEqual(res["structure"]["rec_layers"], 24)
        self.assertEqual(res["structure"]["rec_nonempty"], 24)
        self.assertFalse(res["copies_share_storage"])
        self.assertTrue(res["source_snapshot_unchanged"])
        self.assertTrue(res["untouched_copy_unchanged"])
        self.assertTrue(all(v["raised"] for v in res["negative_checks"].values()))

    def test_position_equivalence_real_model(self):
        text = "Here is some Python code:\n" + "\n".join(
            f"line {i}: value {i * 3}" for i in range(8)
        )
        P = R.encode_ids(self.tok, text)
        Q = R.encode_ids(self.tok, "\nWhat is the output? Answer with a single word.")
        live = R.prefill(self.model, P)
        snap = R.snapshot(live)
        del live
        for feed in ("tokenwise", "chunked"):
            c1 = R.restore(self.model, snap, snap)
            c2 = R.restore(self.model, snap, snap)
            l1, a1 = R.probe(self.model, c1, Q, feed, explicit_position=True)
            l2, a2 = R.probe(self.model, c2, Q, feed, explicit_position=False)
            self.assertEqual(R.kv_length(a1), int(P.numel() + Q.numel()))
            self.assertEqual(R.kv_length(a2), int(P.numel() + Q.numel()))
            self.assertLessEqual(U.max_abs_diff(l1, l2), 1e-4)


class TestMetrics(unittest.TestCase):
    def test_kl_and_top1(self):
        a = torch.tensor([1.0, 2.0, 0.5])
        self.assertEqual(U.kl_divergence(a, a), 0.0)
        b = torch.tensor([0.5, 1.0, 2.0])
        kl = U.kl_divergence(a, b)
        self.assertGreater(kl, 0.0)
        self.assertEqual(U.top1_mismatch(a, a), 0)
        self.assertEqual(U.top1_mismatch(a, b), 1)
        self.assertEqual(U.top1_token(a), 1)

    def test_interaction_effect_identity(self):
        # 四个误差 0, 0.1, 0.2, 0.5 → I = 0.5 - 0.1 - 0.2 + 0 = 0.2
        self.assertAlmostEqual(U.interaction_effect(0.0, 0.1, 0.2, 0.5), 0.2, places=12)
        # 相同分布 KL 为零
        a = torch.tensor([0.3, -1.2, 4.0, 0.7])
        self.assertEqual(U.kl_divergence(a, a.clone()), 0.0)
        # 交换 B/C 后交互不变
        self.assertAlmostEqual(
            U.interaction_effect(0.0, 0.1, 0.2, 0.5),
            U.interaction_effect(0.0, 0.2, 0.1, 0.5),
            places=12,
        )

    def test_max_abs_diff_and_relative_frobenius(self):
        x = torch.ones(4, dtype=torch.float32)
        y = torch.full((4,), 2.0)
        self.assertAlmostEqual(U.max_abs_diff(x, y), 1.0, places=6)
        rel = U.relative_frobenius(y, x)
        self.assertAlmostEqual(rel["num"], 2.0, places=5)
        self.assertAlmostEqual(rel["den"], 2.0, places=5)
        self.assertAlmostEqual(rel["rel"], 1.0, places=5)
        zero_den = U.relative_frobenius(x, torch.zeros(4))
        self.assertLess(zero_den["rel"], 1e9)


class TestCheckSafety(unittest.TestCase):
    """P1-1 已有结果保护与上游复现完整组合校验。"""

    TASK_HEADER = "example_id,task,mode,correct_answer,correct,continuation"
    TASK_AGG_HEADER = "mode,correct"
    SWAP_HEADER = (
        "example_id,condition,kv_source,rec_source,expected_language,"
        "detected_language,value_follows_kv,language_follows_recurrent,continuation"
    )
    SWAP_AGG_HEADER = "condition,value_follows_kv,language_follows_recurrent"
    MODES = ("full", "kv_only", "rec_only")
    CONDITIONS = ("AA_control", "BB_control", "KV_A__REC_B", "KV_B__REC_A")

    def _write_fixture(self, base: Path) -> None:
        base.mkdir(parents=True, exist_ok=True)
        (base / "verify.csv").write_text(
            "feed,max_abs_logit_delta,state_applied\n"
            "chunked,9.375,True\n"
            "tokenwise,9.4062,True\n"
        )
        for task in ("kv_retrieve", "list_index", "language"):
            d = base / task
            d.mkdir(exist_ok=True)
            rows = [self.TASK_HEADER]
            agg = [self.TASK_AGG_HEADER]
            for i in range(3):
                for mode in self.MODES:
                    rows.append(f"{i},{task},{mode},alpha,1,alpha")
            for mode in self.MODES:
                agg.append(f"{mode},1.0")
            (d / "summary.csv").write_text("\n".join(rows) + "\n")
            (d / "aggregate.csv").write_text("\n".join(agg) + "\n")
        d = base / "stateswap"
        d.mkdir(exist_ok=True)
        rows = [self.SWAP_HEADER]
        agg = [self.SWAP_AGG_HEADER]
        for i in range(3):
            for cond in self.CONDITIONS:
                rows.append(f"{i},{cond},A,A,en,en,1,1,x")
        for cond in self.CONDITIONS:
            agg.append(f"{cond},1.0,1.0")
        (d / "summary.csv").write_text("\n".join(rows) + "\n")
        (d / "aggregate.csv").write_text("\n".join(agg) + "\n")

    def test_upstream_combinations_complete_and_reject_defects(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_dir = Path(tmp)
            base = a_dir / "qwen35-4b"
            self._write_fixture(base)
            res = Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self.assertEqual(res["battery"]["kv_retrieve"]["records"], 9)
            self.assertEqual(res["stateswap"]["records"], 12)
            self.assertEqual(len(res["verify"]), 2)

            def rewrite_tasks(mutator):
                for task in ("kv_retrieve", "list_index", "language"):
                    p = base / task / "summary.csv"
                    lines = p.read_text().strip().splitlines()
                    mutator(p, lines)

            # 删除一条 battery 记录 → 8 条应失败
            def drop_last(p, lines):
                if p.parent.name == "kv_retrieve":
                    p.write_text("\n".join(lines[:-1]) + "\n")

            rewrite_tasks(drop_last)
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # 重复组合（总行数仍为 9，但唯一组合仅 8）→ 失败
            def dup_row(p, lines):
                if p.parent.name == "kv_retrieve":
                    p.write_text("\n".join(lines[:-1] + [lines[1]]) + "\n")

            rewrite_tasks(dup_row)
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # aggregate 缺模式 → 失败
            p = base / "list_index" / "aggregate.csv"
            p.write_text("\n".join(p.read_text().strip().splitlines()[:-1]) + "\n")
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # verify 缺 feed → 失败
            vp = base / "verify.csv"
            vp.write_text("\n".join(vp.read_text().strip().splitlines()[:2]) + "\n")
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # verify feed 重复 → 失败
            vp.write_text(
                "feed,max_abs_logit_delta,state_applied\n"
                "tokenwise,9.4062,True\n"
                "tokenwise,9.4062,True\n"
            )
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # stateswap 缺一条 → 失败
            sp = base / "stateswap" / "summary.csv"
            sp.write_text("\n".join(sp.read_text().strip().splitlines()[:-1]) + "\n")
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")
            self._write_fixture(base)

            # stateswap 重复组合 → 失败
            sp.write_text(
                "\n".join(
                    sp.read_text().strip().splitlines()[:-1]
                    + [sp.read_text().strip().splitlines()[1]]
                )
                + "\n"
            )
            with self.assertRaises(Acheck.CheckFailure):
                Acheck.read_upstream_outputs(a_dir, "qwen35-4b")

    def test_run_check_refuses_existing_results_without_touching_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            a_dir = run / "a"
            a_dir.mkdir()
            for name, content in {
                "checks.json": '{"pass": true}',
                "status.json": '{"status": "pass"}',
                "manifest.json": '{"run_id": "x"}',
                "timing.csv": "a\n1\n",
            }.items():
                (a_dir / name).write_text(content)
            before = {p.name: U.sha256_file(p) for p in sorted(a_dir.iterdir())}
            rc = Acheck.run_check("configs/4b.yaml", str(run), seed=42)
            self.assertNotEqual(rc, 0)
            after = {p.name: U.sha256_file(p) for p in sorted(a_dir.iterdir())}
            self.assertEqual(before, after)
            self.assertEqual(json.loads((a_dir / "status.json").read_text())["status"], "pass")

            # 仅存在其中一个输出文件也要拒绝，且不新建其他文件
            run2 = Path(tmp) / "run2"
            a2 = run2 / "a"
            a2.mkdir(parents=True)
            (a2 / "status.json").write_text('{"status": "pass"}')
            rc2 = Acheck.run_check("configs/4b.yaml", str(run2), seed=42)
            self.assertNotEqual(rc2, 0)
            self.assertEqual([p.name for p in sorted(a2.iterdir())], ["status.json"])


if __name__ == "__main__":
    unittest.main()
