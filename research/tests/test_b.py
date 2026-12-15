"""R0-B 单元 / 功能测试：Δ-RoPE、样本生成、指标、四组执行器与预算。"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from noa_r0 import cases as Bc
from noa_r0 import edit as Be
from noa_r0 import measure as Bm
from noa_r0 import runtime as R
from noa_r0 import util as U
from splitprefill.cache import CacheSnapshot

from tests import fixtures


class TestDeltaRope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fixtures.tiny_model()
        cls.rope = R.rope_spec(cls.model)

    def test_native_reference_selfcheck(self):
        rep = Be.rope_selfcheck(self.model, seed=42)
        self.assertTrue(rep["pass"], rep["failures"])
        self.assertTrue(all(r["pass"] for r in rep["direct"]))
        self.assertTrue(all(r["pass"] for r in rep["composite_fp32"]))
        self.assertTrue(all(r["pass"] for r in rep["composite_bf16"]))
        self.assertTrue(all(rep["bitwise"].values()))
        # 复合误差应落在各自上限内
        self.assertLessEqual(max(r["max_abs_diff"] for r in rep["composite_fp32"]), 2e-3)
        self.assertLessEqual(max(r["max_abs_diff"] for r in rep["composite_bf16"]), 3e-2)

    def test_wrong_sign_and_shuffled_dims_fail(self):
        device = self.rope.inv_freq.device
        positions = [64, 128, 4096]
        gen = torch.Generator().manual_seed(7)
        k = (torch.rand((1, 2, len(positions), 256), generator=gen) * 2 - 1).to(device).float()
        pos = torch.tensor([positions], dtype=torch.long, device=device)
        delta = 64
        cache_key = Be.native_rotate_keys(self.model, k, pos)
        neg = torch.full_like(pos, -delta)
        native = Be.native_rotate_keys(self.model, cache_key, neg)
        good = Be.delta_rotate_keys(cache_key, delta, self.rope)
        self.assertLessEqual(U.max_abs_diff(good, native), Be.DIRECT_TOL)
        # 反转符号
        wrong_sign = Be.delta_rotate_keys(cache_key, -delta, self.rope)
        self.assertGreater(U.max_abs_diff(wrong_sign, native), Be.DIRECT_TOL)
        # 打乱旋转维度配对
        bad_rope = R.RopeSpec(
            inv_freq=self.rope.inv_freq.flip(0).contiguous(),
            rotary_dim=self.rope.rotary_dim,
            head_dim=self.rope.head_dim,
            rope_type=self.rope.rope_type,
        )
        wrong_dims = Be.delta_rotate_keys(cache_key, delta, bad_rope)
        self.assertGreater(U.max_abs_diff(wrong_dims, native), Be.DIRECT_TOL)
        # 非旋转维保持不变
        self.assertTrue(torch.equal(good[..., 64:], cache_key[..., 64:]))

    def test_drop_kv_edge_cases(self):
        device = self.rope.inv_freq.device
        T, H, D = 32, 4, 256
        gen = torch.Generator().manual_seed(3)
        keys = (torch.rand((1, H, T, D), generator=gen) * 2 - 1).to(device=device, dtype=torch.bfloat16)
        values = (torch.rand((1, H, T, D), generator=gen) * 2 - 1).to(device=device, dtype=torch.bfloat16)
        snap = CacheSnapshot(
            kv={
                3: {"keys": keys, "values": values},
                7: {"keys": keys.clone(), "values": values.clone()},
            },
            rec={},
        )
        for start, end in ((-1, 4), (5, 100), (6, 3)):
            with self.assertRaises((ValueError, R.StateValidationError)):
                Be.drop_kv(snap, start, end, rope=self.rope)
        with self.assertRaises(R.StateValidationError):
            Be.drop_kv(snap, 0, 4, rope=self.rope, expected_layers=[3, 7, 11])
        bad = CacheSnapshot(kv={3: {"values": values}}, rec={})
        with self.assertRaises(R.StateValidationError):
            Be.drop_kv(bad, 0, 4, rope=self.rope)
        with self.assertRaises(R.StateValidationError):
            Be.drop_kv(CacheSnapshot(kv={}, rec={}), 0, 0, rope=self.rope)

        src_k, src_v = keys.clone(), values.clone()

        out, stats = Be.drop_kv_with_stats(snap, 8, 8, rope=self.rope)
        self.assertEqual(stats["delta"], 0)
        self.assertFalse(stats["rotated"])
        for i in snap.kv:
            self.assertTrue(torch.equal(out.kv[i]["keys"], snap.kv[i]["keys"]))
            self.assertTrue(torch.equal(out.kv[i]["values"], snap.kv[i]["values"]))
            self.assertNotEqual(out.kv[i]["keys"].data_ptr(), snap.kv[i]["keys"].data_ptr())

        out2, stats2 = Be.drop_kv_with_stats(snap, 20, 32, rope=self.rope)
        self.assertFalse(stats2["rotated"])
        self.assertEqual(stats2["suffix_len"], 0)
        self.assertTrue(torch.equal(out2.kv[3]["keys"], snap.kv[3]["keys"][..., :20, :]))
        self.assertTrue(torch.equal(out2.kv[3]["values"], snap.kv[3]["values"][..., :20, :]))

        out3, stats3 = Be.drop_kv_with_stats(snap, 8, 20, rope=self.rope)
        self.assertTrue(stats3["rotated"])
        self.assertEqual(out3.kv[3]["keys"].shape[-2], T - 12)
        self.assertEqual(stats3["target_len"], T - 12)
        # 前缀 K/V 逐位不变
        self.assertTrue(torch.equal(out3.kv[3]["keys"][..., :8, :], snap.kv[3]["keys"][..., :8, :]))
        self.assertTrue(torch.equal(out3.kv[3]["values"][..., :8, :], snap.kv[3]["values"][..., :8, :]))
        # Value 只拼接
        self.assertTrue(
            torch.equal(
                out3.kv[3]["values"],
                torch.cat([values[..., :8, :], values[..., 20:, :]], dim=-2),
            )
        )
        # 非旋转维逐位复制
        self.assertTrue(
            torch.equal(out3.kv[3]["keys"][..., 8:, 64:], snap.kv[3]["keys"][..., 20:, 64:])
        )
        # 旋转维确实改变
        self.assertFalse(
            torch.equal(out3.kv[3]["keys"][..., 8:, :64], snap.kv[3]["keys"][..., 20:, :64])
        )
        # 源快照不修改
        self.assertTrue(torch.equal(snap.kv[3]["keys"], src_k))
        self.assertTrue(torch.equal(snap.kv[3]["values"], src_v))
        self.assertEqual(out3.rec, {})
        # 缺 rope 时拒绝非空后缀旋转
        with self.assertRaises(R.StateValidationError):
            Be.drop_kv(snap, 8, 20, rope=None)

    def test_real_model_rope_reference(self):
        model, _tok, _info = fixtures.real_model()
        rep = Be.rope_selfcheck(model, seed=42)
        self.assertTrue(rep["pass"], rep["failures"])
        self.assertEqual(rep["head_dim"], 256)
        self.assertEqual(rep["rotary_dim"], 64)


class TestCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fixtures.tokenizer()
        cls.matrix = Bc.matrix_cases(cls.tok, seed=42)
        cls.distance = Bc.distance_cases(
            cls.tok, seed=42, per_kind=10, distances=(0, 64, 256, 1024, 4096)
        )

    def test_matrix_structure_and_strata(self):
        cases = self.matrix
        self.assertEqual(len(cases), 360)
        self.assertEqual(len({c["case_id"] for c in cases}), 360)
        strata = {}
        for c in cases:
            key = (c["kind"], c["delta"], c["position"])
            strata[key] = strata.get(key, 0) + 1
            self.assertEqual(c["split"], "explore")
            self.assertEqual(c["source"]["evidence"], "suffix")
            self.assertEqual(c["source"]["template"], Bc.TEMPLATE_VERSION)
            self.assertEqual(c["delta"], len(c["removed_ids"]))
            self.assertEqual(c["d"], len(c["suffix_ids"]))
            self.assertEqual(len(c["prefix_ids"]) + len(c["suffix_ids"]), 1024)
            self.assertEqual(len(c["prefix_ids"]) + c["delta"] + len(c["suffix_ids"]), 1024 + c["delta"])
            self.assertNotIn(c["delta"], (0,))
            if c["kind"] == "EVICT":
                self.assertIsNone(c["stale"])
            else:
                self.assertIsNotNone(c["stale"])
                self.assertNotEqual(c["gold"], c["stale"])
        self.assertEqual(len(strata), 18)
        self.assertTrue(all(v == 20 for v in strata.values()))
        for kind in Bc.MATRIX_KINDS:
            for delta in Bc.MATRIX_DELTAS:
                for pos in Bc.POSITION_BY_P.values():
                    self.assertEqual(strata[(kind, delta, pos)], 20)

    def test_matrix_paired_semantics_and_evidence(self):
        pairs = {}
        for c in self.matrix:
            pairs.setdefault((c["task_id"], c["delta"], c["position"]), {})[c["kind"]] = c
        self.assertEqual(len(pairs), 180)
        for (task, delta, pos), pair in pairs.items():
            ev, ret = pair["EVICT"], pair["RETRACT"]
            # 一对语义的 P、S、Q 相同，X 等长且只替换待测事实
            self.assertEqual(ev["prefix_ids"], ret["prefix_ids"])
            self.assertEqual(ev["suffix_ids"], ret["suffix_ids"])
            self.assertEqual(ev["query_ids"], ret["query_ids"])
            self.assertEqual(len(ev["removed_ids"]), len(ret["removed_ids"]))
            self.assertEqual(len(ev["removed_ids"]), delta)
            self.assertNotEqual(ev["removed_ids"], ret["removed_ids"])
            self.assertEqual(ev["gold"], ret["gold"])
            # 答案依据完整落在 S 的前 64 Token 内
            first64 = self.tok.decode(ev["suffix_ids"][:64], skip_special_tokens=False)
            self.assertIn(ev["gold"], first64)
            # P、Q 不泄露答案
            prefix_text = self.tok.decode(ev["prefix_ids"], skip_special_tokens=False)
            query_text = self.tok.decode(ev["query_ids"], skip_special_tokens=False)
            self.assertNotIn(ev["gold"], prefix_text)
            self.assertNotIn(ev["gold"], query_text)
            if ret["stale"]:
                self.assertNotIn(ret["stale"], prefix_text)
                self.assertNotIn(ret["stale"], query_text)

    def test_removing_x_keeps_gold_decidable(self):
        # 编辑后保留区（P+S）仍含 gold；X 不是唯一证据来源
        for c in self.matrix[:40]:
            retained = self.tok.decode(
                c["prefix_ids"] + c["suffix_ids"], skip_special_tokens=False
            )
            self.assertIn(c["gold"], retained)

    def test_smoke_selection(self):
        smoke = Bc.smoke_cases(self.matrix)
        self.assertEqual(len(smoke), 20)
        self.assertEqual(len({c["case_id"] for c in smoke}), 20)
        strata = {(c["kind"], c["delta"], c["position"]) for c in smoke[:18]}
        self.assertEqual(len(strata), 18)
        self.assertEqual({c["task_id"] for c in smoke[18:]}, {"t01", "t02"})
        matrix_ids = {c["case_id"] for c in self.matrix}
        self.assertTrue({c["case_id"] for c in smoke} <= matrix_ids)

    def test_distance_cases(self):
        cases = self.distance
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({c["case_id"] for c in cases}), 100)
        for c in cases:
            self.assertEqual(c["source"]["evidence"], "prefix")
            self.assertEqual(len(c["prefix_ids"]), 512)
            self.assertEqual(len(c["removed_ids"]), 256)
            self.assertEqual(c["d"], len(c["suffix_ids"]))
            prefix_text = self.tok.decode(c["prefix_ids"], skip_special_tokens=False)
            query_text = self.tok.decode(c["query_ids"], skip_special_tokens=False)
            self.assertIn(c["gold"], prefix_text)
            self.assertNotIn(c["gold"], query_text)
            if c["kind"] == "RETRACT":
                self.assertIsNotNone(c["stale"])
                self.assertNotEqual(c["stale"], c["gold"])
                self.assertNotIn(c["stale"], prefix_text)
        grouped = {}
        for c in cases:
            grouped.setdefault((c["task_id"], c["kind"]), []).append(c)
        self.assertEqual(len(grouped), 20)
        for key, cs in grouped.items():
            cs_sorted = sorted(cs, key=lambda c: c["d"])
            self.assertEqual([c["d"] for c in cs_sorted], [0, 64, 256, 1024, 4096])
            full_suffix = cs_sorted[-1]["suffix_ids"]
            for c in cs_sorted:
                # 五档 S 是同一中性文本的前 d 个 Token
                self.assertEqual(c["suffix_ids"], full_suffix[: c["d"]])
                self.assertEqual(c["prefix_ids"], cs_sorted[0]["prefix_ids"])
                self.assertEqual(c["removed_ids"], cs_sorted[0]["removed_ids"])
                self.assertEqual(c["query_ids"], cs_sorted[0]["query_ids"])
        self.assertTrue(all(c["case_id"].startswith("m") for c in self.matrix))
        self.assertTrue(all(c["case_id"].startswith("dist-") for c in cases))

    def test_deterministic_regeneration(self):
        m2 = Bc.matrix_cases(self.tok, seed=42)
        self.assertEqual(
            [Bc.to_json_ready(c) for c in self.matrix], [Bc.to_json_ready(c) for c in m2]
        )
        d2 = Bc.distance_cases(
            self.tok, seed=42, per_kind=10, distances=(0, 64, 256, 1024, 4096)
        )
        self.assertEqual(
            [Bc.to_json_ready(c) for c in self.distance], [Bc.to_json_ready(c) for c in d2]
        )

    def test_boundary_concatenation_matches_ids(self):
        # 通过生成器的整串边界校验后，再核对 old=P+X+S+Q 与 edited=P+S+Q
        for c in (self.matrix[0], self.matrix[17], self.matrix[100], self.distance[0], self.distance[-1]):
            old_ids = c["prefix_ids"] + c["removed_ids"] + c["suffix_ids"] + c["query_ids"]
            edited_ids = c["prefix_ids"] + c["suffix_ids"] + c["query_ids"]
            self.assertEqual(len(old_ids), len(edited_ids) + c["delta"])
            self.assertEqual(len(c["query_ids"]) > 0, True)

    # ---- P0-1 回归：基础任务与真实 Token 输入唯一性 ----
    def test_base_tasks_have_distinct_gold_per_family(self):
        tasks = Bc.build_base_tasks(self.tok, seed=42, n=Bc.N_TASKS)
        self.assertEqual(len(tasks), 20)
        self.assertEqual(len({t.task_id for t in tasks}), 20)
        by_family = {}
        for t in tasks:
            by_family.setdefault(t.family, []).append(t)
            self.assertIsNotNone(t.stale)
            self.assertNotEqual(t.gold, t.stale)
            self.assertEqual(
                Bc.encode_len(self.tok, t.gold), Bc.encode_len(self.tok, t.stale)
            )
        self.assertEqual(len(by_family), 3)
        for family, items in by_family.items():
            golds = [t.gold for t in items]
            self.assertEqual(len(golds), len(set(golds)), f"family {family} gold 重复: {golds}")
        # 确定性
        again = Bc.build_base_tasks(self.tok, seed=42, n=Bc.N_TASKS)
        self.assertEqual([(t.task_id, t.family, t.gold, t.stale) for t in tasks],
                         [(t.task_id, t.family, t.gold, t.stale) for t in again])

    def test_matrix_token_uniqueness(self):
        keys = [Bc.token_quadruple_key(c) for c in self.matrix]
        self.assertEqual(len(keys), 360)
        self.assertEqual(len(set(keys)), 360, "B2 正式矩阵存在 Token 内容重复样本")
        # 窗口诊断样本（前 10 任务 × 两类语义 × P=512/Δ=256）也必须唯一
        window = [
            c
            for c in self.matrix
            if int(c["task_id"][1:]) < 10 and c["delta"] == 256 and c["d"] == 512
        ]
        self.assertEqual(len(window), 20)
        self.assertEqual(len({Bc.token_quadruple_key(c) for c in window}), 20)
        # 相同实验条件下不同任务具有不同输入（不只 case_id 不同）
        by_slice = {}
        for c in self.matrix:
            by_slice.setdefault((c["kind"], c["delta"], c["position"]), []).append(c)
        self.assertEqual(len(by_slice), 18)
        for key, group in by_slice.items():
            self.assertEqual(len(group), 20)
            self.assertEqual(len({Bc.token_quadruple_key(c) for c in group}), 20, f"{key} 有重复输入")
        # 冒烟 20 例互不相同
        smoke = Bc.smoke_cases(self.matrix)
        self.assertEqual(len({Bc.token_quadruple_key(c) for c in smoke}), 20)

    def test_distance_token_uniqueness(self):
        keys = [Bc.token_quadruple_key(c) for c in self.distance]
        self.assertEqual(len(keys), 100)
        self.assertEqual(len(set(keys)), 100, "B3 距离扫描存在 Token 内容重复样本")
        # 每种语义、每档距离各 10 个不同任务，且 10 个输入互不相同
        groups = {}
        for c in self.distance:
            groups.setdefault((c["kind"], c["d"]), []).append(c)
        self.assertEqual(len(groups), 2 * 5)
        for key, items in groups.items():
            self.assertEqual(len(items), 10, f"{key} 样本数不是 10")
            self.assertEqual(len({c["task_id"] for c in items}), 10, f"{key} 任务重复")
            self.assertEqual(len({Bc.token_quadruple_key(c) for c in items}), 10, f"{key} 输入重复")

    def test_same_seed_identical_tokens_and_sha(self):
        import hashlib
        import json as _json

        def digest(cases):
            payload = _json.dumps(
                [Bc.token_quadruple_key(c) for c in cases], separators=(",", ":")
            )
            return hashlib.sha256(payload.encode()).hexdigest()

        m2 = Bc.matrix_cases(self.tok, seed=42)
        d2 = Bc.distance_cases(self.tok, seed=42, per_kind=10, distances=(0, 64, 256, 1024, 4096))
        self.assertEqual(digest(self.matrix), digest(m2))
        self.assertEqual(digest(self.distance), digest(d2))


class TestMeasureLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tiny = fixtures.tiny_model()
        cls.info = R.describe(cls.tiny, None, None)
        cls.rope = R.rope_spec(cls.tiny)

    def test_group_channel_mapping(self):
        old, drop, exact = object(), object(), object()
        self.assertEqual(Bm.group_channels("A", old, drop, exact), (exact, exact))
        self.assertEqual(Bm.group_channels("B", old, drop, exact), (drop, exact))
        self.assertEqual(Bm.group_channels("C", old, drop, exact), (exact, old))
        self.assertEqual(Bm.group_channels("D", old, drop, exact), (drop, old))
        with self.assertRaises(ValueError):
            Bm.group_channels("X", old, drop, exact)

    def test_head_state_stats_synthetic(self):
        rec_layers = list(self.info["recurrent_layers"])
        device = R.model_device(self.tiny)
        old_rec, exact_rec = {}, {}
        for layer in rec_layers:
            base = torch.ones((1, 32, 8, 8), dtype=torch.bfloat16, device=device)
            exact_rec[layer] = {
                "recurrent_states": base,
                "conv_states": torch.ones((1, 288, 4), dtype=torch.bfloat16, device=device),
            }
            old_rec[layer] = {
                "recurrent_states": base * 2.0,
                "conv_states": torch.ones((1, 288, 4), dtype=torch.bfloat16, device=device) * 3.0,
            }
        old = CacheSnapshot(kv={}, rec=old_rec)
        exact = CacheSnapshot(kv={}, rec=exact_rec)
        rows = Bm.head_state_stats(old, exact, self.info)
        self.assertEqual(len(rows), 24 * 32 + 24)
        gdn = [r for r in rows if r["channel"] == "gdn"]
        conv = [r for r in rows if r["channel"] == "conv"]
        self.assertEqual(len(gdn), 24 * 32)
        self.assertEqual(len(conv), 24)
        for r in gdn:
            self.assertAlmostEqual(r["rel"], 1.0, places=5)
            self.assertGreater(r["den"], 0.0)
        for r in conv:
            self.assertEqual(r["head"], -1)
            self.assertAlmostEqual(r["rel"], 2.0, places=5)

    def test_build_noise(self):
        rec_layers = list(self.info["recurrent_layers"])
        no_edit = [{"case_id": "c1", "kl": 2e-6, "max_abs_diff": 1e-3, "top1_mismatch": 0}]
        cross = {
            "cases": [
                {
                    "case_id": "c1",
                    "retained_kv_bitwise_equal_old_slice": True,
                    "no_rotation": True,
                    "positions_ok": True,
                    "ab_kl": 5e-7,
                    "cd_kl": 3e-6,
                    "structural_pass": True,
                }
            ],
            "structural_pass": True,
        }
        head_rows = []
        for layer in rec_layers:
            for head in range(32):
                head_rows.append(
                    {
                        "case_id": "c1",
                        "source": "same_text_chunking",
                        "layer": layer,
                        "head": head,
                        "num": 0.0 if not (layer == rec_layers[0] and head == 0) else 1.0,
                        "den": 0.0 if (layer == rec_layers[0] and head == 1) else 2.0,
                        "rel": 0.0 if not (layer == rec_layers[0] and head == 0) else 0.5,
                    }
                )
                head_rows.append(
                    {
                        "case_id": "c1",
                        "source": "no_edit_restore",
                        "layer": layer,
                        "head": head,
                        "num": 0.0,
                        "den": 0.0 if (layer == rec_layers[0] and head == 1) else 2.0,
                        "rel": 0.0,
                    }
                )
        conv_rows = [
            {"case_id": "c1", "source": "same_text_chunking", "layer": layer, "head": -1, "num": 0.0, "den": 1.0, "rel": 0.0}
            for layer in rec_layers
        ]
        chunk_obs = [
            {
                "design": "matrix",
                "case_id": "c1",
                "kind": "EVICT",
                "history_len": 1024,
                "kl": 4e-6,
                "max_abs_diff": 1e-3,
                "top1_mismatch": 0,
            }
        ]
        noise, errors = Bm.build_noise(
            no_edit,
            cross,
            chunk_obs,
            head_rows,
            conv_rows,
            rec_layers,
            n_heads=32,
            expected_chunk_cases=1,
            expected_no_edit_cases=1,
        )
        self.assertEqual(errors, [])
        self.assertAlmostEqual(noise["tau_kl"], 4e-6, places=12)
        hot = noise["tau_head"][f"{rec_layers[0]}:0"]
        self.assertAlmostEqual(hot["tau"], 0.5, places=6)
        self.assertFalse(hot["undetermined"])
        cold = noise["tau_head"][f"{rec_layers[0]}:5"]
        self.assertAlmostEqual(cold["tau"], 1e-7, places=12)
        undet = noise["tau_head"][f"{rec_layers[0]}:1"]
        self.assertTrue(undet["undetermined"])
        self.assertIsNone(undet["tau"])
        self.assertIn(f"{rec_layers[0]}:1", noise["undetermined_heads"])

    def test_update_budget_from_smoke(self):
        smoke_times = []
        for delta in (64, 256, 1024):
            for p_len in (128, 512, 896):
                smoke_times.append(
                    {"case_id": f"c-{delta}-{p_len}", "delta": delta, "p_len": p_len, "total_s": 1.0}
                )
        timing_rows = []
        for length in (256, 1024, 1088, 1280, 2048, 4096, 4864):
            timing_rows.append(
                {
                    "scenario": "history_prefill",
                    "history_len": length,
                    "question_len": 30,
                    "continued_len": 0,
                    "generated_tokens": 0,
                    "mode": "tokenwise",
                    "prefill_s": 0.1,
                    "snapshot_s": 0.01,
                    "restore_s": 0.005,
                    "continue_s": 0.1,
                    "generate_s": 0.0,
                    "chunked_probe_s": 0.1,
                    "peak_mem_mb": 100.0,
                    "repeats": 3,
                }
            )
        budget = Bm.update_budget_from_smoke(
            smoke_times,
            timing_rows,
            question_len_b=30,
            question_len_a=30,
            state_stats_s=0.01,
            window_probe_seconds=0.5,
        )
        # 矩阵 360 例推理 360s + 40 次窗口探测 × 0.5s = 380s
        self.assertAlmostEqual(budget["matrix"]["inference_seconds"], 360.0, places=6)
        self.assertEqual(budget["matrix"]["window_diagnostic_probes"], 40)
        self.assertAlmostEqual(budget["matrix"]["window_diagnostic_seconds"], 20.0, places=6)
        self.assertAlmostEqual(budget["matrix"]["seconds"], 380.0, places=6)
        self.assertAlmostEqual(budget["matrix"]["hours"], 380.0 / 3600.0, places=9)
        per_case = 2 * (0.1 + 0.01) + 4 * (0.005 + 0.1)
        self.assertAlmostEqual(
            budget["distance"]["inference_seconds"], 100 * per_case, places=6
        )
        self.assertAlmostEqual(budget["distance"]["state_stats_seconds"], 1.0, places=6)
        self.assertTrue(budget["fits_budget"])

    def test_execute_case_tiny_model(self):
        P = fixtures.tiny_ids(8, 11)
        X = fixtures.tiny_ids(4, 12)
        S = fixtures.tiny_ids(6, 13)
        Q = fixtures.tiny_ids(3, 14)
        case = {
            "task_id": "t00",
            "case_id": "tiny-0",
            "split": "explore",
            "kind": "RETRACT",
            "prefix_ids": P,
            "removed_ids": X,
            "suffix_ids": S,
            "query_ids": Q,
            "gold": "1",
            "stale": "2",
            "source": {"template": "test", "seed": 42, "evidence": "suffix", "design": "matrix"},
            "delta": 4,
            "d": 6,
            "position": "front",
        }
        out = Bm.execute_case(
            self.tiny,
            case,
            self.rope,
            self.info,
            want_state_stats=True,
            window_ws=(2, 4),
            no_edit_live=True,
            check_snapshot_immutability=True,
        )
        self.assertEqual(out["question_start"], 14)
        self.assertEqual(out["kl"]["A"], 0.0)
        self.assertEqual(out["top1"]["A"], 0)
        for group in Bm.GROUPS:
            self.assertEqual(out["question_starts"][group], 14)
            self.assertEqual(out["logits"][group].numel(), fixtures.TINY_VOCAB)
        self.assertIsNotNone(out["state_stats"])
        self.assertEqual(len(out["state_stats"]), 24 * 32 + 24)
        self.assertEqual(len(out["window"]), 2)
        self.assertEqual({w["w"] for w in out["window"]}, {2, 4})
        self.assertIsNotNone(out["no_edit"])
        rows = Bm.make_group_rows(case, out)
        self.assertEqual(len(rows), 4)
        paired = Bm.make_paired_row(case, out)
        self.assertEqual(paired["kl_A"], 0.0)
        self.assertAlmostEqual(
            paired["interaction"],
            paired["kl_D"] - paired["kl_B"] - paired["kl_C"] + paired["kl_A"],
            places=12,
        )

    def test_execute_case_reversed_order_identical(self):
        P = fixtures.tiny_ids(8, 21)
        X = fixtures.tiny_ids(4, 22)
        S = fixtures.tiny_ids(6, 23)
        Q = fixtures.tiny_ids(3, 24)
        case = {
            "task_id": "t00",
            "case_id": "tiny-1",
            "split": "explore",
            "kind": "EVICT",
            "prefix_ids": P,
            "removed_ids": X,
            "suffix_ids": S,
            "query_ids": Q,
            "gold": "1",
            "stale": None,
            "source": {"template": "test", "seed": 42, "evidence": "suffix", "design": "matrix"},
            "delta": 4,
            "d": 6,
            "position": "front",
        }
        fwd = Bm.execute_case(self.tiny, case, self.rope, self.info)
        rev = Bm.execute_case(self.tiny, case, self.rope, self.info, order=("D", "C", "B", "A"))
        for group in Bm.GROUPS:
            self.assertLessEqual(
                U.max_abs_diff(fwd["logits"][group], rev["logits"][group]), Bm.RECOVERY_TOL
            )
        self.assertTrue(fwd["drop_stats"]["rotated"])

    def test_preflight_a_rejects_bad_state_and_changed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "a").mkdir()
            cfg_sha = U.sha256_file(fixtures.RESEARCH_ROOT / "configs" / "4b.yaml")
            manifest = {
                "config": {"sha256": cfg_sha, "query_feed": "tokenwise"},
                "shared_source_sha256": {"configs/4b.yaml": cfg_sha},
                "env": U.env_info(),
            }
            U.write_json(run / "a" / "manifest.json", manifest)
            U.write_json(run / "a" / "checks.json", {"pass": True, "timing": {"question_len": 10}})
            U.write_json(run / "a" / "status.json", {"status": "invalid"})
            (run / "a" / "config.yaml").write_text(
                (fixtures.RESEARCH_ROOT / "configs" / "4b.yaml").read_text()
            )
            U.write_csv(
                run / "a" / "timing.csv",
                [],
                ["scenario", "history_len", "question_len", "continued_len", "generated_tokens", "mode", "prefill_s", "snapshot_s", "restore_s", "continue_s", "generate_s", "chunked_probe_s", "peak_mem_mb", "repeats"],
            )
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run, fixtures.RESEARCH_ROOT)
            # 状态 pass，但共享源码哈希不符
            U.write_json(run / "a" / "status.json", {"status": "pass"})
            manifest["shared_source_sha256"] = {"configs/4b.yaml": "0" * 64}
            U.write_json(run / "a" / "manifest.json", manifest)
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run, fixtures.RESEARCH_ROOT)


# --------------------------------------------------------------------------- 阶段交接与批次夹具
def build_fixture_run(run: Path, research_root: Path, with_b2: bool = True) -> None:
    """构造一份结构完整、哈希自洽的合成运行目录（不含真实推理）。"""
    cfg_src = research_root / "configs" / "4b.yaml"
    a = run / "a"
    a.mkdir(parents=True, exist_ok=True)
    (a / "config.yaml").write_text(cfg_src.read_text())
    cfg_sha = U.sha256_file(a / "config.yaml")
    shared = U.shared_file_hashes(research_root)
    sources = U.hash_sources(
        research_root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml", "tests/*.py")
    )
    upstream_sha = U.upstream_sha(Path.cwd() / "upstream" / "split-prefill") or "0" * 40
    manifest = {
        "run_id": run.name,
        "seed": 42,
        "config": {"path": "configs/4b.yaml", "sha256": cfg_sha, "query_feed": "tokenwise"},
        "env": U.env_info(),
        "model": {
            "name": "qwen35-4b",
            "hf_id": "models/qwen35-4b",
            "model_class": R.REQUIRED_MODEL_CLASS,
            "text_model_class": R.REQUIRED_TEXT_CLASS,
            "dtype": "bfloat16",
            "num_attention_layers": 8,
            "num_recurrent_layers": 24,
        },
        "upstream": {"dir": "upstream/split-prefill", "sha": upstream_sha},
        "shared_source_sha256": shared,
        "source_sha256": sources,
        "thresholds": {},
    }
    U.write_json(a / "manifest.json", manifest)
    checks = {"run_id": run.name, "pass": True, "timing": {"question_len": 30}}
    U.write_json(a / "checks.json", checks)
    (a / "upstream.txt").write_text(upstream_sha + "\n")
    timing_cols = [
        "scenario", "history_len", "question_len", "continued_len", "generated_tokens",
        "mode", "prefill_s", "snapshot_s", "restore_s", "continue_s", "generate_s",
        "chunked_probe_s", "peak_mem_mb", "repeats",
    ]
    timing_rows = [
        {
            "scenario": "history_prefill", "history_len": length, "question_len": 30,
            "continued_len": 0, "generated_tokens": 0, "mode": "tokenwise",
            "prefill_s": 0.1, "snapshot_s": 0.001, "restore_s": 0.001, "continue_s": 0.1,
            "generate_s": 0.0, "chunked_probe_s": 0.05, "peak_mem_mb": 100.0, "repeats": 3,
        }
        for length in (256, 1024, 1088, 1280, 2048, 4096, 4864)
    ]
    U.write_csv(a / "timing.csv", timing_rows, timing_cols)
    a_status = {
        "status": "pass",
        "run_id": run.name,
        "feed": "tokenwise",
        "manifest_sha256": U.sha256_file(a / "manifest.json"),
        "checks_sha256": U.sha256_file(a / "checks.json"),
        "budget": {
            "matrix": {"hours": 1.0},
            "distance": {"hours": 0.5},
            "total_hours": 1.5,
            "available_hours": 40.0,
            "reserved_total_hours": 14.0,
        },
    }
    U.write_json(a / "status.json", a_status)
    a_ref = {
        "run_id": run.name,
        "status": "pass",
        "config_sha256": cfg_sha,
        "feed": "tokenwise",
        "manifest_sha256": a_status["manifest_sha256"],
        "checks_sha256": a_status["checks_sha256"],
    }

    smoke = run / "b" / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    U.write_jsonl(smoke / "cases.jsonl", [{"case_id": f"smoke-{i:02d}"} for i in range(20)])
    U.write_jsonl(
        smoke / "groups.jsonl",
        [{"case_id": f"smoke-{i:02d}", "group": g} for i in range(20) for g in ("A", "B", "C", "D")],
    )
    U.write_csv(smoke / "paired.csv", [{"case_id": f"smoke-{i:02d}"} for i in range(20)], ["case_id"])
    U.write_csv(
        smoke / "noise-heads.csv",
        [{"case_id": "smoke-00", "source": "same_text_chunking", "layer": 0, "head": 0, "num": 1.0, "den": 2.0, "rel": 0.5}],
        Bm.HEAD_NOISE_COLUMNS,
    )
    U.write_csv(
        smoke / "noise-heads-no-edit.csv",
        [{"case_id": "smoke-00", "source": "no_edit_restore", "layer": 0, "head": 0, "num": 0.0, "den": 2.0, "rel": 0.0}],
        Bm.HEAD_NOISE_COLUMNS,
    )
    U.write_json(
        smoke / "noise.json",
        {
            "tau_kl": 0.01,
            "tau_head": {},
            "undetermined_heads": [],
            "raw_head_observations": [
                {
                    "path": "b/smoke/noise-heads.csv",
                    "source": "same_text_chunking",
                    "rows": 1,
                    "sha256": U.sha256_file(smoke / "noise-heads.csv"),
                },
                {
                    "path": "b/smoke/noise-heads-no-edit.csv",
                    "source": "no_edit_restore",
                    "rows": 1,
                    "sha256": U.sha256_file(smoke / "noise-heads-no-edit.csv"),
                },
            ],
        },
    )
    b1_status = {
        "status": "pass",
        "run_id": run.name,
        "batch": "b1_smoke",
        "seed": 42,
        "counts": {
            "expected_cases": 20,
            "actual_cases": 20,
            "expected_group_records": 80,
            "actual_group_records": 80,
            "paired_rows": 20,
        },
        "a_run": a_ref,
        "inputs": {"cases_sha256": U.sha256_file(smoke / "cases.jsonl")},
        "hashes": {
            "groups_sha256": U.sha256_file(smoke / "groups.jsonl"),
            "paired_sha256": U.sha256_file(smoke / "paired.csv"),
        },
        "source_sha256": sources,
        "noise": {"tau_kl": 0.01, "path": "b/smoke/noise.json", "sha256": U.sha256_file(smoke / "noise.json")},
        "failures": [],
    }
    U.write_json(smoke / "status.json", b1_status)

    if with_b2:
        matrix = run / "b" / "matrix"
        matrix.mkdir(parents=True, exist_ok=True)
        mcases = []
        for ti in range(20):
            for kind in ("EVICT", "RETRACT"):
                for delta in (64, 256, 1024):
                    for p_len, pos in ((128, "front"), (512, "mid"), (896, "back")):
                        mcases.append(
                            {
                                "task_id": f"t{ti:02d}",
                                "case_id": f"m{ti:02d}-{kind}-dx{delta}-p{p_len}",
                                "kind": kind,
                                "delta": delta,
                                "position": pos,
                                "d": 1024 - p_len,
                                "source": {"evidence": "suffix"},
                            }
                        )
        U.write_jsonl(matrix / "cases.jsonl", mcases)
        U.write_jsonl(
            matrix / "groups.jsonl",
            [{"case_id": c["case_id"], "group": g} for c in mcases for g in ("A", "B", "C", "D")],
        )
        U.write_csv(matrix / "paired.csv", [{"case_id": c["case_id"]} for c in mcases], ["case_id"])
        window_cases = [
            c for c in mcases if int(c["task_id"][1:]) < 10 and c["delta"] == 256 and c["d"] == 512
        ]
        wrows = [{"case_id": c["case_id"], "w": w} for c in window_cases for w in (64, 256)]
        U.write_csv(matrix / "window-diagnostic.csv", wrows, ["case_id", "w"])
        strata = {}
        for c in mcases:
            key = f"{c['kind']}-dx{c['delta']}-{c['position']}"
            strata[key] = strata.get(key, 0) + 1
        matrix_status = {
            "status": "pass",
            "run_id": run.name,
            "batch": "b2_matrix",
            "seed": 42,
            "counts": {
                "expected_cases": 360,
                "actual_cases": 360,
                "expected_group_records": 1440,
                "actual_group_records": 1440,
                "paired_rows": 360,
                "window_diagnostic_rows": 40,
            },
            "strata": strata,
            "strata_ok": True,
            "evidence": "suffix",
            "a_run": a_ref,
            "b1": {
                "run_id": run.name,
                "status_sha256": U.sha256_file(smoke / "status.json"),
                "noise_sha256": U.sha256_file(smoke / "noise.json"),
                "cases_sha256": b1_status["inputs"]["cases_sha256"],
            },
            "noise_sha256": U.sha256_file(smoke / "noise.json"),
            "tau_kl_frozen": 0.01,
            "inputs": {"cases_sha256": U.sha256_file(matrix / "cases.jsonl")},
            "hashes": {
                "groups_sha256": U.sha256_file(matrix / "groups.jsonl"),
                "paired_sha256": U.sha256_file(matrix / "paired.csv"),
                "window_sha256": U.sha256_file(matrix / "window-diagnostic.csv"),
            },
            "source_sha256": sources,
            "failures": [],
        }
        U.write_json(matrix / "status.json", matrix_status)


class TestStageHandoffIntegrity(unittest.TestCase):
    """P1-2 阶段交接完整性：A→B1、B1→B2、B2→B3 的正负例。"""

    @classmethod
    def setUpClass(cls):
        cls.root = fixtures.RESEARCH_ROOT

    def _fixture(self, tmp: str, name: str = "run-valid", with_b2: bool = True) -> Path:
        run = Path(tmp) / name
        build_fixture_run(run, self.root, with_b2=with_b2)
        return run

    def test_valid_fixture_passes_all_handoffs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fixture(tmp)
            pre = Bm.preflight_a(run, self.root)
            self.assertEqual(pre["a_ref"]["run_id"], run.name)
            noise = Bm.validate_b1(run, self.root, pre)
            self.assertEqual(noise["tau_kl"], 0.01)
            status = Bm.validate_b2(run, self.root, pre, noise)
            self.assertEqual(status["counts"]["actual_cases"], 360)

    def test_preflight_a_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 错误 RUN_ID（同内容不同目录名）
            run = self._fixture(tmp, "run-original")
            moved = Path(tmp) / "run-renamed"
            shutil.copytree(run, moved)
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(moved, self.root)

            # 非 pass 状态
            run2 = self._fixture(tmp, "run-nonpass")
            status = U.read_json(run2 / "a" / "status.json")
            status["status"] = "invalid"
            U.write_json(run2 / "a" / "status.json", status)
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run2, self.root)

            # 缺失必要文件
            run3 = self._fixture(tmp, "run-missing")
            (run3 / "a" / "checks.json").unlink()
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run3, self.root)

            # manifest 被篡改（哈希不符）
            run4 = self._fixture(tmp, "run-tamper")
            (run4 / "a" / "manifest.json").write_text(
                (run4 / "a" / "manifest.json").read_text() + " "
            )
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run4, self.root)

            # 配置变化
            run5 = self._fixture(tmp, "run-cfg")
            (run5 / "a" / "config.yaml").write_text(
                (run5 / "a" / "config.yaml").read_text() + "\n"
            )
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run5, self.root)

            # 已验证共享实现变化（manifest 与 status 哈希自洽，但记录值与当前文件不符）
            run6 = self._fixture(tmp, "run-shared")
            manifest = U.read_json(run6 / "a" / "manifest.json")
            manifest["shared_source_sha256"]["noa_r0/runtime.py"] = "0" * 64
            U.write_json(run6 / "a" / "manifest.json", manifest)
            status6 = U.read_json(run6 / "a" / "status.json")
            status6["manifest_sha256"] = U.sha256_file(run6 / "a" / "manifest.json")
            U.write_json(run6 / "a" / "status.json", status6)
            with self.assertRaises(Bm.PreflightError):
                Bm.preflight_a(run6, self.root)

    def test_validate_b1_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fixture(tmp, "run-b1")
            pre = Bm.preflight_a(run, self.root)
            noise = U.read_json(run / "b" / "smoke" / "noise.json")

            def fresh(name: str) -> Path:
                return self._fixture(tmp, name)

            # 篡改 noise.json（保留旧 SHA）→ 拒绝
            r = fresh("run-noise")
            p = r / "b" / "smoke" / "noise.json"
            n = U.read_json(p)
            n["tau_kl"] = 1.0
            U.write_json(p, n)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # 修改冻结样本 → 拒绝
            r = fresh("run-cases")
            with open(r / "b" / "smoke" / "cases.jsonl", "a") as f:
                f.write(json.dumps({"case_id": "smoke-xx"}) + "\n")
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # B1 非 pass
            r = fresh("run-b1-nonpass")
            st = U.read_json(r / "b" / "smoke" / "status.json")
            st["status"] = "invalid"
            U.write_json(r / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # 缺失必要文件
            r = fresh("run-b1-missing")
            (r / "b" / "smoke" / "groups.jsonl").unlink()
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # B1 计数不符
            r = fresh("run-b1-counts")
            st = U.read_json(r / "b" / "smoke" / "status.json")
            st["counts"]["actual_group_records"] = 79
            U.write_json(r / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # B1 属于其他运行目录
            r = fresh("run-b1-runid")
            st = U.read_json(r / "b" / "smoke" / "status.json")
            st["run_id"] = "other-run"
            U.write_json(r / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # A 交接字段不一致
            r = fresh("run-b1-aref")
            st = U.read_json(r / "b" / "smoke" / "status.json")
            st["a_run"]["checks_sha256"] = "0" * 64
            U.write_json(r / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # B1 后核心实现变化
            r = fresh("run-b1-src")
            st = U.read_json(r / "b" / "smoke" / "status.json")
            st["source_sha256"]["noa_r0/cases.py"] = "0" * 64
            U.write_json(r / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(r, self.root, Bm.preflight_a(r, self.root))

            # 合法夹具仍通过
            self.assertEqual(Bm.validate_b1(run, self.root, pre)["tau_kl"], noise["tau_kl"])

    def test_validate_b1_raw_head_observation_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 篡改逐头原始观测文件（保留旧 SHA）
            run = self._fixture(tmp, "run-b1-raw-tamper")
            p = run / "b" / "smoke" / "noise-heads.csv"
            p.write_text(p.read_text().replace("0.5", "9.9"))
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(run, self.root, Bm.preflight_a(run, self.root))

            # 缺少逐头原始观测记录
            run2 = self._fixture(tmp, "run-b1-raw-missing")
            np_ = run2 / "b" / "smoke" / "noise.json"
            n = U.read_json(np_)
            n["raw_head_observations"] = []
            U.write_json(np_, n)
            st = U.read_json(run2 / "b" / "smoke" / "status.json")
            st["noise"]["sha256"] = U.sha256_file(np_)
            U.write_json(run2 / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(run2, self.root, Bm.preflight_a(run2, self.root))

            # 缺少某个来源（如 no_edit_restore）
            run3 = self._fixture(tmp, "run-b1-raw-source")
            np_ = run3 / "b" / "smoke" / "noise.json"
            n = U.read_json(np_)
            n["raw_head_observations"] = [
                r for r in n["raw_head_observations"] if r["source"] != "no_edit_restore"
            ]
            U.write_json(np_, n)
            st = U.read_json(run3 / "b" / "smoke" / "status.json")
            st["noise"]["sha256"] = U.sha256_file(np_)
            U.write_json(run3 / "b" / "smoke" / "status.json", st)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b1(run3, self.root, Bm.preflight_a(run3, self.root))

    def test_validate_b2_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            # status 仅声明 pass 且无矩阵结果
            run = self._fixture(tmp, "run-b2-empty", with_b2=False)
            pre = Bm.preflight_a(run, self.root)
            noise = Bm.validate_b1(run, self.root, pre)
            matrix = run / "b" / "matrix"
            matrix.mkdir(parents=True)
            U.write_json(matrix / "status.json", {"status": "pass", "run_id": run.name})
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(run, self.root, pre, noise)

            def fresh(name: str) -> Path:
                r = self._fixture(tmp, name)
                return r

            # 数据不完整但 status 声明 pass（计数不符）
            r = fresh("run-b2-counts")
            st = U.read_json(r / "b" / "matrix" / "status.json")
            st["counts"]["actual_cases"] = 300
            U.write_json(r / "b" / "matrix" / "status.json", st)
            p = Bm.preflight_a(r, self.root)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(r, self.root, p, Bm.validate_b1(r, self.root, p))

            # 冻结样本/配对表被修改
            r = fresh("run-b2-tamper")
            with open(r / "b" / "matrix" / "paired.csv", "a") as f:
                f.write("extra,row\n")
            p = Bm.preflight_a(r, self.root)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(r, self.root, p, Bm.validate_b1(r, self.root, p))

            # B2 来自其他运行目录
            r = fresh("run-b2-runid")
            st = U.read_json(r / "b" / "matrix" / "status.json")
            st["run_id"] = "other-run"
            U.write_json(r / "b" / "matrix" / "status.json", st)
            p = Bm.preflight_a(r, self.root)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(r, self.root, p, Bm.validate_b1(r, self.root, p))

            # 冻结噪声 tau 与 B1 不一致
            r = fresh("run-b2-tau")
            st = U.read_json(r / "b" / "matrix" / "status.json")
            st["tau_kl_frozen"] = 0.5
            U.write_json(r / "b" / "matrix" / "status.json", st)
            p = Bm.preflight_a(r, self.root)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(r, self.root, p, Bm.validate_b1(r, self.root, p))

            # B1 noise.json 被整体替换后 B2 记录失效
            r = fresh("run-b2-noise")
            np_ = r / "b" / "smoke" / "noise.json"
            n = U.read_json(np_)
            n["tau_kl"] = 0.02
            U.write_json(np_, n)
            b1st = U.read_json(r / "b" / "smoke" / "status.json")
            b1st["noise"]["tau_kl"] = 0.02
            b1st["noise"]["sha256"] = U.sha256_file(np_)
            U.write_json(r / "b" / "smoke" / "status.json", b1st)
            p = Bm.preflight_a(r, self.root)
            b1_noise = Bm.validate_b1(r, self.root, p)
            with self.assertRaises(Bm.PreflightError):
                Bm.validate_b2(r, self.root, p, b1_noise)

            # 合法夹具通过
            r = fresh("run-b2-ok")
            p = Bm.preflight_a(r, self.root)
            b1_noise = Bm.validate_b1(r, self.root, p)
            self.assertEqual(Bm.validate_b2(r, self.root, p, b1_noise)["counts"]["actual_cases"], 360)

    def test_distance_requires_full_design_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(R, "load", side_effect=StopIteration) as load:
            run = self._fixture(tmp)
            full = [0, 64, 256, 1024, 4096]
            for n, ds in (
                (1, [0]), (9, full), (10, full[:-1]),
                (10, [0, 64, 256, 1024, 2048]), (10, [0, 64, 256, 1024, 1024]),
            ):
                with self.subTest(per_kind=n, distances=ds), self.assertRaises(Bm.PreflightError):
                    Bm.run_distance(str(run), str(self.root), per_kind=n, distances=ds)
            load.assert_not_called()
            self.assertFalse((run / "b/distance").exists())
            # 完整配置应通过所有前置校验，在模型加载处截停。
            with self.assertRaises(StopIteration):
                Bm.run_distance(str(run), str(self.root), per_kind=10, distances=full)
            load.assert_called_once()

    def test_batch_runners_refuse_existing_without_touching_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-existing"
            for rel, entry in (
                ("b/smoke", "cases.jsonl"),
                ("b/matrix", "cases.jsonl"),
                ("b/distance", "cases.jsonl"),
            ):
                d = run / rel
                d.mkdir(parents=True)
                (d / entry).write_text("existing\n")
                before = {p.name: U.sha256_file(p) for p in sorted(d.iterdir())}
                fn = {
                    "b/smoke": lambda: Bm.run_smoke(str(run), str(self.root)),
                    "b/matrix": lambda: Bm.run_matrix_full(str(run), str(self.root)),
                    "b/distance": lambda: Bm.run_distance(str(run), str(self.root)),
                }[rel]
                with self.assertRaises(Bm.PreflightError):
                    fn()
                after = {p.name: U.sha256_file(p) for p in sorted(d.iterdir())}
                self.assertEqual(before, after)
            self.assertFalse((run / "a").exists())


class TestBatchLogic(unittest.TestCase):
    """四.3 批次编排校验、结果写出与汇总逻辑（小规模夹具，不放宽正式数量要求）。"""

    @staticmethod
    def _matrix_rows():
        cases = []
        for ti in range(20):
            for kind in ("EVICT", "RETRACT"):
                for delta in (64, 256, 1024):
                    for p_len, pos in ((128, "front"), (512, "mid"), (896, "back")):
                        cases.append(
                            {
                                "task_id": f"t{ti:02d}",
                                "case_id": f"m{ti:02d}-{kind}-dx{delta}-p{p_len}",
                                "kind": kind,
                                "delta": delta,
                                "position": pos,
                                "d": 1024 - p_len,
                                "source": {"evidence": "suffix"},
                            }
                        )
        groups = [{"case_id": c["case_id"], "group": g} for c in cases for g in ("A", "B", "C", "D")]
        paired = [{"case_id": c["case_id"]} for c in cases]
        window_cases = [
            c for c in cases if int(c["task_id"][1:]) < 10 and c["delta"] == 256 and c["d"] == 512
        ]
        window = [{"case_id": c["case_id"], "w": w} for c in window_cases for w in (64, 256)]
        return cases, groups, paired, window

    def test_matrix_row_validator(self):
        cases, groups, paired, window = self._matrix_rows()
        strata = Bm._validate_matrix_rows(cases, groups, paired, window)
        self.assertEqual(len(strata), 18)
        self.assertTrue(all(v == 20 for v in strata.values()))
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(cases[:-1], groups, paired, window)
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(cases, groups[:-1], paired, window)
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(cases, groups, paired[:-1], window)
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(cases, groups + [groups[0]], paired, window)
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(cases, groups, paired, window[:-1])
        bad = [dict(c) for c in cases]
        bad[0]["source"] = {"evidence": "prefix"}
        with self.assertRaises(RuntimeError):
            Bm._validate_matrix_rows(bad, groups, paired, window)

    def test_distance_row_validator(self):
        per_kind, distances = 10, (0, 64, 256, 1024, 4096)
        cases, groups, paired, states = [], [], [], []
        for kind in ("EVICT", "RETRACT"):
            for d in distances:
                for ti in range(per_kind):
                    cid = f"dist-{kind}-d{d}-t{ti}"
                    cases.append(
                        {
                            "case_id": cid,
                            "task_id": f"t{ti:02d}",
                            "kind": kind,
                            "d": d,
                            "source": {"evidence": "prefix"},
                        }
                    )
                    paired.append({"case_id": cid})
                    for g in ("A", "B", "C", "D"):
                        groups.append({"case_id": cid, "group": g})
                    for layer in range(24):
                        for head in range(32):
                            states.append(
                                {"case_id": cid, "channel": "gdn", "layer": layer, "head": head}
                            )
                        states.append({"case_id": cid, "channel": "conv", "layer": layer, "head": -1})
        n = Bm._validate_distance_rows(cases, groups, paired, states)
        self.assertEqual((n, len(groups), len(states)), (100, 400, 79200))
        with self.assertRaises(RuntimeError):
            Bm._validate_distance_rows(cases, groups[:-1], paired, states)
        with self.assertRaises(RuntimeError):
            Bm._validate_distance_rows(cases, groups, paired, states[:-1])
        with self.assertRaises(RuntimeError):
            Bm._validate_distance_rows(cases, groups, paired, states + [states[0]])
        with self.assertRaises(RuntimeError):
            Bm._validate_distance_rows(cases[:2], groups[:8], paired[:2], states[:1584])
        # 保持总行数，替换完整一档或其中一个任务，不能冒充正式扫描。
        wrong_distance = [dict(c, d=2048) if c["d"] == 4096 else c for c in cases]
        wrong_task = [dict(cases[0], task_id="t10"), *cases[1:]]
        for bad in (wrong_distance, wrong_task):
            with self.assertRaisesRegex(RuntimeError, "正式组合"):
                Bm._validate_distance_rows(bad, groups, paired, states)
        with self.assertRaises(RuntimeError):
            Bm._validate_distance_rows(cases, [dict(groups[0], group="E"), *groups[1:]], paired, states)

    @staticmethod
    def _paired_row(case_id, kind, kl_b, kl_c, kl_d, task="t00", delta=64, pos="front", d=896):
        return {
            "task_id": task,
            "case_id": case_id,
            "kind": kind,
            "delta": delta,
            "position": pos,
            "d": d,
            "evidence": "suffix",
            "gold": "1",
            "stale": "" if kind == "EVICT" else "2",
            "kl_A": 0.0,
            "kl_B": kl_b,
            "kl_C": kl_c,
            "kl_D": kl_d,
            "top1_A": 0,
            "top1_B": 0,
            "top1_C": 0,
            "top1_D": 0,
            "preferred_token_A": 1,
            "preferred_token_B": 1,
            "preferred_token_C": 1,
            "preferred_token_D": 1,
            "kv_increment": kl_b,
            "rec_increment": kl_c,
            "joint_increment": kl_d,
            "interaction": kl_d - kl_b - kl_c,
        }

    def test_write_batch_tables_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            case = {
                "task_id": "t00",
                "case_id": "c1",
                "split": "explore",
                "kind": "EVICT",
                "prefix_ids": [1, 2],
                "removed_ids": [3],
                "suffix_ids": [4],
                "query_ids": [5],
                "gold": "1",
                "stale": None,
                "source": {"template": "test", "seed": 42, "evidence": "suffix", "design": "matrix"},
                "delta": 1,
                "d": 1,
                "position": "front",
            }
            group_rows = [
                {
                    "case_id": "c1",
                    "task_id": "t00",
                    "group": g,
                    "preferred_token_id": 1,
                    "top1_match": 1,
                    "top1_mismatch": 0,
                    "kl": 0.0 if g == "A" else 0.1,
                    "question_start_position": 3,
                    "elapsed_s": 0.1,
                    "restore_s": 0.01,
                    "probe_s": 0.09,
                    "kind": "EVICT",
                    "delta": 1,
                    "d": 1,
                    "position": "front",
                }
                for g in ("A", "B", "C", "D")
            ]
            paired_rows = [self._paired_row("c1", "EVICT", 0.2, 0.1, 0.5)]
            hashes = Bm._write_batch_tables(d, [case], group_rows, paired_rows)
            self.assertEqual(len(U.read_jsonl(d / "cases.jsonl")), 1)
            self.assertEqual(len(U.read_jsonl(d / "groups.jsonl")), 4)
            self.assertEqual(len(Bm._read_csv_dicts(d / "paired.csv")), 1)
            self.assertIn("cases_sha256", hashes)
            # 重复主键拒绝
            with self.assertRaises(RuntimeError):
                Bm._write_batch_tables(d, [case, case], group_rows, paired_rows)
            with self.assertRaises(RuntimeError):
                Bm._write_batch_tables(d, [case], group_rows + [group_rows[0]], paired_rows)
            with self.assertRaises(RuntimeError):
                Bm._write_batch_tables(d, [case], group_rows, paired_rows + [paired_rows[0]])
            with self.assertRaises(RuntimeError):
                Bm._write_batch_tables(d, [case], group_rows, [])

            # 汇总：同任务 EVICT/RETRACT 配对
            rows = [
                self._paired_row("e1", "EVICT", 0.2, 0.1, 0.5),
                self._paired_row("r1", "RETRACT", 0.2, 0.3, 0.4),
            ]
            cols, summary = Bm._summarize_paired(rows)
            by_slice = {r["slice"]: r for r in summary}
            ev = by_slice["kind=EVICT"]
            self.assertEqual(ev["n"], 1)
            self.assertAlmostEqual(ev["kl_B_median"], 0.2, places=9)
            self.assertAlmostEqual(ev["interaction_median"], 0.2, places=9)
            self.assertEqual(ev["b_gt_c_count"], 1)
            rt = by_slice["kind=RETRACT"]
            self.assertEqual(rt["c_gt_b_count"], 1)
            self.assertEqual(rt["interaction_neg_count"], 1)
            pair = by_slice["paired_retract_minus_evict"]
            self.assertEqual(pair["n"], 1)
            self.assertAlmostEqual(pair["kl_D_median"], 0.4 - 0.5, places=9)
            self.assertEqual(pair["paired_evict_gt_retract_count"], 1)

    def test_b2_ties_match_csv_and_report(self):
        rows = [
            self._paired_row("e1", "EVICT", 0.1, 0.1, 0.2),
            self._paired_row("e2", "EVICT", 0.0, 0.0, 0.0, task="t01"),
            self._paired_row("r1", "RETRACT", 0.2, 0.1, 0.3),
            self._paired_row("r2", "RETRACT", 0.1, 0.2, 0.3, task="t01"),
            self._paired_row("r3", "RETRACT", 0.2, 0.2, 0.3, task="t02"),
        ]
        status = {"status": "pass", "strata": {}, "counts": {
            "actual_cases": 5, "actual_group_records": 20, "window_diagnostic_rows": 0,
        }}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            columns, summary = Bm._summarize_paired(rows)
            U.write_csv(run / "summary.csv", summary, columns)
            Bm._write_b_report_full(run, status, rows, [], {"tau_kl": 0.01})
            by_slice = {r["slice"]: r for r in Bm._read_csv_dicts(run / "summary.csv")}
            report = (run / "report.md").read_text().splitlines()
            self.assertTrue(any("B=C 样本" in line for line in report))
            for kind, expected in (("EVICT", (0, 0, 2)), ("RETRACT", (1, 1, 1))):
                line = next(line for line in report if line.startswith(f"| {kind} |"))
                self.assertEqual(tuple(map(int, line.strip("|").split("|")[-3:])), expected)
                row = by_slice[f"kind={kind}"]
                counts = tuple(int(row[k]) for k in ("b_gt_c_count", "c_gt_b_count", "b_eq_c_count"))
                self.assertEqual(counts, expected)
                self.assertEqual(sum(counts), int(row["n"]))

    def test_b_report_writers(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            noise = {"tau_kl": 0.01, "tau_head": {"0:0": {"tau": 0.1}}, "undetermined_heads": []}
            rows = [
                self._paired_row("e1", "EVICT", 0.2, 0.1, 0.5, d=0),
                self._paired_row("r1", "RETRACT", 0.4, 0.3, 0.2, d=0),
            ]
            status = {
                "status": "pass",
                "seed": 42,
                "counts": {
                    "actual_cases": 2,
                    "actual_group_records": 8,
                    "actual_state_records": 4,
                    "window_diagnostic_rows": 4,
                },
                "strata": {"EVICT-dx64-front": 1},
                "distances": [0, 64],
                "cross_length_d0_affected": [],
            }
            window_rows = [
                {"case_id": "e1", "w": 64, "kl": 0.1},
                {"case_id": "e1", "w": 256, "kl": 0.05},
            ]
            Bm._write_b_report_full(run, status, rows, window_rows, noise)
            text = (run / "report.md").read_text()
            self.assertIn("B2", text)
            self.assertIn("窗口诊断", text)
            state_rows = [
                {"distance": 0, "kind": "EVICT", "channel": "gdn", "rel": 0.1, "num": 1.0, "den": 10.0, "layer": 0, "head": 0, "task_id": "t00"},
                {"distance": 0, "kind": "RETRACT", "channel": "gdn", "rel": 0.2, "num": 2.0, "den": 10.0, "layer": 0, "head": 0, "task_id": "t00"},
            ]
            Bm._write_b_report_distance(run, status, rows, state_rows, noise)
            text = (run / "report.md").read_text()
            self.assertIn("B3", text)


class TestHeadNoiseObservations(unittest.TestCase):
    """P1-3 逐头噪声原始观测、有限值与结构完整性。"""

    HEADS = 32

    @classmethod
    def setUpClass(cls):
        cls.tiny = fixtures.tiny_model()
        cls.info = R.describe(cls.tiny, None, None)
        cls.rope = R.rope_spec(cls.tiny)
        cls.rec_layers = list(cls.info["recurrent_layers"])

    def _rows(self, cases, source, rel_fn=None, den_fn=None, num_fn=None):
        rows = []
        for case_id in cases:
            for layer in self.rec_layers:
                for head in range(self.HEADS):
                    rel = rel_fn(case_id, layer, head) if rel_fn else 0.0
                    den = den_fn(case_id, layer, head) if den_fn else 2.0
                    num = num_fn(case_id, layer, head) if num_fn else rel * den
                    rows.append(
                        {
                            "case_id": case_id,
                            "source": source,
                            "layer": layer,
                            "head": head,
                            "num": num,
                            "den": den,
                            "rel": rel,
                        }
                    )
        return rows

    def _conv_rows(self, cases):
        return [
            {"case_id": cid, "source": "same_text_chunking", "layer": layer, "head": -1, "num": 0.0, "den": 1.0, "rel": 0.0}
            for cid in cases
            for layer in self.rec_layers
        ]

    def test_recompute_tau_head_rejects_bad_observations(self):
        cases = [f"c{i}" for i in range(2)]
        rows = self._rows(cases, "same_text_chunking")
        tau, errors = Bm.recompute_tau_head(rows, self.rec_layers, self.HEADS)
        self.assertEqual(errors, [])
        self.assertEqual(len(tau), 24 * 32)
        self.assertAlmostEqual(tau["0:0"]["tau"], 1e-7, places=12)

        # NaN 相对差
        bad = [dict(r) for r in rows]
        bad[0]["rel"] = float("nan")
        _, errors = Bm.recompute_tau_head(bad, self.rec_layers, self.HEADS)
        self.assertTrue(any("非有限" in e for e in errors), errors)

        # Inf 分母
        bad = [dict(r) for r in rows]
        bad[1]["den"] = float("inf")
        _, errors = Bm.recompute_tau_head(bad, self.rec_layers, self.HEADS)
        self.assertTrue(any("非有限" in e for e in errors), errors)

        # 缺失头
        _, errors = Bm.recompute_tau_head(rows[1:], self.rec_layers, self.HEADS)
        self.assertTrue(any("缺头" in e for e in errors), errors)

        # 重复头
        _, errors = Bm.recompute_tau_head(rows + [rows[0]], self.rec_layers, self.HEADS)
        self.assertTrue(any("重复" in e for e in errors), errors)

        # 未预期层
        extra = dict(rows[0])
        extra["layer"] = 99
        _, errors = Bm.recompute_tau_head(rows + [extra], self.rec_layers, self.HEADS)
        self.assertTrue(any("未预期" in e for e in errors), errors)

    def test_build_noise_and_artifact_validation(self):
        chunk_cases = [f"chunk-{i}" for i in range(8)]
        no_edit_cases = ["smoke-00", "smoke-01"]

        def rel_fn(cid, layer, head):
            if layer == self.rec_layers[0] and head == 0:
                return 0.5 if cid == chunk_cases[0] else 0.1
            if cid == chunk_cases[3] and head == 7:
                return 0.25
            return 0.0

        def den_fn(cid, layer, head):
            if head == 1:
                return 0.0  # 分母过小 → 不可判定
            return 2.0

        chunk_rows = self._rows(chunk_cases, "same_text_chunking", rel_fn=rel_fn, den_fn=den_fn)
        no_edit_rows = self._rows(
            no_edit_cases,
            "no_edit_restore",
            rel_fn=lambda c, l, h: 0.0,
            den_fn=den_fn,
            num_fn=lambda c, l, h: 0.0,
        )
        head_rows = chunk_rows + no_edit_rows
        conv_rows = self._conv_rows(chunk_cases)
        no_edit_obs = [
            {"case_id": "smoke-00", "kl": 0.0, "max_abs_diff": 0.0, "top1_mismatch": 0},
            {"case_id": "smoke-01", "kl": 2e-6, "max_abs_diff": 1e-3, "top1_mismatch": 0},
        ]
        cross = {
            "cases": [
                {"case_id": "x", "ab_kl": 5e-7, "cd_kl": 3e-6, "structural_pass": True}
            ],
            "structural_pass": True,
        }
        chunk_obs = [
            {"design": "matrix", "case_id": chunk_cases[0], "kind": "EVICT", "kl": 4e-6, "max_abs_diff": 1e-3, "top1_mismatch": 0}
        ]
        noise, errors = Bm.build_noise(
            no_edit_obs,
            cross,
            chunk_obs,
            head_rows,
            conv_rows,
            self.rec_layers,
            n_heads=self.HEADS,
            expected_chunk_cases=8,
            expected_no_edit_cases=2,
        )
        self.assertEqual(errors, [])
        self.assertAlmostEqual(noise["tau_kl"], 4e-6, places=12)
        self.assertEqual(len(noise["tau_head"]), 24 * 32)
        self.assertAlmostEqual(noise["tau_head"][f"{self.rec_layers[0]}:0"]["tau"], 0.5, places=9)
        self.assertAlmostEqual(noise["tau_head"][f"{self.rec_layers[0]}:7"]["tau"], 0.25, places=9)
        undet_label = f"{self.rec_layers[0]}:1"
        self.assertTrue(noise["tau_head"][undet_label]["undetermined"])
        self.assertIsNone(noise["tau_head"][undet_label]["tau"])
        self.assertIn(undet_label, noise["undetermined_heads"])
        self.assertEqual(
            Bm.validate_noise_artifact(
                noise,
                head_rows,
                self.rec_layers,
                self.HEADS,
                expected_chunk_cases=8,
                expected_no_edit_cases=2,
                conv_rows=conv_rows,
            ),
            [],
        )

        # 角色：保存的 τH 与原始观测复算不一致
        tampered = dict(noise)
        tampered["tau_head"] = {k: dict(v) for k, v in noise["tau_head"].items()}
        tampered["tau_head"][f"{self.rec_layers[0]}:0"]["tau"] = 0.9
        errs = Bm.validate_noise_artifact(
            tampered, head_rows, self.rec_layers, self.HEADS,
            expected_chunk_cases=8, expected_no_edit_cases=2, conv_rows=conv_rows,
        )
        self.assertTrue(any("不一致" in e for e in errs), errs)

        # NaN 观测 → 显式失败
        bad_rows = [dict(r) for r in head_rows]
        bad_rows[5]["rel"] = float("nan")
        errs = Bm.validate_noise_artifact(
            noise, bad_rows, self.rec_layers, self.HEADS,
            expected_chunk_cases=8, expected_no_edit_cases=2, conv_rows=conv_rows,
        )
        self.assertTrue(errs)

        # 缺头 → 显式失败
        errs = Bm.validate_noise_artifact(
            noise, head_rows[1:], self.rec_layers, self.HEADS,
            expected_chunk_cases=8, expected_no_edit_cases=2, conv_rows=conv_rows,
        )
        self.assertTrue(errs)

        # 案例数 / 行数不符 → 显式失败
        errs = Bm.validate_noise_artifact(
            noise, head_rows, self.rec_layers, self.HEADS,
            expected_chunk_cases=9, expected_no_edit_cases=2, conv_rows=conv_rows,
        )
        self.assertTrue(any("案例数" in e or "行数" in e for e in errs), errs)

        # Conv 缺失/NaN → 显式失败
        errs = Bm.validate_noise_artifact(
            noise, head_rows, self.rec_layers, self.HEADS,
            expected_chunk_cases=8, expected_no_edit_cases=2, conv_rows=conv_rows[1:],
        )
        self.assertTrue(any("Conv" in e for e in errs), errs)

        # KL 非有限 → build_noise 报告错误且 tau_kl 保持有限
        bad_obs = [dict(o) for o in chunk_obs]
        bad_obs[0]["kl"] = float("nan")
        noise2, errors2 = Bm.build_noise(
            no_edit_obs, cross, bad_obs, head_rows, conv_rows,
            self.rec_layers, n_heads=self.HEADS,
            expected_chunk_cases=8, expected_no_edit_cases=2,
        )
        self.assertTrue(errors2)
        self.assertTrue(Bm._finite(noise2["tau_kl"]))

    def test_execute_case_records_no_edit_head_observations(self):
        P = fixtures.tiny_ids(8, 31)
        X = fixtures.tiny_ids(4, 32)
        S = fixtures.tiny_ids(6, 33)
        Q = fixtures.tiny_ids(3, 34)
        case = {
            "task_id": "t00",
            "case_id": "tiny-head-0",
            "split": "explore",
            "kind": "RETRACT",
            "prefix_ids": P,
            "removed_ids": X,
            "suffix_ids": S,
            "query_ids": Q,
            "gold": "1",
            "stale": "2",
            "source": {"template": "test", "seed": 42, "evidence": "suffix", "design": "matrix"},
            "delta": 4,
            "d": 6,
            "position": "front",
        }
        out = Bm.execute_case(
            self.tiny, case, self.rope, self.info, want_no_edit_heads=True
        )
        rows = out["no_edit_head_stats"]
        self.assertEqual(len(rows), 24 * 32)
        self.assertEqual({r["source"] for r in rows}, {"no_edit_restore"})
        self.assertEqual(len({(r["layer"], r["head"]) for r in rows}), 24 * 32)
        for r in rows:
            self.assertTrue(Bm._finite(r["num"], r["den"], r["rel"]))
            self.assertEqual(r["num"], 0.0)
            self.assertEqual(r["rel"], 0.0)
            self.assertGreater(r["den"], 0.0)
        out2 = Bm.execute_case(self.tiny, case, self.rope, self.info)
        self.assertIsNone(out2["no_edit_head_stats"])


class TestBudgetAndDistanceSummary(unittest.TestCase):
    """四.1 窗口预算与四.4 B3 汇总表逻辑。"""

    @classmethod
    def setUpClass(cls):
        cls.tiny = fixtures.tiny_model()
        cls.info = R.describe(cls.tiny, None, None)
        cls.rope = R.rope_spec(cls.tiny)

    def test_measure_window_probe_seconds(self):
        P = fixtures.tiny_ids(6, 41)
        X = fixtures.tiny_ids(4, 42)
        S = fixtures.tiny_ids(6, 43)
        Q = fixtures.tiny_ids(2, 44)
        case = {
            "task_id": "t00",
            "case_id": "tiny-win",
            "split": "explore",
            "kind": "EVICT",
            "prefix_ids": P,
            "removed_ids": X,
            "suffix_ids": S,
            "query_ids": Q,
            "gold": "1",
            "stale": None,
            "source": {"template": "test", "seed": 42, "evidence": "suffix", "design": "matrix"},
            "delta": 4,
            "d": 6,
            "position": "front",
        }
        rows = Bm.measure_window_probe_seconds(self.tiny, case, self.rope, self.info, ws=(2, 4), repeats=1)
        self.assertEqual([r["w"] for r in rows], [2, 4])
        for r in rows:
            for key in ("replace_s", "restore_s", "probe_s", "total_s"):
                self.assertTrue(Bm._finite(r[key]), key)
            self.assertGreater(r["total_s"], 0.0)
            self.assertGreaterEqual(r["probe_s"], 0.0)
        with self.assertRaises(ValueError):
            Bm.measure_window_probe_seconds(self.tiny, case, self.rope, self.info, ws=(7,), repeats=1)

    def test_summarize_distance_states(self):
        rel_map = {(0, 0): 0.5, (0, 1): 0.5, (1, 0): 0.2, (1, 1): 0.0}
        state_rows, paired_rows = [], []
        for kind in ("EVICT", "RETRACT"):
            for dist in (0, 64):
                cid = f"c-{kind}-d{dist}"
                paired_rows.append(
                    {
                        "task_id": "t00",
                        "case_id": cid,
                        "kind": kind,
                        "d": dist,
                        "kl_B": 0.2,
                        "kl_C": 0.1,
                        "kl_D": 0.5 if kind == "EVICT" else 0.3,
                    }
                )
                for (layer, head), rel in rel_map.items():
                    state_rows.append(
                        {
                            "case_id": cid,
                            "task_id": "t00",
                            "kind": kind,
                            "distance": dist,
                            "channel": "gdn",
                            "layer": layer,
                            "head": head,
                            "num": rel,
                            "den": 1.0,
                            "rel": rel,
                        }
                    )
                for layer in (0, 1):
                    state_rows.append(
                        {
                            "case_id": cid,
                            "task_id": "t00",
                            "kind": kind,
                            "distance": dist,
                            "channel": "conv",
                            "layer": layer,
                            "head": -1,
                            "num": 0.1 * (layer + 1),
                            "den": 1.0,
                            "rel": 0.1 * (layer + 1),
                        }
                    )
        tables = Bm._summarize_distance_states(state_rows, paired_rows, (0, 64))
        self.assertEqual(set(tables), {"curve", "heatmap", "ranks", "conv_summary"})
        curve_cols, curve = tables["curve"]
        self.assertEqual(curve_cols, Bm.CURVE_COLUMNS)
        self.assertEqual(len(curve), 4)
        ev0 = [r for r in curve if r["kind"] == "EVICT" and r["distance"] == 0][0]
        self.assertEqual(ev0["n_cases"], 1)
        self.assertEqual(ev0["n_tasks"], 1)
        self.assertAlmostEqual(ev0["kl_D_median"], 0.5, places=9)
        self.assertAlmostEqual(ev0["gdn_rel_median"], 0.35, places=9)
        self.assertAlmostEqual(ev0["conv_rel_median"], 0.15, places=9)

        heat_cols, heat = tables["heatmap"]
        self.assertEqual(heat_cols, Bm.HEATMAP_COLUMNS)
        self.assertEqual(len(heat), 2 * 2 * 2 * 2)
        cell = [r for r in heat if r["kind"] == "EVICT" and r["distance"] == 0 and r["layer"] == 0 and r["head"] == 0][0]
        self.assertAlmostEqual(cell["median_rel"], 0.5, places=9)
        self.assertEqual(cell["n_tasks"], 1)

        rank_cols, ranks = tables["ranks"]
        self.assertEqual(rank_cols, Bm.RANKS_COLUMNS)
        ev0_ranks = [r for r in ranks if r["kind"] == "EVICT" and r["distance"] == 0]
        self.assertEqual(len(ev0_ranks), 4)
        # rel 降序、层号升序、头号升序：0.5 平局先 (0,0) 再 (0,1)
        ordered = [(r["layer"], r["head"]) for r in sorted(ev0_ranks, key=lambda r: r["rank"])]
        self.assertEqual(ordered, [(0, 0), (0, 1), (1, 0), (1, 1)])

        conv_cols, conv = tables["conv_summary"]
        self.assertEqual(conv_cols, Bm.CONV_SUMMARY_COLUMNS)
        self.assertEqual(len(conv), 2 * 2 * 2)
        c0 = [r for r in conv if r["kind"] == "RETRACT" and r["distance"] == 64 and r["layer"] == 1][0]
        self.assertAlmostEqual(c0["median_rel"], 0.2, places=9)
        self.assertEqual(c0["n_tasks"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            for name, (cols, rows) in tables.items():
                path = Path(tmp) / f"{name}.csv"
                U.write_csv(path, rows, cols)
                parsed = Bm._read_csv_dicts(path)
                self.assertEqual(len(parsed), len(rows))


if __name__ == "__main__":
    unittest.main()
