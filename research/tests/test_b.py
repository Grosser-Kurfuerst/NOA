"""R0-B 单元 / 功能测试：Δ-RoPE、样本生成、指标、四组执行器与预算。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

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
        state_rows = []
        for layer in rec_layers:
            for head in range(32):
                state_rows.append(
                    {
                        "channel": "gdn",
                        "layer": layer,
                        "head": head,
                        "num": 0.0 if not (layer == rec_layers[0] and head == 0) else 1.0,
                        "den": 0.0 if (layer == rec_layers[0] and head == 1) else 2.0,
                        "rel": 0.0 if not (layer == rec_layers[0] and head == 0) else 0.5,
                    }
                )
            state_rows.append(
                {"channel": "conv", "layer": layer, "head": -1, "num": 0.0, "den": 1.0, "rel": 0.0}
            )
        chunk_obs = [
            {
                "design": "matrix",
                "case_id": "c1",
                "kind": "EVICT",
                "history_len": 1024,
                "kl": 4e-6,
                "max_abs_diff": 1e-3,
                "top1_mismatch": 0,
                "state_rows": state_rows,
            }
        ]
        noise = Bm.build_noise(no_edit, cross, chunk_obs, rec_layers, n_heads=32)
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
            smoke_times, timing_rows, question_len_b=30, question_len_a=30, state_stats_s=0.01
        )
        self.assertAlmostEqual(budget["matrix"]["seconds"], 360.0, places=6)
        self.assertAlmostEqual(budget["matrix"]["hours"], 0.1, places=6)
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


if __name__ == "__main__":
    unittest.main()
