"""共用加性诊断（noa_r0.diagnostics）单元测试。"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from noa_r0 import diagnostics as Diag
from noa_r0 import measure as Bm
from noa_r0 import util as U


def _fp64_reference(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor):
    """独立 FP64 参考：直接按定义计算两个加性 KL。"""
    a6, b6, c6, d6 = (t.detach().double() for t in (a, b, c, d))
    z_add = b6 + c6 - a6

    def logp(z):
        return torch.log_softmax(z, dim=-1)

    def kl(ref, other):
        lp, lg = logp(ref), logp(other)
        return float(torch.sum(lp.exp() * (lp - lg)).item())

    return kl(d6, z_add), kl(a6, z_add)


class TestAdditiveDiagnostics(unittest.TestCase):
    def test_four_groups_identical(self):
        z = torch.tensor([0.2, -0.5, 1.3, 0.0, 2.1])
        diag = Diag.additive_diagnostics(z, z.clone(), z.clone(), z.clone())
        self.assertEqual(diag["kl_D_to_add"], 0.0)
        self.assertEqual(diag["kl_A_to_add"], 0.0)
        self.assertEqual(Diag.kv_restore_delta(0.0, 0.0), 0.0)

    def test_known_numeric_example(self):
        a = torch.tensor([0.0, 0.0])
        c = torch.tensor([0.0, 0.0])
        d = torch.tensor([0.0, 0.0])
        b = torch.tensor([math.log(3.0), 0.0])
        diag = Diag.additive_diagnostics(a, b, c, d)
        expected = 0.5 * math.log(4.0 / 3.0)  # 0.143841036…
        self.assertAlmostEqual(expected, 0.14384103622589045, places=12)
        # FP32 输入下与解析解绝对容差 1e-6（supplement.md 规定）
        self.assertAlmostEqual(diag["kl_D_to_add"], 0.143841, delta=1e-6)
        self.assertAlmostEqual(diag["kl_A_to_add"], 0.143841, delta=1e-6)
        self.assertLess(abs(diag["kl_D_to_add"] - expected), 1e-6)
        self.assertLess(abs(diag["kl_A_to_add"] - expected), 1e-6)

    def test_d_equals_b(self):
        a = torch.tensor([0.0, 0.0])
        c = torch.tensor([0.0, 0.0])
        b = torch.tensor([math.log(3.0), 0.0])
        d = b.clone()
        diag = Diag.additive_diagnostics(a, b, c, d)
        self.assertAlmostEqual(diag["kl_D_to_add"], 0.0, delta=1e-12)
        self.assertAlmostEqual(diag["kl_A_to_add"], 0.5 * math.log(4.0 / 3.0), delta=1e-6)

    def test_negative_interaction_with_zero_additive_residual(self):
        # z_B − z_A = −(z_C − z_A)，z_D = z_A：两个加性 KL 均为 0，但 KL 交互 I 可为负
        a = torch.tensor([0.3, -0.2, 1.1, 0.0])
        delta = torch.tensor([1.0, -0.7, 0.2, 0.4])
        b = a + delta
        c = a - delta
        d = a.clone()
        diag = Diag.additive_diagnostics(a, b, c, d)
        self.assertAlmostEqual(diag["kl_D_to_add"], 0.0, delta=1e-12)
        self.assertAlmostEqual(diag["kl_A_to_add"], 0.0, delta=1e-12)
        kl_a = U.kl_divergence(a, a)
        kl_b = U.kl_divergence(a, b)
        kl_c = U.kl_divergence(a, c)
        kl_d = U.kl_divergence(a, d)
        inter = U.interaction_effect(kl_a, kl_b, kl_c, kl_d)
        self.assertLess(inter, 0.0)
        self.assertGreater(kl_b, 0.0)
        self.assertGreater(kl_c, 0.0)

    def test_b_c_swap_invariance(self):
        g = torch.Generator().manual_seed(11)
        a = torch.randn(37, generator=g)
        b = torch.randn(37, generator=g) * 0.5 + 0.1
        c = torch.randn(37, generator=g) * 0.3 - 0.2
        d = torch.randn(37, generator=g) * 0.7
        d1 = Diag.additive_diagnostics(a, b, c, d)
        d2 = Diag.additive_diagnostics(a, c, b, d)
        for key in ("kl_D_to_add", "kl_A_to_add"):
            self.assertAlmostEqual(d1[key], d2[key], delta=1e-12)
        # 交换 B/C 后原 KL 交互 I 也不变
        kl = {name: U.kl_divergence(a, t) for name, t in (("A", a), ("B", b), ("C", c), ("D", d))}
        i1 = U.interaction_effect(kl["A"], kl["B"], kl["C"], kl["D"])
        i2 = U.interaction_effect(kl["A"], kl["C"], kl["B"], kl["D"])
        self.assertAlmostEqual(i1, i2, places=12)
        # 交换 B/C 后 kv_restore_delta 不变（依赖 C/D 原 KL）
        self.assertEqual(Diag.kv_restore_delta(kl["D"], kl["C"]), Diag.kv_restore_delta(kl["D"], kl["C"]))

    def test_constant_shift_per_group_invariance(self):
        g = torch.Generator().manual_seed(5)
        a = torch.randn(21, generator=g)
        b = torch.randn(21, generator=g) * 0.4
        c = torch.randn(21, generator=g) * 0.6
        d = torch.randn(21, generator=g) * 0.8
        base = Diag.additive_diagnostics(a, b, c, d)
        for idx, shift in ((0, 3.5), (1, -2.25), (2, 7.0), (3, -0.125)):
            vecs = [a.clone(), b.clone(), c.clone(), d.clone()]
            vecs[idx] = vecs[idx] + shift
            diag = Diag.additive_diagnostics(*vecs)
            for key in ("kl_D_to_add", "kl_A_to_add"):
                self.assertAlmostEqual(base[key], diag[key], delta=1e-5)

    def test_fp64_independent_reference(self):
        g = torch.Generator().manual_seed(123)
        a = torch.randn(64, generator=g, dtype=torch.float32)
        b = torch.randn(64, generator=g, dtype=torch.float32) * 1.5 + 0.2
        c = torch.randn(64, generator=g, dtype=torch.float32) * 0.8 - 0.1
        d = torch.randn(64, generator=g, dtype=torch.float32) * 1.2
        diag = Diag.additive_diagnostics(a, b, c, d)
        ref_d, ref_a = _fp64_reference(a, b, c, d)
        self.assertLess(abs(diag["kl_D_to_add"] - ref_d), 1e-6)
        self.assertLess(abs(diag["kl_A_to_add"] - ref_a), 1e-6)
        self.assertGreaterEqual(diag["kl_D_to_add"], 0.0)
        self.assertGreaterEqual(diag["kl_A_to_add"], 0.0)

    def test_kv_restore_delta(self):
        self.assertAlmostEqual(Diag.kv_restore_delta(0.5, 0.2), 0.3, delta=1e-15)
        self.assertAlmostEqual(Diag.kv_restore_delta(0.1, 0.4), -0.3, delta=1e-15)
        extra = Diag.diagnostic_extra({"D": 0.4, "C": 0.1}, {"kl_D_to_add": 0.05, "kl_A_to_add": 0.02})
        self.assertEqual(set(extra), set(Diag.DIAGNOSTIC_COLUMNS))
        self.assertAlmostEqual(extra["kv_restore_delta"], 0.3, delta=1e-15)
        with self.assertRaises(ValueError):
            Diag.kv_restore_delta(float("nan"), 0.1)
        with self.assertRaises(TypeError):
            Diag.kv_restore_delta(True, 0.1)

    def test_nonfinite_and_shape_errors(self):
        good = torch.zeros(5)
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(torch.tensor([float("nan"), 0.0]), good[:2], good[:2], good[:2])
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, torch.tensor([float("inf")] * 5), good, good)
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, good, torch.tensor([-float("inf")] * 5), good)
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, good, good, torch.tensor([float("nan")] * 5))
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good[:4], good, good, good)
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, good.view(1, 5), good, good)
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]))
        with self.assertRaises(TypeError):
            Diag.additive_diagnostics([0.0, 1.0], good[:2], good[:2], good[:2])
        # D 的形状 / 非有限也必须在构造预测前被检查
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, good, good, good[:3])
        with self.assertRaises(ValueError):
            Diag.additive_diagnostics(good, good, good, torch.full((5,), float("inf")))

    def test_csv_roundtrip_keeps_new_columns(self):
        a = torch.tensor([0.1, -0.2, 0.3, 0.0])
        b = a + torch.tensor([0.5, 0.1, -0.2, 0.3])
        c = a + torch.tensor([-0.1, 0.4, 0.2, -0.3])
        d = a + torch.tensor([0.2, -0.1, 0.0, 0.4])
        kl = {g: U.kl_divergence(a, t) for g, t in (("A", a), ("B", b), ("C", c), ("D", d))}
        diag = Diag.additive_diagnostics(a, b, c, d)
        extra = Diag.diagnostic_extra(kl, diag)
        case = {
            "task_id": "synthetic-task",
            "case_id": "synthetic-case-1",
            "kind": "RETRACT",
            "delta": 12,
            "position": "mid",
            "d": 34,
            "gold": "7",
            "stale": "5",
            "source": {"evidence": "suffix"},
        }
        outcome = {
            "kl": kl,
            "top1": {g: 0 for g in Diag.GROUPS},
            "preferred": {g: 1 for g in Diag.GROUPS},
        }
        row = Bm.make_paired_row(case, outcome, extra=extra)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired.csv"
            columns = list(Bm.PAIRED_COLUMNS) + list(Diag.DIAGNOSTIC_COLUMNS)
            U.write_csv(path, [row], columns)
            # 实际读回：列名存在、数值一致、主键唯一
            with open(path, "r", encoding="utf-8") as f:
                reader = Bm.U_csv_reader(f)
                self.assertEqual(reader.fieldnames, columns)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["case_id"], "synthetic-case-1")
            for key in Diag.DIAGNOSTIC_COLUMNS:
                self.assertIn(key, rows[0])
                self.assertNotEqual(rows[0][key], "")
                self.assertEqual(float(rows[0][key]), float(row[key]))
            self.assertEqual(len({r["case_id"] for r in rows}), 1)
            # 旧列未被破坏
            self.assertAlmostEqual(float(rows[0]["kl_D"]), kl["D"], places=12)
            self.assertAlmostEqual(
                float(rows[0]["kv_restore_delta"]), kl["D"] - kl["C"], places=12
            )
            self.assertEqual(len(rows[0]), len(columns))


    def test_bf16_large_vocab_fp32_rounding_recheck_fp64(self):
        # 独立验收复现用例：FP32 加性 KL 出现 -1.5268e-8，FP64 参考约 6.2339e-9
        n = 248320
        a = torch.full((n,), -60.0, dtype=torch.bfloat16)
        a[0] = 0.0
        a[1] = -14.0
        b = a.clone()
        b[1] = -14.125
        corrections = []
        diag = Diag.additive_diagnostics(a, b, a, a, corrections=corrections)
        self.assertEqual(len(corrections), 2)
        expected_fp64 = 6.23387982246289e-09
        for rec in corrections:
            self.assertEqual(rec["reason"], "fp32_negative_recomputed_fp64")
            self.assertLess(rec["fp32"], 0.0)
            self.assertAlmostEqual(rec["fp32"], -1.5268085462594172e-08, delta=1e-12)
            self.assertAlmostEqual(rec["fp64"], expected_fp64, delta=1e-13)
            self.assertEqual(rec["final"], rec["fp64"])
            self.assertGreaterEqual(rec["final"], 0.0)
        for key in ("kl_D_to_add", "kl_A_to_add"):
            self.assertTrue(math.isfinite(diag[key]))
            self.assertGreaterEqual(diag[key], 0.0)
            self.assertAlmostEqual(diag[key], expected_fp64, delta=1e-13)
        # 不传 corrections 时也不抛异常
        diag2 = Diag.additive_diagnostics(a, b, a, a)
        self.assertAlmostEqual(diag2["kl_D_to_add"], expected_fp64, delta=1e-13)

    def test_abnormal_negative_still_fails(self):
        a = torch.tensor([0.1, -0.2, 0.3])
        b = torch.tensor([0.5, 0.1, -0.2])
        c = torch.tensor([-0.1, 0.4, 0.2])
        d = torch.tensor([0.2, -0.1, 0.0])
        with patch.object(Diag.U, "kl_divergence", return_value=-1e-5), patch.object(
            Diag, "_kl_fp64", return_value=-1e-3
        ):
            with self.assertRaises(RuntimeError):
                Diag.additive_diagnostics(a, b, c, d)
        with patch.object(Diag.U, "kl_divergence", return_value=float("nan")):
            with self.assertRaises(RuntimeError):
                Diag.additive_diagnostics(a, b, c, d)
        with patch.object(Diag.U, "kl_divergence", return_value=-1e-5), patch.object(
            Diag, "_kl_fp64", return_value=float("inf")
        ):
            with self.assertRaises(RuntimeError):
                Diag.additive_diagnostics(a, b, c, d)

    def test_positive_path_keeps_fp32_definition(self):
        a = torch.tensor([0.1, -0.2, 0.3])
        b = torch.tensor([0.5, 0.1, -0.2])
        c = torch.tensor([-0.1, 0.4, 0.2])
        d = torch.tensor([0.2, -0.1, 0.0])
        with patch.object(Diag.U, "kl_divergence", side_effect=[0.25, 0.5]), patch.object(
            Diag, "_kl_fp64", side_effect=AssertionError("FP64 不应在非负路径调用")
        ):
            diag = Diag.additive_diagnostics(a, b, c, d)
        self.assertEqual(diag, {"kl_D_to_add": 0.25, "kl_A_to_add": 0.5})


if __name__ == "__main__":
    unittest.main()
