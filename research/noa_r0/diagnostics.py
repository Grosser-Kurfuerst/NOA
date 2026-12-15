"""三批共用的加性诊断（docs/r0/supplement.md 第 1 节）。

四组定义与 B 阶段一致：
    A = KV_exact + Rec_exact    B = KV_drop + Rec_exact
    C = KV_exact + Rec_old      D = KV_drop + Rec_old

输入为完整问题 Q 末尾、生成首个答案 Token 之前的四组全词表 logits（z_g）。
在 FP32 下构造加性预测：

    z_add = z_B + z_C − z_A = z_A + (z_B − z_A) + (z_C − z_A)
    p_add = softmax(z_add)

输出两个标量（均以 p_add 为参照分布的第二参数）：
    kl_D_to_add = KL(p_D ‖ p_add)
    kl_A_to_add = KL(p_A ‖ p_add)
并给出配对变化 kv_restore_delta = E_D − E_C（E_g = KL(p_A ‖ p_g)）。

约束：
- 只消费四组首步 logits，不做额外模型前向，不把完整 logits 写入磁盘。
- 不修改原有 KL、Top-1 与交互效应 I 的定义。
- 旧 τKL 仅作旧 KL 指标的描述性参考，不是这两个新指标的显著性阈值。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import torch

from . import util as U

GROUPS = ("A", "B", "C", "D")
DIAGNOSTIC_COLUMNS = ("kl_D_to_add", "kl_A_to_add", "kv_restore_delta")
# FP64 复核的负值容差：KL 在数学上非负，仅在 FP64 复核确认后允许把极小负舍入归零。
KL_FP64_NEG_TOL = 1e-12


def _validate_vector(logits: Any, name: str) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"{name} 必须是 torch.Tensor，实际 {type(logits).__name__}")
    if logits.ndim != 1:
        raise ValueError(f"{name} 必须是一维词表向量，实际形状 {tuple(logits.shape)}")
    if logits.numel() == 0:
        raise ValueError(f"{name} 不能为空")
    flat = logits.detach().float()
    if not torch.isfinite(flat).all():
        raise ValueError(f"{name} 含非有限值")
    return flat


def additive_logits(
    z_A: torch.Tensor,
    z_B: torch.Tensor,
    z_C: torch.Tensor,
    z_D: torch.Tensor,
) -> torch.Tensor:
    """返回 FP32 加性预测 z_add = z_B + z_C − z_A；检查形状、非空与有限性。"""
    vecs = {
        "A": _validate_vector(z_A, "z_A"),
        "B": _validate_vector(z_B, "z_B"),
        "C": _validate_vector(z_C, "z_C"),
        "D": _validate_vector(z_D, "z_D"),
    }
    shape = vecs["A"].shape
    for name in ("B", "C", "D"):
        if vecs[name].shape != shape:
            raise ValueError(
                f"四组 logits 形状不一致：z_A={tuple(shape)}, z_{name}={tuple(vecs[name].shape)}"
            )
    return (vecs["B"] + vecs["C"]) - vecs["A"]


def _kl_fp64(ref_logits: torch.Tensor, other_logits: torch.Tensor) -> float:
    """FP64 参考 KL：直接对已构造的 FP32 logits 转 double 后按同一定义计算。"""
    lp = torch.log_softmax(ref_logits.detach().to(torch.float64).reshape(-1), dim=-1)
    lg = torch.log_softmax(other_logits.detach().to(torch.float64).reshape(-1), dim=-1)
    return float(torch.sum(lp.exp() * (lp - lg)).item())


def _checked_kl(
    ref_logits: torch.Tensor,
    other_logits: torch.Tensor,
    name: str,
    corrections: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """先用既有 FP32 定义；若出现负值（贴近分布的 FP32 舍入），用 FP64 复核。"""
    value = U.kl_divergence(ref_logits, other_logits)
    if not math.isfinite(value):
        raise RuntimeError(f"加性诊断 {name} 非有限值：{value}")
    if value >= 0.0:
        return float(value)
    value64 = _kl_fp64(ref_logits, other_logits)
    if not math.isfinite(value64):
        raise RuntimeError(f"加性诊断 {name} 的 FP64 复核非有限值：{value64}")
    if value64 < -KL_FP64_NEG_TOL:
        raise RuntimeError(
            f"加性诊断 {name} 出现明显负值：fp32={value}, fp64={value64}"
        )
    final = float(value64) if value64 >= 0.0 else 0.0
    if corrections is not None:
        corrections.append(
            {
                "name": name,
                "fp32": float(value),
                "fp64": float(value64),
                "final": final,
                "reason": "fp32_negative_recomputed_fp64",
            }
        )
    return final


def additive_diagnostics(
    z_A: torch.Tensor,
    z_B: torch.Tensor,
    z_C: torch.Tensor,
    z_D: torch.Tensor,
    *,
    corrections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """返回 {'kl_D_to_add', 'kl_A_to_add'}（KL 方向：第一参数为参照分布）。

    z_add 仍用 FP32 构造；正常路径沿用既有 KL 定义。若 FP32 结果因舍入为负，
    则用 FP64 对同一 z_add 复核并记录修正；明显负值或非有限值显式失败。
    """
    z_add = additive_logits(z_A, z_B, z_C, z_D)
    out = {
        "kl_D_to_add": _checked_kl(z_D, z_add, "kl_D_to_add", corrections),
        "kl_A_to_add": _checked_kl(z_A, z_add, "kl_A_to_add", corrections),
    }
    return out


def kv_restore_delta(kl_D: float, kl_C: float) -> float:
    """保留旧循环状态、把全部 KV 换回精确 KV 的配对 KL 变化：E_D − E_C。"""
    for name, value in (("kl_D", kl_D), ("kl_C", kl_C)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} 必须是数值，实际 {type(value).__name__}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} 非有限值：{value}")
    return float(kl_D) - float(kl_C)


def diagnostic_extra(kl: Mapping[str, float], diag: Mapping[str, float]) -> Dict[str, float]:
    """合并为 paired 行新增列（供 make_paired_row 的 extra 参数使用）。"""
    return {
        "kl_D_to_add": float(diag["kl_D_to_add"]),
        "kl_A_to_add": float(diag["kl_A_to_add"]),
        "kv_restore_delta": kv_restore_delta(kl["D"], kl["C"]),
    }


__all__ = [
    "DIAGNOSTIC_COLUMNS",
    "GROUPS",
    "KL_FP64_NEG_TOL",
    "additive_diagnostics",
    "additive_logits",
    "diagnostic_extra",
    "kv_restore_delta",
]
