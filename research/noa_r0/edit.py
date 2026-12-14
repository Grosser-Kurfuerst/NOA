"""R0-B 状态编辑：中间区间 KV 删除与 Partial Δ-RoPE 位置修正。

只返回新的 KV 通道快照，不修改入参。Δ-RoPE 只作用于前 64 维（分两个连续 32 维
向量），后 192 维逐位复制；并与模型原生 `Qwen3_5TextRotaryEmbedding` +
`apply_rotary_pos_emb` 独立对照。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from splitprefill.cache import CacheSnapshot

from .runtime import RopeSpec, StateValidationError, rope_spec

# 参考自检使用的位置与 Δ
SELFCHECK_DELTAS = (64, 256, 1024)
SELFCHECK_EXTRA_POSITIONS = (0, 1, 7, 64, 256, 1024, 4095, 4096)

DIRECT_TOL = 1e-4
COMPOSITE_FP32_TOL = 2e-3
COMPOSITE_BF16_TOL = 3e-2


# --------------------------------------------------------------------------- Δ-RoPE
@torch.inference_mode()
def delta_rotate_keys(keys: torch.Tensor, delta: int, rope: RopeSpec) -> torch.Tensor:
    """给后 RoPE 的 Key（原位置 p）补旋转 −Δ，得到目标位置 p−Δ 的 Key。

    形状 [..., T, head_dim]；只旋转前 rotary_dim 维，其余逐位复制。
    """
    if keys.ndim < 2 or keys.shape[-1] != rope.head_dim:
        raise StateValidationError(f"Key 形状不合法：{tuple(keys.shape)}")
    if delta == 0:
        return keys.clone()
    half = rope.rotary_dim // 2
    if rope.inv_freq.numel() != half:
        raise StateValidationError("inv_freq 长度与旋转维度不一致")
    x = keys[..., :half].float()
    y = keys[..., half : rope.rotary_dim].float()
    theta = rope.inv_freq.to(device=keys.device, dtype=torch.float32) * float(-delta)
    cos = torch.cos(theta)
    sin = torch.sin(theta)
    out_x = x * cos - y * sin
    out_y = y * cos + x * sin
    rotated = torch.cat((out_x, out_y), dim=-1).to(keys.dtype)
    if rope.rotary_dim == keys.shape[-1]:
        return rotated
    return torch.cat((rotated, keys[..., rope.rotary_dim :]), dim=-1)


# --------------------------------------------------------------------------- 中间区间删除
@torch.inference_mode()
def drop_kv_with_stats(
    old: CacheSnapshot,
    start: int,
    end: int,
    rope: Optional[RopeSpec] = None,
    expected_layers: Optional[Sequence[int]] = None,
) -> Tuple[CacheSnapshot, Dict[str, Any]]:
    """删除 [start, end) 区间的 KV 并把后缀 Key 修正到新位置，返回 (新快照, 统计)。"""
    if not isinstance(old, CacheSnapshot):
        raise StateValidationError("drop_kv 入参必须是 CacheSnapshot")
    if not old.kv:
        raise StateValidationError("drop_kv: 入参缺少 KV 通道")
    if expected_layers is not None:
        expected = set(int(i) for i in expected_layers)
        got = set(old.kv.keys())
        if got != expected:
            raise StateValidationError(
                f"drop_kv: KV 层集合不匹配，缺失 {sorted(expected - got)}，多余 {sorted(got - expected)}"
            )

    lengths = set()
    for i, entry in old.kv.items():
        if "keys" not in entry or "values" not in entry:
            raise StateValidationError(f"layer {i}: KV 缺少 keys/values")
        keys, values = entry["keys"], entry["values"]
        if keys is None or values is None:
            raise StateValidationError(f"layer {i}: KV 为空")
        if keys.ndim != 4 or values.shape != keys.shape:
            raise StateValidationError(
                f"layer {i}: 形状不合法 keys={tuple(keys.shape)} values={tuple(values.shape)}"
            )
        lengths.add(int(keys.shape[-2]))
    if len(lengths) != 1:
        raise StateValidationError(f"drop_kv: 各层 KV 长度不一致 {sorted(lengths)}")
    T = lengths.pop()
    if not (0 <= start <= end <= T):
        raise ValueError(f"drop_kv: 区间 [{start}, {end}) 越界（KV 长度 {T}）")

    delta = end - start
    n_suffix = T - end
    rotated = delta > 0 and n_suffix > 0
    if rotated and rope is None:
        raise StateValidationError("drop_kv: 需要 RopeSpec 才能旋转非空后缀")

    new_kv: Dict[int, Dict[str, torch.Tensor]] = {}
    for i, entry in old.kv.items():
        keys, values = entry["keys"], entry["values"]
        if delta == 0:
            new_kv[i] = {"keys": keys.clone(), "values": values.clone()}
            continue
        prefix_k, suffix_k = keys[..., :start, :], keys[..., end:, :]
        prefix_v, suffix_v = values[..., :start, :], values[..., end:, :]
        if suffix_k.shape[-2] > 0:
            if rope is None:
                raise StateValidationError(f"layer {i}: 需要 RopeSpec 才能旋转非空后缀")
            suffix_k = delta_rotate_keys(suffix_k, delta, rope)
        new_kv[i] = {
            "keys": torch.cat((prefix_k, suffix_k), dim=-2).contiguous(),
            "values": torch.cat((prefix_v, suffix_v), dim=-2).contiguous(),
        }

    stats = {
        "delta": int(delta),
        "suffix_len": int(n_suffix),
        "rotated": bool(rotated),
        "layers": len(new_kv),
        "source_len": int(T),
        "target_len": int(T - delta),
    }
    return CacheSnapshot(kv=new_kv, rec={}), stats


def drop_kv(
    old: CacheSnapshot,
    start: int,
    end: int,
    rope: Optional[RopeSpec] = None,
    expected_layers: Optional[Sequence[int]] = None,
) -> CacheSnapshot:
    """只返回新的 KV 通道（不修改原快照）。"""
    new_snap, _ = drop_kv_with_stats(old, start, end, rope=rope, expected_layers=expected_layers)
    return new_snap


# --------------------------------------------------------------------------- 原生 RoPE 对照
@torch.inference_mode()
def native_rotate_keys(model, k: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """用模型原生 Qwen3_5TextRotaryEmbedding 与 apply_rotary_pos_emb 旋转 Key。

    k: [batch, heads, T, head_dim]（未旋转或待旋转 Key）
    position_ids: [batch, T] 整数位置张量
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    if position_ids.ndim != 2 or position_ids.shape != (k.shape[0], k.shape[2]):
        raise ValueError(f"position_ids 形状 {tuple(position_ids.shape)} 与 Key {tuple(k.shape)} 不匹配")
    position_ids = position_ids.to(device=k.device, dtype=torch.long)
    cos, sin = model.model.rotary_emb(k, position_ids)
    _, k_embed = apply_rotary_pos_emb(k, k, cos, sin)
    return k_embed


def _selfcheck_positions(delta: int) -> List[int]:
    positions = {delta, delta + 1, delta + 7, 1024, 4096}
    positions.update(p for p in SELFCHECK_EXTRA_POSITIONS if p >= delta)
    return sorted(positions)


@torch.inference_mode()
def rope_selfcheck(model, seed: int = 42, n_heads: int = 4) -> Dict[str, Any]:
    """Δ-RoPE 原生对照自检（公式隔离 + 复合旋转 + 逐位不变检查）。"""
    rope = rope_spec(model)
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    report: Dict[str, Any] = {
        "seed": seed,
        "head_dim": rope.head_dim,
        "rotary_dim": rope.rotary_dim,
        "tolerances": {
            "direct": DIRECT_TOL,
            "composite_fp32": COMPOSITE_FP32_TOL,
            "composite_bf16": COMPOSITE_BF16_TOL,
        },
        "direct": [],
        "composite_fp32": [],
        "composite_bf16": [],
        "bitwise": {},
        "failures": [],
    }

    def note_fail(msg: str) -> None:
        report["failures"].append(msg)

    for delta in SELFCHECK_DELTAS:
        positions = _selfcheck_positions(delta)
        n = len(positions)
        k_unrot_fp32 = (
            torch.rand((1, n_heads, n, rope.head_dim), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        ).to(device)
        k_unrot_bf16 = k_unrot_fp32.to(torch.bfloat16)
        pos_t = torch.tensor(positions, dtype=torch.long, device=device)[None, :]

        # (1) 公式隔离：同一 FP32 缓存 Key 上对比待测补旋转与原生旋转（位置 −Δ）
        cache_key_fp32 = native_rotate_keys(model, k_unrot_fp32, pos_t)
        ours = delta_rotate_keys(cache_key_fp32, delta, rope)
        neg_pos = torch.full((1, n), -delta, dtype=torch.long, device=device)
        native = native_rotate_keys(model, cache_key_fp32, neg_pos)
        err = float((ours - native).abs().max().item())
        ok = err <= DIRECT_TOL
        report["direct"].append({"delta": delta, "max_abs_diff": err, "pass": ok})
        if not ok:
            note_fail(f"direct delta={delta}: max_abs_diff={err}")

        # (2) 复合旋转：R(−Δ)R(p)K 对比 R(p−Δ)K（同一未旋转 Key）
        target_fp32 = native_rotate_keys(model, k_unrot_fp32, (pos_t - delta).clamp(min=0))
        ours_fp32 = delta_rotate_keys(cache_key_fp32, delta, rope)
        errs_fp32 = (ours_fp32 - target_fp32).abs().amax(dim=(0, 1, 3))
        for idx, p in enumerate(positions):
            e = float(errs_fp32[idx].item())
            ok = e <= COMPOSITE_FP32_TOL
            report["composite_fp32"].append({"delta": delta, "position": p, "max_abs_diff": e, "pass": ok})
            if not ok:
                note_fail(f"composite_fp32 delta={delta} p={p}: err={e}")

        cache_bf16 = native_rotate_keys(model, k_unrot_bf16, pos_t)
        target_bf16 = native_rotate_keys(model, k_unrot_bf16, (pos_t - delta).clamp(min=0))
        ours_bf16 = delta_rotate_keys(cache_bf16, delta, rope)
        errs_bf16 = (ours_bf16.float() - target_bf16.float()).abs().amax(dim=(0, 1, 3))
        for idx, p in enumerate(positions):
            e = float(errs_bf16[idx].item())
            ok = e <= COMPOSITE_BF16_TOL
            report["composite_bf16"].append({"delta": delta, "position": p, "max_abs_diff": e, "pass": ok})
            if not ok:
                note_fail(f"composite_bf16 delta={delta} p={p}: err={e}")

    # (3) 逐位不变：空删除 / 前缀 / 非旋转维 / Value
    T = 128
    layer_idx = 3
    k = (torch.rand((1, n_heads, T, rope.head_dim), generator=gen, dtype=torch.float32) * 2 - 1).to(
        device=device, dtype=torch.bfloat16
    )
    v = (torch.rand((1, n_heads, T, rope.head_dim), generator=gen, dtype=torch.float32) * 2 - 1).to(
        device=device, dtype=torch.bfloat16
    )
    src = CacheSnapshot(kv={layer_idx: {"keys": k, "values": v}}, rec={})

    # 空删除：Δ=0
    empty, empty_stats = drop_kv_with_stats(src, 40, 40, rope=rope)
    empty_ok = (
        torch.equal(empty.kv[layer_idx]["keys"], k)
        and torch.equal(empty.kv[layer_idx]["values"], v)
        and empty_stats["rotated"] is False
        and empty_stats["delta"] == 0
    )

    start, end = 32, 96
    dropped, stats = drop_kv_with_stats(src, start, end, rope=rope)
    dk, dv = dropped.kv[layer_idx]["keys"], dropped.kv[layer_idx]["values"]
    prefix_ok = torch.equal(dk[..., :start, :], k[..., :start, :])
    value_ok = torch.equal(dv, torch.cat((v[..., :start, :], v[..., end:, :]), dim=-2))
    rotary_dim = rope.rotary_dim
    nonrotary_ok = torch.equal(
        dk[..., start:, rotary_dim:], k[..., end:, rotary_dim:]
    )
    source_unchanged = torch.equal(src.kv[layer_idx]["keys"], k) and torch.equal(src.kv[layer_idx]["values"], v)
    len_ok = dk.shape[-2] == T - (end - start)
    suffix_rotated = not torch.equal(dk[..., start:, :rotary_dim], k[..., end:, :rotary_dim])

    report["bitwise"] = {
        "empty_deletion": bool(empty_ok),
        "prefix_unchanged": bool(prefix_ok),
        "value_concat_unchanged": bool(value_ok),
        "non_rotary_dim_unchanged": bool(nonrotary_ok),
        "source_unchanged": bool(source_unchanged),
        "length_after_drop": bool(len_ok),
        "suffix_actually_rotated": bool(suffix_rotated),
        "rotated": stats["rotated"],
    }
    for name in ("empty_deletion", "prefix_unchanged", "value_concat_unchanged", "non_rotary_dim_unchanged", "source_unchanged", "length_after_drop", "suffix_actually_rotated"):
        if not report["bitwise"][name]:
            note_fail(f"bitwise.{name}")

    report["pass"] = not report["failures"]
    return report
