"""NOA R0 模型运行时：加载、预填充、快照、恢复与探测。

复用上游 split-prefill 的模型加载与缓存快照实现（只读引用），并在其上补齐：
- 文本路径显式 position_ids 与 KV 长度校验；
- 快照 / 恢复的结构校验与存储隔离；
- 从任意逻辑起点继续的 probe。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache

from splitprefill import cache as sp_cache
from splitprefill import model as sp_model
from splitprefill.cache import CacheSnapshot, build_cache, new_cache, zero_recurrent
from splitprefill.config import ModelConfig

REQUIRED_MODEL_CLASS = "Qwen3_5ForCausalLM"
REQUIRED_TEXT_CLASS = "Qwen3_5TextModel"
FEEDS = ("tokenwise", "chunked")


class StateValidationError(RuntimeError):
    """快照 / 恢复结构校验失败（带层号与字段）。"""


def _fail(msg: str) -> "StateValidationError":
    return StateValidationError(msg)


# --------------------------------------------------------------------------- 模型加载
def text_config(model) -> Any:
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def load(config: str | Any) -> Tuple[Any, Any]:
    """加载模型与分词器并校验运行前提。

    调用上游 `ModelConfig.load` 与 `splitprefill.model.load`；校验权重全部在 GPU、
    dtype 为 bfloat16、实际加载的类为 Qwen3_5ForCausalLM + Qwen3_5TextModel。
    """
    cfg = config if isinstance(config, ModelConfig) else ModelConfig.load(config)
    model, tokenizer = sp_model.load(cfg)
    describe(model, tokenizer, cfg)
    return model, tokenizer


def _cache_layer_kinds(model) -> Tuple[List[int], List[int]]:
    cache = new_cache(model)
    attn: List[int] = []
    rec: List[int] = []
    for i, layer in enumerate(cache.layers):
        if sp_cache.is_attention_layer(layer):
            attn.append(i)
        if sp_cache.is_recurrent_layer(layer):
            rec.append(i)
    return attn, rec


def describe(model, tokenizer, cfg: Optional[ModelConfig] = None) -> Dict[str, Any]:
    """校验并返回实际运行配置（类名、设备、dtype、层类型、注意力实现等）。"""
    tcfg = text_config(model)
    model_cls = type(model).__name__
    text_cls = type(getattr(model, "model", None)).__name__
    if model_cls != REQUIRED_MODEL_CLASS:
        raise RuntimeError(f"模型类不符合要求：{model_cls} != {REQUIRED_MODEL_CLASS}")
    if text_cls != REQUIRED_TEXT_CLASS:
        raise RuntimeError(f"文本模型类不符合要求：{text_cls} != {REQUIRED_TEXT_CLASS}")
    if model.training:
        raise RuntimeError("模型必须处于 eval 模式")

    devices = {str(p.device) for p in model.parameters()}
    if len(devices) != 1:
        raise RuntimeError(f"参数分布不对齐：{sorted(devices)}")
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"模型参数不在 GPU 上：{device}")
    dtypes = {str(p.dtype) for p in model.parameters()}
    if dtypes != {str(torch.bfloat16)}:
        raise RuntimeError(f"模型参数不是 bfloat16：{sorted(dtypes)}")

    layer_types = list(tcfg.layer_types)
    n_attn_cfg = sum(1 for t in layer_types if t == "full_attention")
    n_rec_cfg = sum(1 for t in layer_types if t == "linear_attention")
    attn_layers, rec_layers = _cache_layer_kinds(model)
    if len(layer_types) != tcfg.num_hidden_layers:
        raise RuntimeError("layer_types 与 num_hidden_layers 不一致")
    if n_attn_cfg != len(attn_layers) or n_rec_cfg != len(rec_layers):
        raise RuntimeError(
            f"缓存层类型与配置不一致：cfg attn={n_attn_cfg} rec={n_rec_cfg}, "
            f"cache attn={len(attn_layers)} rec={len(rec_layers)}"
        )

    info: Dict[str, Any] = {
        "config_name": getattr(cfg, "name", None),
        "hf_id": getattr(cfg, "hf_id", None),
        "model_class": model_cls,
        "text_model_class": text_cls,
        "device": str(device),
        "dtype": "bfloat16",
        "eval_mode": not model.training,
        "num_hidden_layers": int(tcfg.num_hidden_layers),
        "attention_layers": attn_layers,
        "recurrent_layers": rec_layers,
        "num_attention_layers": len(attn_layers),
        "num_recurrent_layers": len(rec_layers),
        "layer_types": layer_types,
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "head_dim": int(tcfg.head_dim),
        "num_attention_heads": int(tcfg.num_attention_heads),
        "num_key_value_heads": int(tcfg.num_key_value_heads),
        "linear_num_key_heads": int(tcfg.linear_num_key_heads),
        "linear_num_value_heads": int(tcfg.linear_num_value_heads),
        "linear_key_head_dim": int(tcfg.linear_key_head_dim),
        "linear_value_head_dim": int(tcfg.linear_value_head_dim),
        "linear_conv_kernel_dim": int(tcfg.linear_conv_kernel_dim),
        "vocab_size": int(tcfg.vocab_size),
        "tie_word_embeddings": bool(getattr(tcfg, "tie_word_embeddings", False)),
        "tokenizer_class": None if tokenizer is None else type(tokenizer).__name__,
        "pad_token_id": None if tokenizer is None else tokenizer.pad_token_id,
        "eos_token_id": None if tokenizer is None else tokenizer.eos_token_id,
    }
    if cfg is not None:
        info["query_feed"] = cfg.query_feed
        if cfg.query_feed not in FEEDS:
            raise RuntimeError(f"不支持的 query_feed：{cfg.query_feed}")
    return info


# --------------------------------------------------------------------------- RoPE 规格
@dataclass
class RopeSpec:
    """文本路径 rotary embedding 的关键参数（只读）。"""

    inv_freq: torch.Tensor  # FP32, [rotary_dim // 2]
    rotary_dim: int
    head_dim: int
    rope_type: str


def rope_spec(model) -> RopeSpec:
    """读取文本 rotary embedding 的 inv_freq 并校验布局。"""
    tcfg = text_config(model)
    rope_params = getattr(tcfg, "rope_parameters", None) or {}
    rope_type = rope_params.get("rope_type", "default")
    head_dim = int(tcfg.head_dim)
    partial = float(rope_params.get("partial_rotary_factor", 1.0))
    rotary_dim = int(head_dim * partial)
    rotary = model.model.rotary_emb
    inv_freq = getattr(rotary, "inv_freq", None)
    if rope_type != "default":
        raise RuntimeError(f"仅支持默认 RoPE，实际 rope_type={rope_type!r}")
    if head_dim != 256 or rotary_dim != 64:
        raise RuntimeError(f"不支持的 RoPE 布局：head_dim={head_dim}, rotary_dim={rotary_dim}")
    if inv_freq is None or tuple(inv_freq.shape) != (rotary_dim // 2,):
        raise RuntimeError(f"inv_freq 形状不符合预期：{None if inv_freq is None else tuple(inv_freq.shape)}")
    if getattr(rotary, "attention_scaling", 1.0) != 1.0:
        raise RuntimeError(f"不支持的 attention_scaling={getattr(rotary, 'attention_scaling', None)}")
    return RopeSpec(
        inv_freq=inv_freq.detach().to(torch.float32).clone(),
        rotary_dim=rotary_dim,
        head_dim=head_dim,
        rope_type=rope_type,
    )


# --------------------------------------------------------------------------- KV 长度 / 单次前向
def kv_length(cache: DynamicCache) -> int:
    """当前 KV 序列长度（混合缓存取完整注意力层的长度）。"""
    return int(cache.get_seq_length())


def _as_input_ids(ids, device) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        tensor = ids.detach().to(device=device, dtype=torch.long)
    else:
        tensor = torch.as_tensor(ids, dtype=torch.long, device=device)
    if tensor.ndim == 1:
        tensor = tensor[None, :]
    if tensor.ndim != 2 or tensor.shape[1] < 1:
        raise ValueError(f"输入 ids 形状不合法：{tuple(tensor.shape)}")
    return tensor


@torch.inference_mode()
def forward_chunk(
    model,
    cache: DynamicCache,
    ids: torch.Tensor,
    start: int,
    *,
    explicit_position: bool = True,
    logits_to_keep: int = 1,
):
    """显式传入 position_ids=arange(start, start+n) 做一次文本前向并校验 KV 长度。"""
    ids = _as_input_ids(ids, model_device(model))
    n = ids.shape[1]
    before = kv_length(cache)
    if before != start:
        raise RuntimeError(f"前向前 KV 长度 {before} != 期望起点 {start}")
    position_ids = None
    if explicit_position:
        position_ids = torch.arange(start, start + n, device=ids.device, dtype=torch.long)[None, :]
    out = model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        position_ids=position_ids,
        logits_to_keep=logits_to_keep,
    )
    cache_out = out.past_key_values
    after = kv_length(cache_out)
    if after != start + n:
        raise RuntimeError(f"前向后 KV 长度 {after} != 期望 {start + n}")
    return out


# --------------------------------------------------------------------------- prefill
@torch.inference_mode()
def prefill(model, ids) -> DynamicCache:
    """从位置 0 一次前向构造活缓存；返回未经问题续写的缓存。"""
    ids = _as_input_ids(ids, model_device(model))
    T = int(ids.shape[1])
    cache = new_cache(model)
    if kv_length(cache) != 0:
        raise RuntimeError("新建缓存长度不为 0")
    forward_chunk(model, cache, ids, start=0, explicit_position=True, logits_to_keep=1)
    if kv_length(cache) != T:
        raise RuntimeError(f"预填充 KV 长度 {kv_length(cache)} != 输入长度 {T}")
    return cache


# --------------------------------------------------------------------------- snapshot
@torch.inference_mode()
def snapshot(live: DynamicCache) -> CacheSnapshot:
    """深拷贝两个通道；校验副本与活缓存不共享存储。"""
    if not isinstance(live, DynamicCache):
        raise StateValidationError(f"snapshot 需要 DynamicCache，实际 {type(live).__name__}")
    snap = sp_cache.snapshot(live)
    for i, layer in enumerate(live.layers):
        if i in snap.kv:
            src_k, src_v = layer.keys, layer.values
            dst = snap.kv[i]
            if dst["keys"].data_ptr() == src_k.data_ptr() or dst["values"].data_ptr() == src_v.data_ptr():
                raise StateValidationError(f"layer {i}: KV 快照与活缓存共享存储")
        if i in snap.rec:
            dst = snap.rec[i]
            for fld, live_attr in (("recurrent_states", "recurrent_states"), ("conv_states", "conv_states")):
                src = getattr(layer, live_attr, None)
                if src is not None and dst[fld] is not None and dst[fld].data_ptr() == src.data_ptr():
                    raise StateValidationError(f"layer {i}: {fld} 快照与活缓存共享存储")
    return snap


# --------------------------------------------------------------------------- restore
def _snapshot_kv_length(kv: CacheSnapshot) -> int:
    lengths = {int(e["keys"].shape[-2]) for e in kv.kv.values()}
    if len(lengths) != 1:
        raise StateValidationError(f"KV 层长度不一致：{sorted(lengths)}")
    return lengths.pop()


def validate_channels(model, kv: CacheSnapshot, rec: CacheSnapshot) -> int:
    """按通道校验层集合、形状、dtype、device；返回 KV 长度。"""
    if not isinstance(kv, CacheSnapshot) or not isinstance(rec, CacheSnapshot):
        raise StateValidationError("build_cache 入参必须是 CacheSnapshot")
    tcfg = text_config(model)
    device = model_device(model)
    attn_layers, rec_layers = _cache_layer_kinds(model)

    missing_kv = [i for i in attn_layers if i not in kv.kv]
    extra_kv = sorted(i for i in kv.kv if i not in attn_layers)
    if missing_kv or extra_kv:
        raise StateValidationError(f"KV 层集合不匹配：缺失 {missing_kv}，多余 {extra_kv}")
    missing_rec = [i for i in rec_layers if i not in rec.rec]
    extra_rec = sorted(i for i in rec.rec if i not in rec_layers)
    if missing_rec or extra_rec:
        raise StateValidationError(f"循环层集合不匹配：缺失 {missing_rec}，多余 {extra_rec}")

    lengths: Dict[int, int] = {}
    for i in attn_layers:
        e = kv.kv[i]
        keys, values = e.get("keys"), e.get("values")
        if keys is None or values is None:
            raise StateValidationError(f"layer {i}: K/V 缺失（keys={type(keys)}, values={type(values)}）")
        if keys.ndim != 4 or values.shape != keys.shape:
            raise StateValidationError(
                f"layer {i}: K/V 形状不合法 keys={tuple(keys.shape)} values={tuple(values.shape)}"
            )
        b, h, T, d = keys.shape
        if b != 1 or h != int(tcfg.num_key_value_heads) or d != int(tcfg.head_dim):
            raise StateValidationError(f"layer {i}: KV 形状 {tuple(keys.shape)} 与配置不符")
        if keys.dtype != torch.bfloat16 or values.dtype != torch.bfloat16:
            raise StateValidationError(f"layer {i}: KV dtype 不是 bfloat16：{keys.dtype}/{values.dtype}")
        if keys.device != device or values.device != device:
            raise StateValidationError(f"layer {i}: KV 设备 {keys.device} 与模型 {device} 不一致")
        if T < 1:
            raise StateValidationError(f"layer {i}: KV 长度 {T} < 1")
        lengths[i] = int(T)
    if len(set(lengths.values())) != 1:
        raise StateValidationError(f"KV 长度跨层不一致：{lengths}")

    rec_dtypes = set()
    conv_dtypes = set()
    for i in rec_layers:
        e = rec.rec[i]
        r, c = e.get("recurrent_states"), e.get("conv_states")
        if r is None:
            raise StateValidationError(f"layer {i}: GDN recurrent_states 为空")
        if c is None:
            raise StateValidationError(f"layer {i}: Conv conv_states 为空")
        exp_r = (1, int(tcfg.linear_num_value_heads), int(tcfg.linear_key_head_dim), int(tcfg.linear_value_head_dim))
        if tuple(r.shape) != exp_r:
            raise StateValidationError(f"layer {i}: GDN 形状 {tuple(r.shape)} != {exp_r}")
        conv_dim = 2 * int(tcfg.linear_num_key_heads) * int(tcfg.linear_key_head_dim) + int(tcfg.linear_num_value_heads) * int(tcfg.linear_value_head_dim)
        exp_c = (1, conv_dim, int(tcfg.linear_conv_kernel_dim))
        if tuple(c.shape) != exp_c:
            raise StateValidationError(f"layer {i}: Conv 形状 {tuple(c.shape)} != {exp_c}")
        if r.device != device or c.device != device:
            raise StateValidationError(f"layer {i}: 循环状态设备 {r.device}/{c.device} 与模型 {device} 不一致")
        rec_dtypes.add(str(r.dtype))
        conv_dtypes.add(str(c.dtype))
    if len(rec_dtypes) != 1 or len(conv_dtypes) != 1:
        raise StateValidationError(f"循环状态 dtype 跨层不一致：gdn={sorted(rec_dtypes)} conv={sorted(conv_dtypes)}")

    return _snapshot_kv_length(kv)


@torch.inference_mode()
def restore(model, kv: CacheSnapshot, rec: CacheSnapshot) -> DynamicCache:
    """按通道组装缓存并校验恢复结果（无共享可写存储）。"""
    T = validate_channels(model, kv, rec)
    cache = build_cache(model, kv=kv, rec=rec)
    attn_layers, rec_layers = _cache_layer_kinds(model)

    for i in attn_layers:
        layer = cache.layers[i]
        src = kv.kv[i]
        if not getattr(layer, "is_initialized", False):
            raise StateValidationError(f"layer {i}: KV 层未标记初始化")
        if layer.keys is None or layer.values is None:
            raise StateValidationError(f"layer {i}: 恢复后 K/V 为空")
        if tuple(layer.keys.shape) != tuple(src["keys"].shape):
            raise StateValidationError(f"layer {i}: 恢复后 K 形状 {tuple(layer.keys.shape)} 不符")
        if not torch.equal(layer.keys, src["keys"]) or not torch.equal(layer.values, src["values"]):
            raise StateValidationError(f"layer {i}: 恢复后 K/V 与快照不逐位相同")
        if layer.keys.data_ptr() == src["keys"].data_ptr() or layer.values.data_ptr() == src["values"].data_ptr():
            raise StateValidationError(f"layer {i}: 恢复后 KV 与快照共享存储")

    for i in rec_layers:
        layer = cache.layers[i]
        src = rec.rec[i]
        if not getattr(layer, "is_recurrent_states_initialized", False):
            raise StateValidationError(f"layer {i}: recurrent_states 未标记初始化")
        if not getattr(layer, "is_conv_states_initialized", False):
            raise StateValidationError(f"layer {i}: conv_states 未标记初始化")
        if not getattr(layer, "has_previous_state", False):
            raise StateValidationError(f"layer {i}: has_previous_state 未置位")
        if layer.recurrent_states is None or layer.conv_states is None:
            raise StateValidationError(f"layer {i}: 恢复后循环状态为空")
        if not torch.equal(layer.recurrent_states, src["recurrent_states"]):
            raise StateValidationError(f"layer {i}: 恢复后 GDN 与快照不逐位相同")
        if not torch.equal(layer.conv_states, src["conv_states"]):
            raise StateValidationError(f"layer {i}: 恢复后 Conv 与快照不逐位相同")
        if (
            layer.recurrent_states.data_ptr() == src["recurrent_states"].data_ptr()
            or layer.conv_states.data_ptr() == src["conv_states"].data_ptr()
        ):
            raise StateValidationError(f"layer {i}: 恢复后循环状态与快照共享存储")

    if kv_length(cache) != T:
        raise StateValidationError(f"恢复后 KV 长度 {kv_length(cache)} != 快照长度 {T}")
    if not cache.has_previous_state():
        raise StateValidationError("恢复后缓存未标记 has_previous_state")
    return cache


# --------------------------------------------------------------------------- probe / 续写
@torch.inference_mode()
def probe(
    model,
    live: DynamicCache,
    ids,
    feed: str = "tokenwise",
    *,
    explicit_position: bool = True,
) -> Tuple[torch.Tensor, DynamicCache]:
    """从当前 KV 长度继续处理问题，返回最后一个 Token 的全词表 FP32 logits 与更新后缓存。"""
    if feed not in FEEDS:
        raise ValueError(f"不支持的 feed：{feed!r}")
    ids = _as_input_ids(ids, model_device(model))
    t = kv_length(live)
    n = int(ids.shape[1])
    if feed == "tokenwise":
        out = None
        for i in range(n):
            out = forward_chunk(
                model, live, ids[:, i : i + 1], start=t + i, explicit_position=explicit_position
            )
    else:
        out = forward_chunk(model, live, ids, start=t, explicit_position=explicit_position)
    logits = out.logits[0, -1, :].detach().float()
    if logits.numel() == 0:
        raise RuntimeError("probe 未产生 logits")
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"probe logits 含非有限值（起点 {t}, 长度 {n}, feed {feed}）")
    return logits, out.past_key_values


@torch.inference_mode()
def continue_tokens(
    model,
    cache: DynamicCache,
    ids,
    *,
    block_size: Optional[int] = None,
    explicit_position: bool = True,
) -> Tuple[torch.Tensor, DynamicCache]:
    """从当前缓存继续处理一段 Token。

    block_size=None：一次整段前向；block_size=1：逐 Token；>1：按块续写，
    末尾单 Token 块自然走单步路径。
    """
    ids = _as_input_ids(ids, model_device(model))
    t = kv_length(cache)
    n = int(ids.shape[1])
    if block_size is not None and block_size < 1:
        raise ValueError(f"block_size 必须 >= 1：{block_size}")
    out = None
    if block_size is None or block_size >= n:
        out = forward_chunk(model, cache, ids, start=t, explicit_position=explicit_position)
    else:
        pos = 0
        while pos < n:
            step = min(block_size, n - pos)
            out = forward_chunk(
                model,
                cache,
                ids[:, pos : pos + step],
                start=t + pos,
                explicit_position=explicit_position,
            )
            pos += step
    logits = out.logits[0, -1, :].detach().float()
    if not torch.isfinite(logits).all():
        raise RuntimeError("continue_tokens logits 含非有限值")
    return logits, out.past_key_values


def encode_ids(tokenizer, text: str) -> torch.Tensor:
    """文本转一维 Token ID（无 special tokens、无 padding）。"""
    enc = tokenizer(text, add_special_tokens=False)
    ids = enc["input_ids"]
    return torch.tensor(list(ids), dtype=torch.long)


__all__ = [
    "CacheSnapshot",
    "FEEDS",
    "REQUIRED_MODEL_CLASS",
    "REQUIRED_TEXT_CLASS",
    "RopeSpec",
    "StateValidationError",
    "build_cache",
    "continue_tokens",
    "describe",
    "encode_ids",
    "forward_chunk",
    "kv_length",
    "load",
    "model_device",
    "new_cache",
    "prefill",
    "probe",
    "restore",
    "rope_spec",
    "snapshot",
    "text_config",
    "zero_recurrent",
]
