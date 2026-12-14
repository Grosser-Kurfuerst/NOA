"""测试共用夹具：真实模型 / 分词器的单次加载缓存，以及小型随机 Qwen3.5 模型。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = RESEARCH_ROOT / "configs" / "4b.yaml"

# 小型随机模型词表大小（测试用随机 Token 必须小于它）
TINY_VOCAB = 128


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer

    from splitprefill.config import ModelConfig

    cfg = ModelConfig.load(CONFIG_PATH)
    return AutoTokenizer.from_pretrained(cfg.hf_id)


@lru_cache(maxsize=1)
def real_model():
    from noa_r0 import runtime as R

    model, tok = R.load(str(CONFIG_PATH))
    info = R.describe(model, tok, None)
    return model, tok, info


@lru_cache(maxsize=1)
def tiny_model():
    """32 层（8 完整注意力 / 24 GDN）、32 个 Value 头、head_dim=256 的小型随机模型。

    结构与真实模型一致，用于在不加载 4B 权重的情况下验证运行时与四组执行逻辑。
    """
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)
    ]
    cfg = Qwen3_5TextConfig(
        vocab_size=TINY_VOCAB,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=32,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=256,
        layer_types=layer_types,
        linear_num_key_heads=2,
        linear_num_value_heads=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        max_position_embeddings=16384,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
        dtype="bfloat16",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    model = Qwen3_5ForCausalLM(cfg)
    return model.to(device=device, dtype=torch.bfloat16).eval()


def tiny_ids(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, TINY_VOCAB, (n,), generator=g, dtype=torch.long)
