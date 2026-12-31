# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Google Inc. HuggingFace Inc. team. All rights reserved.
# MLX adaptation and modifications maintained by Nick One-Drop. See NOTICE.
"""Full-vocabulary Gemma 2 encoder with optional preconverted quantized weights."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

#: Sana caption feature width; full upstream embedding vocabulary is retained.
GEMMA_HIDDEN = 2304


@dataclass(frozen=True)
class GemmaConfig:
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    rope_theta: float = 10000.0
    query_pre_attn_scalar: float = 256.0
    attn_logit_softcapping: float | None = 50.0

    @classmethod
    def from_dict(cls, payload: dict) -> "GemmaConfig":
        return cls(**{f: payload[f] for f in cls.__dataclass_fields__ if f in payload})


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        # HF는 fp32로 올려 계산하고 입력 dtype으로 내린다. 같은 순서를 따른다.
        out = mx.fast.rms_norm(
            x.astype(mx.float32), 1.0 + self.weight.astype(mx.float32), self.eps
        )
        return out.astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.heads, self.kv_heads, self.depth = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        self.scale = cfg.query_pre_attn_scalar**-0.5
        dim = cfg.hidden_size
        self.q_proj = nn.Linear(dim, self.heads * self.depth, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_heads * self.depth, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_heads * self.depth, bias=False)
        self.o_proj = nn.Linear(self.heads * self.depth, dim, bias=False)
        self.rope = nn.RoPE(self.depth, traditional=False, base=cfg.rope_theta)

    def __call__(self, x, bias, softcap: float | None):
        batch, length, _ = x.shape

        def split(t, heads):
            return t.reshape(batch, length, heads, self.depth).transpose(0, 2, 1, 3)

        q = self.rope(split(self.q_proj(x), self.heads))
        k = self.rope(split(self.k_proj(x), self.kv_heads))
        v = split(self.v_proj(x), self.kv_heads)
        if softcap is None:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=bias.astype(q.dtype)
            )
        else:
            # eager 경로. GQA는 키를 반복해서 맞춘다(HF `repeat_kv`와 같다).
            repeats = self.heads // self.kv_heads
            k, v = mx.repeat(k, repeats, axis=1), mx.repeat(v, repeats, axis=1)
            scores = (q @ k.swapaxes(-1, -2)) * self.scale
            scores = mx.tanh(scores / softcap) * softcap
            scores = scores + bias.astype(scores.dtype)
            # HF는 softmax를 fp32로 하고 다시 내린다.
            probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v.dtype)
            out = probs @ v
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


class MLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        eps = cfg.rms_norm_eps
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps)
        self.pre_feedforward_layernorm = RMSNorm(cfg.hidden_size, eps)
        self.post_feedforward_layernorm = RMSNorm(cfg.hidden_size, eps)

    def __call__(self, x, bias, softcap):
        h = x + self.post_attention_layernorm(
            self.self_attn(self.input_layernorm(x), bias, softcap)
        )
        return h + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(h))
        )


class Gemma2(nn.Module):
    """HF `Gemma2Model`(LM head 없음)의 MLX 판. 출력은 마지막 norm 뒤의 hidden state다."""

    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [Layer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, ids, mask, *, softcap: float | None = None):
        """`ids`·`mask` (B, L) → (B, L, hidden). `mask`는 1이 실토큰이다."""
        h = self.embed_tokens(ids)
        # HF는 정규화 상수를 hidden의 dtype으로 만든다. sqrt(2304) = 48이라 bf16에서도 정확하다.
        h = h * mx.array(math.sqrt(self.cfg.hidden_size), dtype=h.dtype)
        length = ids.shape[1]
        idx = mx.arange(length)
        allowed = (idx[None, :] <= idx[:, None])[None] & (mask[:, None, :] > 0)
        bias = mx.where(allowed, 0.0, -mx.inf)[:, None]  # (B, 1, L, L)
        for layer in self.layers:
            h = layer(h, bias, softcap)
        return self.norm(h)


class GemmaEncoder:
    """Full-vocabulary, local-only Gemma 2 encoder with explicit attention semantics."""

    def __init__(self, upstream, *, dtype="bfloat16", attention_impl="eager"):
        import json
        from pathlib import Path

        from transformers import AutoTokenizer

        from .renderer import load_weights

        if attention_impl not in ("sdpa", "eager"):
            raise ValueError("attention_impl must be 'sdpa' or 'eager'")
        if dtype not in ("bfloat16", "float32"):
            raise ValueError("Gemma dtype must be bfloat16 or float32")
        root = Path(upstream).expanduser()
        artifact = root / "gemma.json"
        if artifact.is_file():
            meta = json.loads(artifact.read_text())
            self.raw_config = json.loads((root / "config.json").read_text())
        else:
            meta = None
            self.raw_config = json.loads(
                (root / "text_encoder/config.json").read_text()
            )
        cfg = GemmaConfig.from_dict(self.raw_config)
        if cfg.vocab_size != 256000 or cfg.hidden_size != GEMMA_HIDDEN:
            raise ValueError(
                "Expected full upstream Gemma 2 vocabulary and Sana caption width"
            )
        self.model = Gemma2(cfg)
        if meta:
            if dtype != meta["dtype"]:
                raise ValueError(
                    "Requested dtype differs from the quantized artifact dtype"
                )
            quantize_gemma(
                self.model,
                bits=meta["bits"],
                embed_bits=meta["embed_bits"],
                group_size=meta["group_size"],
            )
            weights = mx.load(str(root / "model.safetensors"))
        else:
            index = json.loads(
                (root / "text_encoder/model.safetensors.index.json").read_text()
            )
            weights = {}
            for name in sorted(set(index["weight_map"].values())):
                shard = mx.load(str(root / "text_encoder" / name))
                if weights.keys() & shard.keys():
                    raise ValueError("Duplicate Gemma tensor keys across shards")
                weights.update(
                    {k: v.astype(getattr(mx, dtype)) for k, v in shard.items()}
                )
            if set(weights) != set(index["weight_map"]):
                raise ValueError("Gemma shard keys differ from the upstream index")
        load_weights(self.model, weights)
        self.quantization = meta
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(root / "tokenizer"), local_files_only=True
        )
        if len(self.tokenizer) != cfg.vocab_size:
            raise ValueError(
                "Tokenizer vocabulary differs from the model embedding table"
            )
        self.attention_impl = attention_impl
        self.softcap = cfg.attn_logit_softcapping if attention_impl == "eager" else None

    def encode(self, prompt, *, max_sequence_length=300, instruction=None):
        import numpy as np

        from .prompt import DEFAULT_INSTRUCTION, prepare_prompt

        ids, mask, select = prepare_prompt(
            self.tokenizer,
            prompt,
            max_sequence_length=max_sequence_length,
            instruction=DEFAULT_INSTRUCTION if instruction is None else instruction,
        )
        hidden = self.model(mx.array(ids), mx.array(mask), softcap=self.softcap)
        selected_mask = mask[:, select]
        # Single-image pipeline: remove padded tokens so DiT cross attention needs no padding mask.
        selected = hidden[:, select][:, np.flatnonzero(selected_mask[0]).tolist()]
        mx.eval(selected)
        return selected


def quantize_gemma(model, *, bits, embed_bits, group_size=64):
    """Quantize weights while retaining every embedding row."""
    if bits not in (0, 4, 8) or embed_bits not in (0, 4, 8):
        raise ValueError("Gemma bits must be 0, 4 or 8")
    if bits:
        nn.quantize(
            model,
            bits=bits,
            group_size=group_size,
            class_predicate=lambda _p, m: isinstance(m, nn.Linear),
        )
    if embed_bits:
        nn.quantize(
            model,
            bits=embed_bits,
            group_size=group_size,
            class_predicate=lambda _p, m: isinstance(m, nn.Embedding),
        )
