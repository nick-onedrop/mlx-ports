# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Team. All rights reserved.
# MLX adaptation and modifications maintained by Nick One-Drop. See NOTICE.
"""SANA-Sprint DiT(`SanaTransformer2DModel`)의 MLX 구현. **diffusers 0.40.0과 수치가 같아야 한다.**

    latent (B, H, W, 32)  NHWC. diffusers는 NCHW지만 여기서는 끝까지 NHWC로 둔다
        │  patch_embed (1x1 conv = Linear, patch_size 1이라 patchify가 없다)
        ▼
    tokens (B, H*W, 1152)       위치 임베딩 없음 (interpolation_scale: null)
        │  x 28 블록: adaLN 변조 → 선형 self-attn → cross-attn → GLUMBConv
        ▼
    norm_out(adaLN) → proj_out → (B, H, W, 32)

조건부 (B, L, 2304) → caption_projection(Linear → GELU tanh → Linear) → RMSNorm → (B, L, 1152).
timestep과 guidance는 각각 사인 임베딩 → MLP를 거쳐 **더해진 뒤** 6·1152로 사영된다.

**이 파일이 Swift 포팅의 기준 구현이다.** 그래서 두 가지를 지킨다.

1. **모듈 이름이 diffusers의 state_dict 키와 같다.** `convert.py`가 바꾸는 것은 conv
   가중치의 **모양**뿐이고(1x1 conv → Linear, depthwise conv → NHWC 커널), 이름은 그대로다.
   Swift도 같은 키로 같은 파일을 읽는다.
2. **Python에서만 되는 요령을 쓰지 않는다.** 모든 연산이 mlx-swift에 같은 이름으로 있다
   (matmul, conv2d(groups), rms_norm, layer_norm, SDPA). `mx.compile`은 속도용이지
   정확성의 전제가 아니다.

옮기면서 조심한 자리 (전부 diffusers 소스에서 확인):

- **self-attn은 선형 attention이다**(`SanaLinearAttnProcessor2_0`). q·k에 ReLU를 건 뒤
  **fp32로 올려** `KᵀV`를 먼저 곱한다. diffusers는 V에 1을 한 줄 덧대(pad) 분자와 분모를
  한 번에 구하는데, 여기서는 같은 값을 `q·(KᵀV)`와 `q·Σk`로 나눠 구한다(식이 같다).
  분모의 `+1e-15`도 그대로다.
- **qk_norm이 `rms_norm_across_heads`다.** 헤드로 쪼개기 **전에** 전체 폭(1152)에 RMSNorm
  (eps 1e-5, weight 있음)을 건다. self-attn과 cross-attn 둘 다다.
- **cross-attn 앞에는 정규화가 없다.** `attn2(hidden_states, ...)`에 raw 잔차가 들어간다.
  마스크는 all-ones라 바이어스가 0이므로 받지 않는다(`viz_server` 계약: 배포 마스크는
  all-ones).
- **adaLN의 LayerNorm은 affine이 없다**(`norm_elementwise_affine: false`, eps 1e-6).
  변조는 `scale_shift_table + timestep`에서 온다.
- **사인 임베딩은 `flip_sin_to_cos=True, downscale_freq_shift=0`**, 즉 [cos, sin] 순서이고
  주파수 분모가 `half`다.
- **GLUMBConv의 GLU는 채널 앞 절반이 값, 뒤 절반이 게이트다**(`torch.chunk(…, 2, dim=1)`).
  depthwise conv 뒤에 쪼갠다.

**양자화는 블록 안의 Linear만 한다**(`quantize_blocks`). DiT 파라미터 593M 중 591M이
28개 블록의 Linear(attn1/attn2의 q·k·v·out, GLUMBConv의 1x1 둘)다. 밖에 있는 것 —
patch_embed(입력 32채널), proj_out(출력), time/guidance·caption 임베딩 — 은 합쳐 2%뿐이고
조건부·timestep이 처음 들어오거나 마지막으로 나가는 자리라 남긴다. depthwise 3x3 conv도 남는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class DiTConfig:
    """`transformer/config.json`에서 **모델을 짓는 데 필요한 것만** 옮긴다."""

    in_channels: int = 32
    out_channels: int = 32
    num_attention_heads: int = 36
    attention_head_dim: int = 32
    num_layers: int = 28
    num_cross_attention_heads: int = 16
    cross_attention_head_dim: int = 72
    cross_attention_dim: int = 1152
    caption_channels: int = 2304
    mlp_ratio: float = 2.5
    attention_bias: bool = False
    norm_eps: float = 1e-6
    guidance_embeds: bool = True
    guidance_embeds_scale: float = 0.1
    qk_norm: str = "rms_norm_across_heads"
    patch_size: int = 1
    interpolation_scale: int | None = None
    norm_elementwise_affine: bool = False

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, payload: dict) -> "DiTConfig":
        cfg = cls(**{f.name: payload[f.name] for f in fields(cls) if f.name in payload})
        # **지원하지 않는 변종은 짓기 전에 멈춘다.** 조용히 다른 계산을 하는 것보다 낫다.
        if cfg.patch_size != 1:
            raise ValueError(
                f"patch_size {cfg.patch_size}는 지원하지 않는다 (Sprint는 1)"
            )
        if cfg.interpolation_scale is not None:
            raise ValueError(
                "위치 임베딩(interpolation_scale)이 있는 변종은 지원하지 않는다"
            )
        if cfg.qk_norm != "rms_norm_across_heads":
            raise ValueError(f"qk_norm {cfg.qk_norm!r}는 지원하지 않는다")
        if not cfg.guidance_embeds:
            raise ValueError("guidance 임베딩이 없는 변종(비-Sprint)은 지원하지 않는다")
        if cfg.norm_elementwise_affine:
            raise ValueError("affine adaLN 변종은 지원하지 않는다")
        return cfg

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def timestep_embedding(t, dim: int = 256, max_period: float = 10000.0):
    """diffusers `get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0)`."""
    half = dim // 2
    exponent = -math.log(max_period) * mx.arange(half, dtype=mx.float32) / half
    angles = t.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    return mx.concatenate([mx.cos(angles), mx.sin(angles)], axis=-1)


class TimestepEmbedding(nn.Module):
    """`linear_1 → SiLU → linear_2`. diffusers와 같은 이름."""

    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class TimeGuidanceEmbed(nn.Module):
    """`SanaCombinedTimestepGuidanceEmbeddings`. `(변조 6·C, 임베딩 C)`를 낸다."""

    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, dim)
        self.guidance_embedder = TimestepEmbedding(256, dim)
        self.linear = nn.Linear(dim, 6 * dim)

    def __call__(self, timestep, guidance, dtype):
        t = self.timestep_embedder(timestep_embedding(timestep).astype(dtype))
        g = self.guidance_embedder(timestep_embedding(guidance).astype(dtype))
        conditioning = t + g
        return self.linear(nn.silu(conditioning)), conditioning


class CaptionProjection(nn.Module):
    """`PixArtAlphaTextProjection`: `linear_1 → GELU(tanh) → linear_2`."""

    def __init__(self, in_features: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def __call__(self, x):
        return self.linear_2(nn.gelu_approx(self.linear_1(x)))


class RMSNorm(nn.Module):
    """diffusers `RMSNorm(elementwise_affine=True)`. 분산은 fp32로 잰다. 마지막 축에 건다.

    `bias`는 DC-AE용이다(`get_normalization("rms_norm")`이 bias를 켠다). DiT에는 없다 —
    만들지 않아야 가중치 키가 diffusers와 같게 남는다.
    """

    def __init__(self, dim: int, eps: float, bias: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))
        if bias:
            self.bias = mx.zeros((dim,))

    def __call__(self, x):
        # `mx.fast.rms_norm`은 fp32로 누적해 한 커널로 끝낸다. diffusers 식(fp32 분산 → 입력
        # dtype으로 곱 → weight dtype으로 캐스팅 → weight 곱)을 원소별 연산 넷으로 풀어 쓰던 것보다
        # 1024²·128ch fp16에서 5배 빠르다(19.0 → 3.6ms). 차이는 반올림 위치뿐이다 — fp32에서
        # 상대 1e-7, fp16에서 2.5e-4(fp16 한 단위). `verify.py`가 diffusers와 맞춰 본다.
        normed = mx.fast.rms_norm(x.astype(self.weight.dtype), self.weight, self.eps)
        return normed + self.bias if "bias" in self else normed


def _layer_norm(x, eps: float):
    """affine 없는 LayerNorm. adaLN이 변조를 따로 준다."""
    return mx.fast.layer_norm(x, None, None, eps)


class LinearSelfAttention(nn.Module):
    """`attn1` + `SanaLinearAttnProcessor2_0`. 모듈 docstring의 첫 항목 참고."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        dim, inner = cfg.inner_dim, cfg.num_attention_heads * cfg.attention_head_dim
        self.heads = cfg.num_attention_heads
        self.to_q = nn.Linear(dim, inner, bias=cfg.attention_bias)
        self.to_k = nn.Linear(dim, inner, bias=cfg.attention_bias)
        self.to_v = nn.Linear(dim, inner, bias=cfg.attention_bias)
        self.norm_q = RMSNorm(inner, eps=1e-5)
        self.norm_k = RMSNorm(inner, eps=1e-5)
        self.to_out = [nn.Linear(inner, dim)]

    def __call__(self, x):
        batch, length, _ = x.shape
        dtype = x.dtype
        q = self.norm_q(self.to_q(x))
        k = self.norm_k(self.to_k(x))
        v = self.to_v(x)

        def heads(t):
            return t.reshape(batch, length, self.heads, -1).transpose(0, 2, 1, 3)

        # (B, h, N, d). ReLU 커널 뒤에 fp32로 올린다 — diffusers가 `.float()`를 하는 자리다.
        q = nn.relu(heads(q)).astype(mx.float32)
        k = nn.relu(heads(k)).astype(mx.float32)
        v = heads(v).astype(mx.float32)
        kv = k.transpose(0, 1, 3, 2) @ v  # (B, h, d, d)
        numerator = q @ kv  # (B, h, N, d)
        denominator = q @ mx.sum(k, axis=2)[..., None]  # (B, h, N, 1)
        out = numerator / (denominator + 1e-15)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1).astype(dtype)
        out = self.to_out[0](out)
        if dtype == mx.float16:
            out = mx.clip(out, -65504, 65504)  # diffusers와 같은 안전장치
        return out


class CrossAttention(nn.Module):
    """`attn2` + `SanaAttnProcessor2_0`. 마스크는 받지 않는다(all-ones)."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        dim = cfg.inner_dim
        inner = cfg.num_cross_attention_heads * cfg.cross_attention_head_dim
        self.heads = cfg.num_cross_attention_heads
        self.head_dim = cfg.cross_attention_head_dim
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(cfg.cross_attention_dim, inner)
        self.to_v = nn.Linear(cfg.cross_attention_dim, inner)
        self.norm_q = RMSNorm(inner, eps=1e-5)
        self.norm_k = RMSNorm(inner, eps=1e-5)
        self.to_out = [nn.Linear(inner, dim)]

    def split_heads(self, t):
        return t.reshape(t.shape[0], t.shape[1], self.heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

    def project_context(self, context):
        """조건부 (B, L, C) → 헤드로 쪼갠 `(K, V)`. **조건부에만 의존한다** — 렌더 한 번에
        스텝이 몇이든 블록마다 한 번만 계산하면 된다(`SanaDiT.encode_context`)."""
        return self.split_heads(self.norm_k(self.to_k(context))), self.split_heads(
            self.to_v(context)
        )

    def __call__(self, x, context):
        """`context`는 조건부 (B, L, C)이거나 `project_context`가 낸 `(K, V)`다."""
        batch, length, _ = x.shape
        k, v = context if isinstance(context, tuple) else self.project_context(context)
        q = self.norm_q(self.to_q(x))
        out = mx.fast.scaled_dot_product_attention(
            self.split_heads(q), k, v, scale=1.0 / math.sqrt(self.head_dim)
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.to_out[0](out)


class GLUMBConv(nn.Module):
    """1x1 → SiLU → depthwise 3x3 → GLU(SiLU) → 1x1. **NHWC**로 돈다.

    1x1 conv는 Linear로 옮겼다(`convert.py`가 (O, I, 1, 1) → (O, I)로 접는다). 키 이름은
    diffusers의 `conv_inverted`/`conv_point` 그대로다.
    """

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        dim = cfg.inner_dim
        hidden = int(cfg.mlp_ratio * dim)
        self.conv_inverted = nn.Linear(dim, hidden * 2)
        self.conv_depth = nn.Conv2d(
            hidden * 2, hidden * 2, 3, stride=1, padding=1, groups=hidden * 2
        )
        self.conv_point = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):  # (B, H, W, C)
        x = nn.silu(self.conv_inverted(x))
        x = self.conv_depth(x)
        value, gate = mx.split(x, 2, axis=-1)
        return self.conv_point(value * nn.silu(gate))


class SanaBlock(nn.Module):
    """`SanaTransformerBlock`. 변조 → self-attn → cross-attn → FFN."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.eps = cfg.norm_eps
        self.attn1 = LinearSelfAttention(cfg)
        self.attn2 = CrossAttention(cfg)
        self.ff = GLUMBConv(cfg)
        self.scale_shift_table = mx.zeros((6, cfg.inner_dim))
        # 해상도별 `mx.compile` 함수. Module의 자식(파라미터 트리)으로 잡히지 않게 우회해 둔다.
        object.__setattr__(self, "_compiled", {})

    def __call__(self, x, context, timestep, height: int, width: int):
        """`context`는 조건부 (B, L, C)이거나 `attn2.project_context`가 낸 `(K, V)`다.

        **블록 하나를 `mx.compile`로 돈다.** adaLN 변조·gate·잔차 같은 원소별 연산이 붙어 한
        커널이 된다(forward 163 → 157ms, fp16, 결과는 비트 단위로 같다). 컴파일된 그래프는
        가중치를 상수로 잡는다 — **적재가 끝난 뒤에** 처음 부르므로 문제없지만, 가중치를 바꾼 뒤에는
        `_compiled`를 비워야 한다.
        """
        if not isinstance(context, tuple):
            context = self.attn2.project_context(context)
        fn = self._compiled.get((height, width))
        if fn is None:
            fn = self._compiled[(height, width)] = mx.compile(
                lambda x, k, v, timestep: self.forward(
                    x, (k, v), timestep, height, width
                )
            )
        return fn(x, *context, timestep)

    def forward(self, x, context, timestep, height: int, width: int):
        batch, _, dim = x.shape
        mod = self.scale_shift_table[None] + timestep.reshape(batch, 6, dim)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            mod[:, i : i + 1] for i in range(6)
        )

        h = _layer_norm(x, self.eps) * (1 + scale_msa) + shift_msa
        x = x + gate_msa * self.attn1(h.astype(x.dtype))

        x = x + self.attn2(x, context)  # 정규화 없이 들어간다

        h = _layer_norm(x, self.eps) * (1 + scale_mlp) + shift_mlp
        ff = self.ff(h.reshape(batch, height, width, dim)).reshape(
            batch, height * width, dim
        )
        return x + gate_mlp * ff


class PatchEmbed(nn.Module):
    """patch_size 1이면 1x1 conv = Linear. 키는 diffusers의 `patch_embed.proj`."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.in_channels, cfg.inner_dim)

    def __call__(self, latent):  # (B, H, W, C_in)
        batch, height, width, _ = latent.shape
        return self.proj(latent).reshape(batch, height * width, -1)


#: 양자화할 수 있는 비트. 0은 양자화하지 않음.
QUANT_BITS = (0, 4, 8)


def quantize_blocks(model: "SanaDiT", *, bits: int, group_size: int = 64) -> None:
    """`transformer_blocks` 안의 Linear만 양자화한다. **변환과 적재가 이 함수 하나를 지난다.**"""
    if bits not in QUANT_BITS:
        raise ValueError(f"bits는 {'/'.join(map(str, QUANT_BITS))} 중 하나다: {bits}")
    if bits:
        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda path, module: (
                isinstance(module, nn.Linear) and path.startswith("transformer_blocks.")
            ),
        )


def build_dit(meta: dict) -> "SanaDiT":
    """산출물 `config.json` → 빈 DiT. 양자화 산출물이면 그 구조로 먼저 바꿔 둔다."""
    model = SanaDiT(DiTConfig.from_dict(meta["transformer"]))
    quant = meta.get("quant") or {}
    if quant.get("bits"):
        quantize_blocks(
            model, bits=int(quant["bits"]), group_size=int(quant["group_size"])
        )
    return model


class SanaDiT(nn.Module):
    """`SanaTransformer2DModel`. **입출력이 NHWC다** — (B, H, W, 32) → (B, H, W, 32)."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        dim = cfg.inner_dim
        self.patch_embed = PatchEmbed(cfg)
        self.time_embed = TimeGuidanceEmbed(dim)
        self.caption_projection = CaptionProjection(cfg.caption_channels, dim)
        self.caption_norm = RMSNorm(dim, eps=1e-5)
        self.transformer_blocks = [SanaBlock(cfg) for _ in range(cfg.num_layers)]
        self.scale_shift_table = mx.zeros((2, dim))
        self.proj_out = nn.Linear(dim, cfg.out_channels)

    def encode_context(self, context) -> list:
        """조건부 (B, L, 2304) → 블록마다의 cross-attn `(K, V)`. **스텝마다 같으므로** 샘플러가
        렌더 한 번에 한 번 부른다(`scheduler.sample`). caption_projection·RMSNorm까지 여기서 한다."""
        dtype = self.proj_out.weight.dtype
        context = self.caption_norm(self.caption_projection(context.astype(dtype)))
        return [
            block.attn2.project_context(context) for block in self.transformer_blocks
        ]

    def __call__(
        self, latent, context, timestep, guidance, *, capture: list | None = None
    ):
        """`timestep`·`guidance`는 (B,)다. **guidance에는 이미 `guidance_embeds_scale`이
        곱해져 있어야 한다** — diffusers 파이프라인이 모델 밖에서 곱한다(`scheduler.py`).

        `context`는 조건부 (B, L, 2304)이거나 `encode_context`가 낸 블록별 `(K, V)` 목록이다.
        `capture`를 주면 블록마다 출력을 담는다. **검증 전용이다.**
        """
        batch, height, width, _ = latent.shape
        dtype = self.proj_out.weight.dtype
        x = self.patch_embed(latent.astype(dtype))
        modulation, embedded = self.time_embed(timestep, guidance, dtype)
        if not isinstance(context, list):
            context = self.encode_context(context)
        for block, kv in zip(self.transformer_blocks, context, strict=True):
            x = block(x, kv, modulation, height, width)
            if capture is not None:
                capture.append(x)
        shift, scale = mx.split(
            self.scale_shift_table[None] + embedded[:, None], 2, axis=1
        )
        x = _layer_norm(x, 1e-6) * (1 + scale) + shift
        return self.proj_out(x).reshape(batch, height, width, -1)
