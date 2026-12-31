# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 MIT, Tsinghua University, NVIDIA CORPORATION and The HuggingFace Team.
# MLX adaptation and modifications maintained by Nick One-Drop. See NOTICE.
"""DC-AE 디코더(`AutoencoderDC.decoder`)의 MLX 구현. **diffusers 0.40.0과 수치가 같아야 한다.**

    latent (B, 32, 32, 32)  NHWC. 넣기 전에 `/ scaling_factor`(0.41407)를 한다
        │  conv_in 3x3 (32 → 1024) + 채널 repeat shortcut
        ▼
    단 5  1024ch @  32²   EfficientViT x3
    단 4  1024ch @  64²   업샘플 → EfficientViT x3
    단 3   512ch @ 128²   업샘플 → EfficientViT x3
    단 2   512ch @ 256²   업샘플 → ResBlock x3
    단 1   256ch @ 512²   업샘플 → ResBlock x3
    단 0   128ch @1024²   업샘플 → ResBlock x3
        │  RMSNorm → ReLU → conv_out 3x3 (128 → 3)
        ▼
    RGB (B, 1024, 1024, 3), [-1, 1]  → 앱은 (x/2 + 0.5)를 [0, 1]로 자른다

`dit_mlx.py`와 같은 규율이다. **모듈 이름이 diffusers 키와 같고**(앞의 `decoder.`만 뗀다),
`convert.py`가 바꾸는 것은 conv 가중치의 모양뿐이다. 모든 연산이 mlx-swift에 있다.

옮기면서 조심한 자리 (전부 diffusers 소스에서 확인):

- **업샘플(`DCUpBlock2d`, interpolate)은 nearest 2배 → 3x3 conv에 shortcut을 더한다.**
  shortcut은 `repeat_interleave(채널)` → `pixel_shuffle(2)`다. repeat_interleave는 채널을
  **하나씩 연속으로** 복제한다(c0 c0 c1 c1 …) — `mx.repeat`와 같고 `mx.tile`이 아니다.
- **pixel_shuffle의 채널 순서는 (c, i, j)다.** `out[c, 2h+i, 2w+j] = in[4c + 2i + j, h, w]`.
  NHWC에서는 (…, C, 2, 2)로 펴서 i를 H 옆, j를 W 옆으로 옮긴다.
- **multi-scale 선형 attention의 묶음이 q·k·v 경계와 다르다.** torch는 `[q, k, v]`를 채널로
  잇고 5x5 depthwise + 1x1 grouped conv로 한 벌을 더 만든 뒤, **96채널씩** 묶어 각 묶음을
  32채널씩 (q, k, v)로 가른다. 그래서 첫 묶음의 "q, k, v"는 전부 원래 q에서 온다. 이상해
  보여도 torch가 그렇게 계산하고 가중치가 그 순서로 학습됐다 — **그대로 옮긴다.**
- **선형 attention은 fp32다**(높이·너비가 head_dim보다 크면 — 여기선 언제나). 분모 eps 1e-15.
- **정규화는 전부 채널 축 RMSNorm이고 weight와 bias가 둘 다 있다**(eps 1e-5).
- **EfficientViT의 FFN은 DiT의 GLUMBConv와 같은 구조에 RMSNorm과 잔차가 붙은 것이다**
  (expand 4, 1x1 → SiLU → depthwise 3x3 → GLU → 1x1 → RMSNorm → +x).

**고해상도 3x3 conv는 행으로 잘라 돈다**(`conv3x3`). MLX의 3x3 conv는 입력의 약 17배를
임시로 잡는다 — 1024²·128ch fp16 입력(256MB)에 4.3GB, 디코더 전체 피크 7.3GB(실측). 3x3은
국소 연산이라 위아래 1행씩 겹쳐 자르면 결과가 같다(계산 순서만 달라 반올림 수준으로만 다르다).
16GB 기기에서 트렁크·DiT와 같이 상주하려면 이게 필요하다. Swift도 같은 방식으로 자른다.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import mlx.core as mx
import mlx.nn as nn

from .dit_mlx import RMSNorm


@dataclass(frozen=True)
class DecoderConfig:
    """`vae/config.json`에서 디코더를 짓는 데 필요한 것만."""

    in_channels: int = 3
    latent_channels: int = 32
    attention_head_dim: int = 32
    decoder_block_types: tuple[str, ...] = (
        "ResBlock",
        "ResBlock",
        "ResBlock",
        "EfficientViTBlock",
        "EfficientViTBlock",
        "EfficientViTBlock",
    )
    decoder_block_out_channels: tuple[int, ...] = (128, 256, 512, 512, 1024, 1024)
    decoder_layers_per_block: tuple[int, ...] = (3, 3, 3, 3, 3, 3)
    decoder_qkv_multiscales: tuple[tuple[int, ...], ...] = (
        (),
        (),
        (),
        (5,),
        (5,),
        (5,),
    )
    decoder_norm_types: str = "rms_norm"
    decoder_act_fns: str = "silu"
    upsample_block_type: str = "interpolate"
    decoder_in_shortcut: bool = True
    decoder_conv_act_fn: str = "relu"
    scaling_factor: float = 0.41407

    @classmethod
    def from_dict(cls, payload: dict) -> "DecoderConfig":
        values = {}
        for f in fields(cls):
            if f.name not in payload:
                continue
            value = payload[f.name]
            if isinstance(value, list):
                value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
            values[f.name] = value
        cfg = cls(**values)
        # **지원하지 않는 변종은 짓기 전에 멈춘다.**
        if cfg.upsample_block_type != "interpolate":
            raise ValueError(f"upsample {cfg.upsample_block_type!r}는 지원하지 않는다")
        if cfg.decoder_norm_types != "rms_norm" or cfg.decoder_act_fns != "silu":
            raise ValueError("디코더는 rms_norm + silu 변종만 지원한다")
        if cfg.decoder_conv_act_fn != "relu" or not cfg.decoder_in_shortcut:
            raise ValueError("conv_act relu + in_shortcut 변종만 지원한다")
        if 0 in cfg.decoder_layers_per_block:
            raise ValueError("층 수 0인 단은 지원하지 않는다")
        return cfg

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def pixel_shuffle(x, factor: int = 2):
    """NHWC `F.pixel_shuffle`. (B, H, W, C·r²) → (B, H·r, W·r, C), 채널 순서 (c, i, j)."""
    batch, height, width, channels = x.shape
    out = channels // (factor * factor)
    x = x.reshape(batch, height, width, out, factor, factor)
    x = x.transpose(0, 1, 4, 2, 5, 3)  # (B, H, i, W, j, C)
    return x.reshape(batch, height * factor, width * factor, out)


#: 한 번에 conv에 넣을 입력 원소 수의 상한. 이보다 크면 행으로 자른다.
#: 2²⁵ 원소 = fp16 64MB 입력 조각. 실측(M2 Max, fp16 1024², 디코드만): 2²⁴ 736ms·피크 1.90GB,
#: **2²⁵ 698ms·3.09GB**, 2²⁶ 674ms·3.58GB, 자르지 않으면 633ms·6.73GB. 2²⁵는 행 자르기를
#: 처음 넣었을 때의 렌더 피크(2.96GB)와 같은 예산에서 가장 빠른 값이다.
CHUNK_ELEMENTS = 1 << 25


@mx.compile
def _bias_silu(x, bias):
    return nn.silu(x + bias)


@mx.compile
def norm_residual(h, weight, bias, x, eps: float = 1e-5):
    """`RMSNorm(h) + x`(weight·bias 있음)를 한 커널로. `dit_mlx.RMSNorm`과 같은 식이다."""
    return mx.fast.rms_norm(h, weight, eps) + bias + x


def conv3x3(conv, x, chunk_elements: int | None = None, *, silu: bool = False):
    """`conv(x)`와 같은 값(3x3, stride 1, padding 1). 입력이 크면 **행으로 잘라** 돈다.

    `silu=True`면 `silu(conv(x))`다 — bias와 SiLU를 조각마다 한 커널로 붙인다(조각을 다 이은
    뒤에 한 번 더 훑지 않는다). 상한은 호출할 때 `CHUNK_ELEMENTS`에서 읽는다(검증이 끄고 켜
    볼 수 있게).
    """
    chunk_elements = CHUNK_ELEMENTS if chunk_elements is None else chunk_elements
    batch, height, width, channels = x.shape
    rows = max(1, chunk_elements // (width * channels * batch))
    bias = conv.bias if "bias" in conv else None

    def finish(piece):
        if silu:
            return _bias_silu(piece, bias) if bias is not None else nn.silu(piece)
        return piece + bias if bias is not None else piece

    if rows >= height:
        return finish(mx.conv2d(x, conv.weight, padding=1))
    padded = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
    pieces = []
    for top in range(0, height, rows):
        bottom = min(top + rows, height)
        piece = finish(mx.conv2d(padded[:, top : bottom + 2], conv.weight, padding=0))
        # 조각마다 평가해야 임시 버퍼가 조각 하나 크기로 묶인다. 그래프에 쌓아 두면 MLX가
        # 여러 조각의 임시 버퍼를 동시에 잡을 수 있다.
        mx.eval(piece)
        pieces.append(piece)
    return mx.concatenate(pieces, axis=1)


def upsample_nearest(x, factor: int = 2):
    return mx.repeat(mx.repeat(x, factor, axis=1), factor, axis=2)


class ResBlock(nn.Module):
    """3x3 → SiLU → 3x3(bias 없음) → RMSNorm → +x."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm = RMSNorm(channels, eps=1e-5, bias=True)

    def __call__(self, x):
        h = conv3x3(self.conv2, conv3x3(self.conv1, x, silu=True))
        return norm_residual(h, self.norm.weight, self.norm.bias, x)


class MultiscaleProjection(nn.Module):
    """`SanaMultiscaleAttentionProjection`: 5x5 depthwise → 1x1 grouped(헤드 단위). bias 없음."""

    def __init__(self, inner: int, heads: int, kernel: int):
        super().__init__()
        channels = 3 * inner
        self.proj_in = nn.Conv2d(
            channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False
        )
        self.proj_out = nn.Conv2d(channels, channels, 1, groups=3 * heads, bias=False)

    def __call__(self, x):
        return self.proj_out(self.proj_in(x))


class MultiscaleLinearAttention(nn.Module):
    """`SanaMultiscaleLinearAttention` + `SanaMultiscaleAttnProcessor2_0`(선형 경로). 잔차 포함."""

    def __init__(self, channels: int, head_dim: int, kernels: tuple[int, ...]):
        super().__init__()
        heads = channels // head_dim
        inner = heads * head_dim
        self.head_dim = head_dim
        self.to_q = nn.Linear(channels, inner, bias=False)
        self.to_k = nn.Linear(channels, inner, bias=False)
        self.to_v = nn.Linear(channels, inner, bias=False)
        self.to_qkv_multiscale = [
            MultiscaleProjection(inner, heads, k) for k in kernels
        ]
        self.to_out = nn.Linear(inner * (1 + len(kernels)), channels, bias=False)
        self.norm_out = RMSNorm(channels, eps=1e-5, bias=True)

    def __call__(self, x):  # (B, H, W, C)
        batch, height, width, _ = x.shape
        dtype = x.dtype
        qkv = mx.concatenate([self.to_q(x), self.to_k(x), self.to_v(x)], axis=-1)
        qkv = mx.concatenate(
            [qkv] + [block(qkv) for block in self.to_qkv_multiscale], axis=-1
        )
        # torch: (B, 채널, H·W)를 3·head_dim 채널씩 묶는다 → 묶음마다 (q, k, v) 32채널씩.
        group = 3 * self.head_dim
        qkv = qkv.astype(mx.float32).reshape(batch, height * width, -1, group)
        qkv = qkv.transpose(0, 2, 1, 3)  # (B, G, N, 96)
        q = nn.relu(qkv[..., : self.head_dim])
        k = nn.relu(qkv[..., self.head_dim : 2 * self.head_dim])
        v = qkv[..., 2 * self.head_dim :]
        kv = k.transpose(0, 1, 3, 2) @ v  # (B, G, d, d)
        numerator = q @ kv  # (B, G, N, d)
        denominator = q @ mx.sum(k, axis=2)[..., None]  # (B, G, N, 1)
        out = (numerator / (denominator + 1e-15)).astype(dtype)
        out = out.transpose(0, 2, 1, 3).reshape(batch, height, width, -1)
        return norm_residual(
            self.to_out(out), self.norm_out.weight, self.norm_out.bias, x
        )


class GLUMBConvNorm(nn.Module):
    """DC-AE용 GLUMBConv: expand 4, 끝에 RMSNorm과 잔차. 1x1 conv는 Linear로 옮겼다."""

    def __init__(self, channels: int, expand: int = 4):
        super().__init__()
        hidden = channels * expand
        self.conv_inverted = nn.Linear(channels, hidden * 2)
        self.conv_depth = nn.Conv2d(
            hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2
        )
        self.conv_point = nn.Linear(hidden, channels, bias=False)
        self.norm = RMSNorm(channels, eps=1e-5, bias=True)

    def __call__(self, x):
        h = self.conv_depth(nn.silu(self.conv_inverted(x)))
        value, gate = mx.split(h, 2, axis=-1)
        return norm_residual(
            self.conv_point(value * nn.silu(gate)), self.norm.weight, self.norm.bias, x
        )


class EfficientViTBlock(nn.Module):
    def __init__(self, channels: int, head_dim: int, kernels: tuple[int, ...]):
        super().__init__()
        self.attn = MultiscaleLinearAttention(channels, head_dim, kernels)
        self.conv_out = GLUMBConvNorm(channels)

    def __call__(self, x):
        return self.conv_out(self.attn(x))


class UpBlock(nn.Module):
    """`DCUpBlock2d(interpolate=True, shortcut=True)`."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.repeats = out_channels * 4 // in_channels
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def __call__(self, x):
        shortcut = pixel_shuffle(mx.repeat(x, self.repeats, axis=-1))
        return conv3x3(self.conv, upsample_nearest(x)) + shortcut


class DCAEDecoder(nn.Module):
    """latent (B, h, w, 32) → RGB (B, 32h, 32w, 3), [-1, 1]. **`/ scaling_factor`는 부르는 쪽이 한다**
    (`decode`가 한다) — diffusers `vae.decode`도 그 나눗셈 뒤의 값을 받는다."""

    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.cfg = cfg
        channels = cfg.decoder_block_out_channels
        self.conv_in = nn.Conv2d(cfg.latent_channels, channels[-1], 3, padding=1)
        self.in_repeats = channels[-1] // cfg.latent_channels
        last = len(channels) - 1
        # `up_blocks[i]`가 단 i다(키가 diffusers와 같다). 도는 순서는 i가 큰 쪽부터다.
        self.up_blocks = []
        for i, (width, layers) in enumerate(
            zip(channels, cfg.decoder_layers_per_block, strict=True)
        ):
            stage = [UpBlock(channels[i + 1], width)] if i < last else []
            for _ in range(layers):
                if cfg.decoder_block_types[i] == "ResBlock":
                    stage.append(ResBlock(width))
                elif cfg.decoder_block_types[i] == "EfficientViTBlock":
                    stage.append(
                        EfficientViTBlock(
                            width,
                            cfg.attention_head_dim,
                            cfg.decoder_qkv_multiscales[i],
                        )
                    )
                else:
                    raise ValueError(f"모르는 블록 {cfg.decoder_block_types[i]!r}")
            self.up_blocks.append(stage)
        self.norm_out = RMSNorm(channels[0], eps=1e-5, bias=True)
        self.conv_out = nn.Conv2d(channels[0], cfg.in_channels, 3, padding=1)

    def __call__(self, z, *, capture: list | None = None):
        """`capture`를 주면 **블록마다** 출력을 담는다(단 5부터 도는 순서대로). 검증 전용."""
        x = self.conv_in(z) + mx.repeat(z, self.in_repeats, axis=-1)
        for stage in reversed(self.up_blocks):
            for block in stage:
                x = block(x)
                if capture is not None:
                    capture.append(x)
        return conv3x3(self.conv_out, nn.relu(self.norm_out(x)))

    def decode(self, latents):
        """샘플러의 출력(x0/σ_d) → RGB [-1, 1]. diffusers 파이프라인의 `vae.decode(latents / sf)`."""
        return self(latents.astype(self.conv_in.weight.dtype) / self.cfg.scaling_factor)


def to_uint8(image):
    """[-1, 1] → uint8. diffusers `image_processor.postprocess(output_type="np")` + `*255 반올림`.

    `viz_server`의 Renderer와 같은 반올림이라야 두 서버의 PNG를 나란히 놓을 수 있다.
    """
    image = mx.clip(image.astype(mx.float32) * 0.5 + 0.5, 0, 1)
    return mx.round(image * 255).astype(mx.uint8)
