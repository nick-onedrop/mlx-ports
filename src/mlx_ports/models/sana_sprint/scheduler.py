# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 SANA-Sprint Authors and The HuggingFace Team. All rights reserved.
# MLX adaptation and modifications maintained by Nick One-Drop. See NOTICE.
"""SANA-Sprint의 샘플링 루프(`SanaSprintPipeline.__call__` + `SCMScheduler`). **식을 한 줄씩 옮겼다.**

    x      = latents · σ_d                                  σ_d = sigma_data = 0.5
    g      = guidance · guidance_embeds_scale                (4.5 · 0.1)
    s, t   = timesteps[i], timesteps[i+1]                    2스텝이면 [π/2, 1.3, 0]
    τ      = sin s / (cos s + sin s)                         모델이 받는 timestep
    x_in   = x/σ_d · √(τ² + (1-τ)²)
    F      = DiT(x_in, cond, τ, g)
    v      = ((1-2τ)·x_in + (1-2τ+2τ²)·F) / √(τ² + (1-τ)²) · σ_d
    x0     = cos s · x - sin s · v                          trigflow
    x      = cos t · x0 + sin t · ε_i · σ_d                 **스텝마다 새 노이즈 ε_i**
    결과    = x0 / σ_d                                       → DC-AE에는 / scaling_factor

**노이즈가 셋이다** — 초기 latent 하나와 스텝마다 하나. 마지막 스텝은 `t = 0`이라
ε가 곱해져 사라지지만 diffusers는 그래도 뽑는다. `noises`로 셋 다 주입할 수 있게 둔 이유는
난수 생성기가 torch·MLX·Swift마다 달라서다 — 검증은 torch에서 뽑은 것을 넣어 diffusers와
latent를 맞추고, 배포(앱)는 MLX 난수를 쓴다. 같은 시드라도 서버와 픽셀이 같지는 않다는
뜻이고, 그건 버그가 아니다.

**timestep 목록.** diffusers는 2스텝일 때 `intermediate_timesteps=1.3`을 끼워 `[max, 1.3, 0]`,
그 밖에는 `linspace(max, 0, steps+1)`을 쓴다. 파이프라인은 2스텝이 아닐 때 intermediate를
주면 거부하는데, 여기서는 그 규칙을 목록 선택으로 옮겼다.
"""

from __future__ import annotations

import math

import mlx.core as mx

SIGMA_DATA = 0.5
MAX_TIMESTEPS = 1.57080
INTERMEDIATE_TIMESTEPS = 1.3


def timesteps(
    steps: int,
    max_timesteps: float = MAX_TIMESTEPS,
    intermediate: float = INTERMEDIATE_TIMESTEPS,
) -> list[float]:
    if steps < 1:
        raise ValueError(f"steps는 1 이상: {steps}")
    if steps == 2:
        values = [max_timesteps, intermediate, 0.0]
    else:
        values = [max_timesteps - max_timesteps * i / steps for i in range(steps + 1)]
    # diffusers는 float32 텐서로 들고 sin/cos를 fp32로 잰다. 같은 값을 쓰려고 반올림한다.
    return [float(mx.array(v, dtype=mx.float32).item()) for v in values]


def sample(
    dit,
    cond,
    latents,
    *,
    steps: int = 2,
    guidance: float = 4.5,
    noises=None,
    key=None,
    capture: list | None = None,
):
    """조건부 (B, L, 2304) + 초기 latent (B, H, W, 32) N(0,1) → **x0 / σ_d** (B, H, W, 32).

    `noises`: 스텝별 ε (B, H, W, 32)의 리스트. 없으면 `key`(또는 전역 난수)로 MLX에서 뽑는다.
    `capture`: 스텝마다 `(모델 입력, 모델 출력, x0)`를 담는다. 검증 전용.
    """
    ts = timesteps(steps)
    batch = latents.shape[0]
    x = latents.astype(mx.float32) * SIGMA_DATA
    g = mx.full((batch,), guidance * dit.cfg.guidance_embeds_scale, dtype=mx.float32)
    if noises is None:
        keys = mx.random.split(key, steps) if key is not None else [None] * steps
        noises = [mx.random.normal(x.shape, key=k) for k in keys]
    if len(noises) != steps:
        raise ValueError(f"noises는 스텝 수({steps})만큼: {len(noises)}")

    # cross-attn의 K/V는 조건부에만 의존한다 — 스텝마다 다시 계산하지 않는다.
    context = dit.encode_context(cond)
    x0 = x
    for index in range(steps):
        s, t = ts[index], ts[index + 1]
        tau = math.sin(s) / (math.cos(s) + math.sin(s))
        norm = math.sqrt(tau**2 + (1 - tau) ** 2)
        x_in = x / SIGMA_DATA * norm
        out = dit(x_in, context, mx.full((batch,), tau, dtype=mx.float32), g).astype(
            mx.float32
        )
        v = (
            ((1 - 2 * tau) * x_in + (1 - 2 * tau + 2 * tau**2) * out)
            / norm
            * SIGMA_DATA
        )
        x0 = math.cos(s) * x - math.sin(s) * v
        x = (
            math.cos(t) * x0
            + math.sin(t) * noises[index].astype(mx.float32) * SIGMA_DATA
        )
        mx.eval(x, x0)
        if capture is not None:
            capture.append((x_in, out, x0))
    return x0 / SIGMA_DATA
