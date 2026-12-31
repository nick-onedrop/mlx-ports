"""Local conditioning-to-image renderer; model math is inherited from Floyd."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from .dcae_mlx import DCAEDecoder, DecoderConfig, to_uint8
from .dit_mlx import build_dit
from .scheduler import INTERMEDIATE_TIMESTEPS, MAX_TIMESTEPS, SIGMA_DATA, sample
from .weights import check_keys


def load_weights(model, weights):
    check_keys(model, weights)
    model.update(tree_unflatten(list(weights.items())))
    model.eval()
    mx.eval(model.parameters())
    return model


class SanaRenderer:
    def __init__(self, directory: str | Path):
        directory = Path(directory).expanduser()
        self.meta = json.loads((directory / "config.json").read_text())
        scheduler = self.meta["scheduler"]
        supported = {
            "sigma_data": SIGMA_DATA,
            "max_timesteps": MAX_TIMESTEPS,
            "intermediate_timesteps": INTERMEDIATE_TIMESTEPS,
            "prediction_type": "trigflow",
        }
        if any(scheduler.get(k) != v for k, v in supported.items()):
            raise ValueError(
                "Scheduler settings differ from the supported SANA-Sprint configuration"
            )
        self.dit = load_weights(
            build_dit(self.meta), mx.load(str(directory / "transformer.safetensors"))
        )
        self.decoder = load_weights(
            DCAEDecoder(DecoderConfig.from_dict(self.meta["vae"])),
            mx.load(str(directory / "decoder.safetensors")),
        )
        self.dtype = self.dit.proj_out.weight.dtype

    def render(
        self,
        cond,
        seed: int = 42,
        *,
        width: int = 1024,
        height: int = 1024,
        steps: int = 2,
        guidance: float = 4.5,
        noise=None,
    ) -> np.ndarray:
        for name, size in (("width", width), ("height", height)):
            if not isinstance(size, int) or size <= 0 or size % 32:
                raise ValueError(f"{name} must be a positive multiple of 32")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        cond = mx.array(cond).astype(self.dtype)
        if cond.ndim == 2:
            cond = cond[None]
        if (
            cond.ndim != 3
            or cond.shape[0] != 1
            or cond.shape[1] == 0
            or cond.shape[2] != self.dit.cfg.caption_channels
        ):
            raise ValueError(
                "conditioning must have shape (1, token_count, caption_channels)"
            )
        shape = (1, height // 32, width // 32, self.dit.cfg.in_channels)
        start_key, step_key = mx.random.split(mx.random.key(int(seed)))
        if noise is None:
            latent = mx.random.normal(shape, key=start_key)
            noises = None
        else:
            latent, noises = noise
            if (
                tuple(latent.shape) != shape
                or len(noises) != steps
                or any(tuple(n.shape) != shape for n in noises)
            ):
                raise ValueError(
                    "Injected noise must match latent shape and step count"
                )
        latents = sample(
            self.dit,
            cond,
            latent,
            steps=steps,
            guidance=guidance,
            key=step_key,
            noises=noises,
        )
        pixels = to_uint8(self.decoder.decode(latents))
        mx.eval(pixels)
        return np.array(pixels[0])
