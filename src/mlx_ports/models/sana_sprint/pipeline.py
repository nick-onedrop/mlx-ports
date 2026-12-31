"""Initial local text-to-image pipeline; no implicit model downloads."""

from __future__ import annotations

from PIL import Image

from .renderer import SanaRenderer
from .text_encoder import GemmaEncoder


class SanaPipeline:
    def __init__(
        self, model_directory, *, text_encoder_directory, attention_impl="eager"
    ):
        self.renderer = SanaRenderer(model_directory)
        self.text_encoder = GemmaEncoder(
            text_encoder_directory, attention_impl=attention_impl
        )

    def generate(
        self,
        prompt,
        *,
        width=1024,
        height=1024,
        num_inference_steps=2,
        guidance_scale=4.5,
        seed=42,
    ):
        cond = self.text_encoder.encode(prompt)
        pixels = self.renderer.render(
            cond,
            seed,
            width=width,
            height=height,
            steps=num_inference_steps,
            guidance=guidance_scale,
        )
        return Image.fromarray(pixels)
