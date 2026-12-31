"""Convert locally, compare extraction with Floyd, and generate a full-vocabulary T2I smoke image."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_ports.models.sana_sprint.convert import main as convert
from mlx_ports.models.sana_sprint.renderer import SanaRenderer
from mlx_ports.models.sana_sprint.text_encoder import GemmaEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--floyd", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    artifact = root / "mlx-fp16-dit-q4"
    if not (artifact / "config.json").is_file():
        print("Converting DiT q4 + DC-AE FP16 on CPU", flush=True)
        convert(
            [
                "--source",
                str(root / "upstream"),
                "--output",
                str(artifact),
                "--bits",
                "4",
            ]
        )
    mx.set_default_device(mx.gpu)
    cond = np.random.default_rng(7).normal(size=(1, 96, 2304)).astype(np.float32)
    # Import only the original model renderer; disable bytecode to keep Floyd untouched.
    spec = importlib.util.spec_from_file_location(
        "_floyd_sana_renderer", args.floyd / "sana_mac/renderer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = module.SanaRenderer(artifact)
    print("Rendering original Floyd conditioning baseline", flush=True)
    reference = old.render(cond, seed=42)
    del old
    gc.collect()
    mx.clear_cache()
    renderer = SanaRenderer(artifact)
    print(
        "Rendering extracted implementation with identical conditioning and seed",
        flush=True,
    )
    extracted = renderer.render(cond, seed=42)
    delta = np.abs(reference.astype(np.int16) - extracted.astype(np.int16))
    if delta.max() != 0:
        raise AssertionError(
            f"Extraction differs from Floyd: max pixel difference {delta.max()}"
        )
    print("Loading complete-vocabulary Gemma BF16", flush=True)
    encoder = GemmaEncoder(root / "upstream", attention_impl="eager")
    prompt = "A quiet seaside town at sunset, warm light, detailed architecture"
    print("Encoding prompt and generating 1024x1024 image", flush=True)
    started = time.perf_counter()
    conditioning = encoder.encode(prompt)
    pixels = renderer.render(conditioning, seed=42)
    elapsed = time.perf_counter() - started
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    Image.fromarray(pixels).save(output / "smoke-full-vocab.png")
    report = {
        "extraction_max_pixel_difference": int(delta.max()),
        "text_encoder_vocabulary_size": encoder.model.cfg.vocab_size,
        "tokenizer_vocabulary_size": len(encoder.tokenizer),
        "text_encoder_dtype": "bfloat16",
        "text_encoder_attention": "eager",
        "dit_bits": 4,
        "decoder_dtype": "float16",
        "conditioning_shape": list(conditioning.shape),
        "image_shape": list(pixels.shape),
        "prompt": prompt,
        "seed": 42,
        "steps": 2,
        "guidance": 4.5,
        "cold_prompt_to_image_seconds": elapsed,
        "note": "Single smoke run, not a performance benchmark or upstream quality validation.",
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
