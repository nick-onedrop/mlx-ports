"""Benchmark the original BF16 Diffusers pipeline offline in its PyTorch environment."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from diffusers import SanaSprintPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.recipe.read_text())
    prompt = json.loads(Path(cfg["prompts"]).read_text())[0]["prompt"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    started = time.perf_counter()
    pipe = SanaSprintPipeline.from_pretrained(
        str(args.root / "upstream"), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    sync()
    load_seconds = time.perf_counter() - started
    stages = {}

    def wrap(obj, attribute, name):
        original = getattr(obj, attribute)

        def measured(*a, **kw):
            sync()
            start = time.perf_counter()
            result = original(*a, **kw)
            sync()
            stages[name] = stages.get(name, 0.0) + time.perf_counter() - start
            return result

        setattr(obj, attribute, measured)

    wrap(pipe, "encode_prompt", "text_encoding")
    wrap(pipe.transformer, "forward", "denoising")
    wrap(pipe.vae, "decode", "decoding")

    def run():
        stages.clear()
        sync()
        start = time.perf_counter()
        with torch.no_grad():
            pipe(
                prompt,
                height=cfg["resolution"],
                width=cfg["resolution"],
                num_inference_steps=cfg["steps"],
                guidance_scale=cfg["guidance"],
                use_resolution_binning=False,
                generator=torch.Generator("cpu").manual_seed(42),
                output_type="np",
            )
        sync()
        return {**stages, "total": time.perf_counter() - start}

    print("Upstream BF16 cold run", flush=True)
    cold = run()
    for _ in range(cfg["warmups"]):
        run()
    runs = []
    for i in range(cfg["benchmark_runs"]):
        runs.append(run())
        print(f"Upstream benchmark {i + 1}/{cfg['benchmark_runs']}", flush=True)
    summary = {
        key: {
            "mean": float(np.mean([r[key] for r in runs])),
            "median": float(np.median([r[key] for r in runs])),
            "p95": float(np.percentile([r[key] for r in runs], 95)),
        }
        for key in runs[0]
    }
    report = {
        "device": device,
        "dtype": "bfloat16",
        "gemma_attention": pipe.text_encoder.config._attn_implementation,
        "versions": {p: version(p) for p in ["torch", "diffusers", "transformers"]},
        "load_seconds": load_seconds,
        "cold_seconds": cold,
        "warm_seconds": summary,
        "raw_runs": runs,
        "peak_memory": None,
        "note": "Standard upstream pipeline retains the full VAE including encoder. Torch MPS peak memory is not instrumented; MLX allocator peaks are not a comparable whole-system metric. Stage decoding excludes image postprocessing; total includes it.",
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
