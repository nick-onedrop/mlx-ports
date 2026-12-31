"""Compare MLX precision variants using shared upstream noise and measure synchronized stage latency."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_ports.models.sana_sprint.dcae_mlx import to_uint8
from mlx_ports.models.sana_sprint.renderer import SanaRenderer
from mlx_ports.models.sana_sprint.scheduler import sample
from mlx_ports.models.sana_sprint.text_encoder import GemmaEncoder


def metrics(reference, actual):
    a = np.asarray(reference, dtype=np.float64).ravel()
    b = np.asarray(actual, dtype=np.float64).ravel()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite outputs or incompatible reference shape")
    d = np.abs(a - b)
    return {
        "mae": float(d.mean()),
        "max_abs": float(d.max()),
        "relative_max": float(d.max() / max(np.abs(a).max(), 1e-12)),
        "cosine": float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)),
    }


def image_metrics(a, b):
    result = metrics(a, b)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    result["psnr_db"] = float(10 * np.log10(255**2 / mse)) if mse else 99.0
    return result


def timed(fn):
    mx.synchronize()
    t = time.perf_counter()
    out = fn()
    mx.synchronize()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--reuse-numerical", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.recipe.read_text())
    prompts = json.loads(Path(cfg["prompts"]).read_text())
    a.results.mkdir(parents=True, exist_ok=True)
    base = a.root / "evaluation-v1"
    ref = base / "reference"
    mx.set_default_device(mx.gpu)
    environment = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "versions": {x: version(x) for x in ["mlx", "numpy", "transformers"]},
        "cpu": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "unified_memory_bytes": int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        ),
        "metal": mx.metal.device_info(),
        "runtime_source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("src").rglob("*.py")
        },
        "recipe_sha256": hashlib.sha256(a.recipe.read_bytes()).hexdigest(),
        "prompts_sha256": hashlib.sha256(Path(cfg["prompts"]).read_bytes()).hexdigest(),
    }
    results = {
        "environment": environment,
        "recipe": cfg,
        "variants": [],
        "quality_note": "PSNR/pixel errors quantify divergence, not prompt adherence or perceptual superiority. No external scoring model downloaded.",
    }
    if a.reuse_numerical:
        cached = json.loads((a.results / "numerical_current.json").read_text())
        for field in (
            "versions",
            "runtime_source_sha256",
            "recipe_sha256",
            "prompts_sha256",
        ):
            if cached["environment"][field] != environment[field]:
                raise ValueError(f"Cached numerical result identity differs: {field}")
        full_gemma = cached["gemma_fp32_vs_upstream"]
        fp32_checks = cached["current_runtime_fp32_diffusion"]
        results["gemma_fp32_vs_upstream"] = full_gemma
        results["current_runtime_fp32_diffusion"] = fp32_checks
    else:
        print("Full Gemma FP32 numerical comparison", flush=True)
        encoder = GemmaEncoder(a.root / "upstream", dtype="float32")
        full_gemma = []
        for item in prompts:
            cond = encoder.encode(item["prompt"])
            full_gemma.append(
                {
                    "id": item["id"],
                    "metrics": metrics(
                        np.load(ref / f"cond-fp32-{item['id']}.npy"), np.array(cond)
                    ),
                }
            )
        results["gemma_fp32_vs_upstream"] = full_gemma
        del encoder, cond
        gc.collect()
        mx.clear_cache()
        print("Current-runtime FP32 diffusion comparison", flush=True)
        renderer = SanaRenderer(a.root / "mlx-fp32")
        fp32_checks = []
        for seed in cfg["seeds"]:
            fixture = np.load(ref / f"case-0-{seed}.npz")
            cond = mx.array(np.load(ref / "cond-fp32-0.npy"))
            latent = sample(
                renderer.dit,
                cond,
                mx.array(fixture["start"]),
                steps=cfg["steps"],
                guidance=cfg["guidance"],
                noises=[mx.array(n) for n in fixture["noises"]],
            )
            decoded = renderer.decoder.decode(latent)
            pixels = to_uint8(decoded)
            mx.eval(pixels)
            fp32_checks.append(
                {
                    "seed": seed,
                    "latent": metrics(fixture["latent"], np.array(latent)),
                    "decoded": metrics(fixture["decoded"], np.array(decoded)),
                    "image": image_metrics(
                        np.array(Image.open(ref / f"image-0-{seed}.png")),
                        np.array(pixels[0]),
                    ),
                }
            )
            fixture.close()
        results["current_runtime_fp32_diffusion"] = fp32_checks
        for block in renderer.dit.transformer_blocks:
            object.__getattribute__(block, "_compiled").clear()
        del block, renderer, cond, latent, decoded, pixels
        gc.collect()
        mx.clear_cache()
        (a.results / "numerical_current.json").write_text(
            json.dumps(
                {
                    "gemma_fp32_vs_upstream": full_gemma,
                    "current_runtime_fp32_diffusion": fp32_checks,
                    "environment": environment,
                },
                indent=2,
            )
            + "\n"
        )
    for variant in cfg["variants"]:
        name = variant["name"]
        outdir = base / name
        outdir.mkdir(exist_ok=True)
        print(f"Evaluating {name}", flush=True)
        t = time.perf_counter()
        renderer = SanaRenderer(a.root / variant["dit"])
        encoder = GemmaEncoder(a.root / variant["gemma"])
        mx.synchronize()
        load_seconds = time.perf_counter() - t
        mx.clear_cache()
        mx.reset_peak_memory()
        conditioning, cold_encode = timed(
            lambda encoder=encoder: encoder.encode(prompts[0]["prompt"])
        )
        _cold_image, cold_render = timed(
            lambda renderer=renderer, conditioning=conditioning: renderer.render(
                conditioning,
                seed=cfg["seeds"][0],
                width=cfg["resolution"],
                height=cfg["resolution"],
                steps=cfg["steps"],
                guidance=cfg["guidance"],
            )
        )
        cold_peak = mx.get_peak_memory()

        # Real prompt-to-image timing, stage-separated, with explicit evaluation/synchronization.
        def bench_once(renderer=renderer, encoder=encoder):
            t = time.perf_counter()
            c, enc = timed(lambda: encoder.encode(prompts[0]["prompt"]))
            keys = mx.random.split(mx.random.key(42))
            noise = mx.random.normal(
                (1, cfg["resolution"] // 32, cfg["resolution"] // 32, 32), key=keys[0]
            )

            def denoise():
                sampled_latent = sample(
                    renderer.dit,
                    c.astype(renderer.dtype),
                    noise,
                    steps=cfg["steps"],
                    guidance=cfg["guidance"],
                    key=keys[1],
                )
                mx.eval(sampled_latent)
                return sampled_latent

            latent, den = timed(denoise)

            def decode():
                pixels = to_uint8(renderer.decoder.decode(latent))
                mx.eval(pixels)
                return np.array(pixels[0])

            _, dec = timed(decode)
            return {
                "text_encoding": enc,
                "denoising": den,
                "decoding": dec,
                "total": time.perf_counter() - t,
            }

        for _ in range(cfg["warmups"]):
            bench_once()
        mx.clear_cache()
        mx.reset_peak_memory()
        runs = [bench_once() for _ in range(cfg["benchmark_runs"])]
        stats = {
            key: {
                "mean": float(np.mean([r[key] for r in runs])),
                "median": float(np.median([r[key] for r in runs])),
                "p95": float(np.percentile([r[key] for r in runs], 95)),
            }
            for key in runs[0]
        }
        warm_peak = mx.get_peak_memory()
        cases = []
        condition_metrics = []
        for item in prompts:
            cond = encoder.encode(item["prompt"])
            cond_np = np.array(cond.astype(mx.float32))
            np.save(outdir / f"cond-{item['id']}.npy", cond_np)
            condition_metrics.append(
                {
                    "id": item["id"],
                    "vs_torch_fp32": metrics(
                        np.load(ref / f"cond-fp32-{item['id']}.npy"), cond_np
                    ),
                    "vs_torch_bf16": metrics(
                        np.load(ref / f"cond-bf16-{item['id']}.npy"), cond_np
                    ),
                    "vs_mlx_bf16": metrics(
                        np.load(base / "fp16-gemma-bf16" / f"cond-{item['id']}.npy"),
                        cond_np,
                    ),
                }
            )
            for seed in cfg["seeds"]:
                fixture = np.load(ref / f"case-{item['id']}-{seed}.npz")
                start = mx.array(fixture["start"])
                noises = [mx.array(n) for n in fixture["noises"]]
                capture = []
                latent = sample(
                    renderer.dit,
                    cond.astype(renderer.dtype),
                    start,
                    steps=cfg["steps"],
                    guidance=cfg["guidance"],
                    noises=noises,
                    capture=capture,
                )
                decoded = renderer.decoder.decode(latent)
                pixels = to_uint8(decoded)
                mx.eval(pixels)
                image = np.array(pixels[0])
                Image.fromarray(image).save(outdir / f"image-{item['id']}-{seed}.png")
                reference_image = np.array(
                    Image.open(ref / f"image-{item['id']}-{seed}.png")
                )
                baseline = np.array(
                    Image.open(
                        base / "fp16-gemma-bf16" / f"image-{item['id']}-{seed}.png"
                    )
                )
                current = (
                    np.array(
                        Image.open(
                            base
                            / "dit-q4-gemma-bf16"
                            / f"image-{item['id']}-{seed}.png"
                        )
                    )
                    if name in ("dit-q4-gemma-q8", "dit-q4-gemma-q4")
                    else image
                )
                # Decoder isolated with identical upstream latent, plus complete generated path.
                same_decode = renderer.decoder.decode(mx.array(fixture["latent"]))
                mx.eval(same_decode)
                cases.append(
                    {
                        "id": item["id"],
                        "seed": seed,
                        "latent_vs_upstream": metrics(
                            fixture["latent"], np.array(latent)
                        ),
                        "decoder_same_latent": metrics(
                            fixture["decoded"], np.array(same_decode.astype(mx.float32))
                        ),
                        "decoded_end_to_end": metrics(
                            fixture["decoded"], np.array(decoded.astype(mx.float32))
                        ),
                        "image_vs_upstream": image_metrics(reference_image, image),
                        "image_vs_mlx_fp16": image_metrics(baseline, image),
                        "image_vs_dit_q4_gemma_bf16": image_metrics(current, image)
                        if name != "fp16-gemma-bf16"
                        else None,
                    }
                )
                print(f"  quality {item['id']} seed {seed}", flush=True)
                fixture.close()
        dit_bytes = sum(
            p.stat().st_size for p in (a.root / variant["dit"]).glob("*.safetensors")
        )
        gemma_dir = a.root / variant["gemma"]
        gemma_bytes = sum(
            p.stat().st_size
            for p in (
                gemma_dir / "text_encoder"
                if variant["gemma"] == "upstream"
                else gemma_dir
            ).glob("*.safetensors")
        )
        artifact_metadata = {
            "dit": json.loads(
                (a.root / variant["dit"] / "conversion_config.json").read_text()
            ),
            "gemma": json.loads((gemma_dir / "gemma.json").read_text())
            if (gemma_dir / "gemma.json").is_file()
            else {
                "source": json.loads((a.root / "upstream_manifest.json").read_text()),
                "dtype": "bfloat16",
            },
        }
        result = {
            "name": name,
            "artifact_metadata": artifact_metadata,
            "model_weight_bytes": dit_bytes + gemma_bytes,
            "dit_decoder_bytes": dit_bytes,
            "gemma_bytes": gemma_bytes,
            "load_seconds": load_seconds,
            "cold_encode_seconds": cold_encode,
            "cold_render_seconds": cold_render,
            "cold_peak_mlx_allocator_bytes": cold_peak,
            "warm_peak_mlx_allocator_bytes": warm_peak,
            "benchmark_prompt_id": prompts[0]["id"],
            "benchmark_seconds": stats,
            "benchmark_raw": runs,
            "conditioning": condition_metrics,
            "cases": cases,
        }
        results["variants"].append(result)
        (a.results / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
        for block in renderer.dit.transformer_blocks:
            object.__getattribute__(block, "_compiled").clear()
        del block, bench_once
        del (
            renderer,
            encoder,
            conditioning,
            cond,
            latent,
            decoded,
            same_decode,
            pixels,
            capture,
            start,
            noises,
        )
        gc.collect()
        mx.clear_cache()
    # Local HTML gallery references images on the external volume, avoiding image duplication.
    lines = [
        '<!doctype html><meta charset="utf-8"><title>SANA comparison</title>',
        "<h1>SANA-Sprint precision comparison</h1>",
    ]
    import html

    for item in prompts:
        for seed in cfg["seeds"]:
            lines.append(
                f"<h2>{html.escape(item['prompt'])} — seed {seed}</h2><div style='display:flex;gap:8px'>"
            )
            for name in ["reference"] + [v["name"] for v in cfg["variants"]]:
                lines.append(
                    f"<figure style='margin:0'><img width='230' src='{name}/image-{item['id']}-{seed}.png'><figcaption>{name}</figcaption></figure>"
                )
            lines.append("</div>")
    (base / "comparison.html").write_text("\n".join(lines))
    print("Evaluation complete", flush=True)


if __name__ == "__main__":
    main()
