"""Render measured numerical and benchmark reports into a compact Markdown comparison."""

import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.results / "evaluation.json").read_text())
    port = json.loads((args.results / "port_fp32.json").read_text())
    environment = result["environment"]
    lines = [
        "# SANA-Sprint evaluation v1",
        "",
        f"Device: {environment['cpu']}, {environment['unified_memory_bytes'] / 1024**3:.0f} GiB unified memory.",
        f"Runtime: Python {environment['python']}; MLX {environment['versions']['mlx']}; Transformers {environment['versions']['transformers']}.",
        "",
        "1024×1024, 2 steps, guidance 4.5, eager Gemma attention with softcapping. Ten fixed prompts × two shared noise sequences. Timing uses the first prompt after two warmups, ten runs.",
        "",
        "## Porting correctness",
        "",
        f"Detailed CPU reference verification passed: **{port['passed']}**. {len(port['comparisons'])} component comparisons.",
        f"Final image PSNR: **{port['measurements']['psnr']:.2f} dB**.",
        f"Full Gemma FP32 maximum relative output error across ten prompts: **{max(c['metrics']['relative_max'] for c in result['gemma_fp32_vs_upstream']):.3e}**.",
        f"Current-runtime FP32 diffusion image PSNR against saved upstream MPS FP32 references: **{min(c['image']['psnr_db'] for c in result['current_runtime_fp32_diffusion']):.2f}–{max(c['image']['psnr_db'] for c in result['current_runtime_fp32_diffusion']):.2f} dB**.",
        "",
        "The detailed component validator uses the recorded reference environment. The batch evaluation uses the isolated project runtime. Their exact versions and source/artifact hashes are retained in JSON.",
        "",
        "## Size and performance",
        "",
        "| Variant | Weights GB | Load s | Cold text+image s | Warm median s | Warm p95 s | MLX warm peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in result["variants"]:
        total = item["benchmark_seconds"]["total"]
        lines.append(
            f"| {item['name']} | {item['model_weight_bytes'] / 1e9:.3f} | {item['load_seconds']:.2f} | {item['cold_encode_seconds'] + item['cold_render_seconds']:.3f} | {total['median']:.3f} | {total['p95']:.3f} | {item['warm_peak_mlx_allocator_bytes'] / 1024**3:.3f} |"
        )
    lines += [
        "",
        "Weights exclude tokenizer/config files. Load is separate from generation and can depend on OS disk cache. Cold means first model/graph invocation; warm peak is total MLX allocator memory, not process RSS or whole-system memory.",
        "",
        "### Warm stage medians",
        "",
        "| Variant | Text ms | Denoising ms | Decoding ms |",
        "|---|---:|---:|---:|",
    ]
    for item in result["variants"]:
        stage = item["benchmark_seconds"]
        lines.append(
            f"| {item['name']} | {stage['text_encoding']['median'] * 1000:.1f} | {stage['denoising']['median'] * 1000:.1f} | {stage['decoding']['median'] * 1000:.1f} |"
        )
    lines += [
        "",
        "## Quantization divergence",
        "",
        "| Variant | Image PSNR vs upstream FP32 mean/min dB | Image PSNR vs MLX FP16 mean/min dB | Extra Gemma change vs DiT q4 + Gemma BF16 mean/min dB | Conditioning cosine vs MLX BF16 mean/min |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in result["variants"]:

        def stat(key, item=item):
            values = [c[key]["psnr_db"] for c in item["cases"] if c[key] is not None]
            return f"{mean(values):.2f} / {min(values):.2f}" if values else "—"

        cosine = [c["vs_mlx_bf16"]["cosine"] for c in item["conditioning"]]
        extra = (
            stat("image_vs_dit_q4_gemma_bf16")
            if item["name"] in ("dit-q4-gemma-q8", "dit-q4-gemma-q4")
            else "—"
        )
        lines.append(
            f"| {item['name']} | {stat('image_vs_upstream')} | {stat('image_vs_mlx_fp16') if item['name'] != 'fp16-gemma-bf16' else '—'} | {extra} | {mean(cosine):.6f} / {min(cosine):.6f} |"
        )
    lines += [
        "",
        "PSNR and cosine describe divergence, not semantic adherence or perceptual preference. Pixel changes can reflect a different composition rather than a damaged image. No CLIP/LPIPS scoring weights were downloaded. The external `evaluation-v1/comparison.html` gallery contains all 100 reference/variant images for qualitative review.",
        "",
        "The complete raw results include conditioning, latent, isolated decoder, end-to-end decoded outputs, artifact identities, and per-run timings.",
    ]
    upstream = args.results / "upstream_benchmark.json"
    if upstream.is_file():
        benchmark = json.loads(upstream.read_text())
        warm = benchmark["warm_seconds"]["total"]
        lines += [
            "",
            "## Upstream performance reference",
            "",
            f"Standard PyTorch/Diffusers BF16 ({benchmark['device']}, Gemma {benchmark['gemma_attention']}): warm total median **{warm['median']:.3f}s**, p95 **{warm['p95']:.3f}s**; cold **{benchmark['cold_seconds']['total']:.3f}s**. The upstream pipeline retains its full VAE, unlike the decoder-only MLX runtime. Torch MPS peak memory is not instrumented.",
        ]
    (args.results / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
