# SANA-Sprint evaluation v1

Device: Apple M4 Pro, 48 GiB unified memory.
Runtime: Python 3.12.11; MLX 0.32.5; Transformers 5.24.1.

1024×1024, 2 steps, guidance 4.5, eager Gemma attention with softcapping. Ten fixed prompts × two shared noise sequences. Timing uses the first prompt after two warmups, ten runs.

## Porting correctness

Detailed CPU reference verification passed: **True**. 53 component comparisons.
Final image PSNR: **85.23 dB**.
Full Gemma FP32 maximum relative output error across ten prompts: **1.727e-06**.
Current-runtime FP32 diffusion image PSNR against saved upstream MPS FP32 references: **80.10–80.39 dB**.

The detailed component validator uses the recorded reference environment. The batch evaluation uses the isolated project runtime. Their exact versions and source/artifact hashes are retained in JSON.

## Size and performance

| Variant | Weights GB | Load s | Cold text+image s | Warm median s | Warm p95 s | MLX warm peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| fp16-gemma-bf16 | 6.734 | 101.81 | 2.102 | 1.521 | 1.537 | 9.147 |
| dit-q4-gemma-bf16 | 5.906 | 97.36 | 1.791 | 1.573 | 1.596 | 8.383 |
| dit-q4-gemma-q8 | 3.456 | 58.63 | 1.643 | 1.553 | 1.602 | 6.102 |
| dit-q4-gemma-q4 | 2.149 | 43.83 | 1.587 | 1.530 | 1.562 | 4.885 |

Weights exclude tokenizer/config files. Load is separate from generation and can depend on OS disk cache. Cold means first model/graph invocation; warm peak is total MLX allocator memory, not process RSS or whole-system memory.

### Warm stage medians

| Variant | Text ms | Denoising ms | Decoding ms |
|---|---:|---:|---:|
| fp16-gemma-bf16 | 354.1 | 355.1 | 813.4 |
| dit-q4-gemma-bf16 | 358.2 | 381.9 | 834.8 |
| dit-q4-gemma-q8 | 358.1 | 378.0 | 811.7 |
| dit-q4-gemma-q4 | 350.3 | 374.9 | 800.6 |

## Quantization divergence

| Variant | Image PSNR vs upstream FP32 mean/min dB | Image PSNR vs MLX FP16 mean/min dB | Extra Gemma change vs DiT q4 + Gemma BF16 mean/min dB | Conditioning cosine vs MLX BF16 mean/min |
|---|---:|---:|---:|---:|
| fp16-gemma-bf16 | 32.12 / 23.53 | — | — | 1.000000 / 1.000000 |
| dit-q4-gemma-bf16 | 17.81 / 11.78 | 17.81 / 11.79 | — | 1.000000 / 1.000000 |
| dit-q4-gemma-q8 | 17.82 / 12.00 | 17.82 / 12.01 | 29.43 / 18.61 | 0.999817 / 0.999796 |
| dit-q4-gemma-q4 | 16.10 / 12.38 | 16.14 / 12.38 | 17.68 / 12.97 | 0.983023 / 0.979718 |

PSNR and cosine describe divergence, not semantic adherence or perceptual preference. Pixel changes can reflect a different composition rather than a damaged image. No CLIP/LPIPS scoring weights were downloaded. The external `evaluation-v1/comparison.html` gallery contains all 100 reference/variant images for qualitative review.

The complete raw results include conditioning, latent, isolated decoder, end-to-end decoded outputs, artifact identities, and per-run timings.

## Upstream performance reference

Standard PyTorch/Diffusers BF16 (mps, Gemma eager): warm total median **2.411s**, p95 **2.417s**; cold **4.045s**. The upstream pipeline retains its full VAE, unlike the decoder-only MLX runtime. Torch MPS peak memory is not instrumented.
