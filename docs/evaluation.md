# SANA-Sprint evaluation protocol

The recipe is `recipes/sana_sprint/evaluation_v1.json`. Large results remain under `<external-root>/evaluation-v1/`; small reports and logs are written to `benchmarks/results/sana_sprint/evaluation-v1/`.

1. Convert the existing original checkpoint to unquantized MLX FP32 and FP16.
2. Run Floyd's detailed block-isolation, DiT forward, upstream sampler, DC-AE isolation, and final-image validation on the FP32 model. This inherited validator compares CPU PyTorch FP32 with MLX; the validation environment's versions are recorded separately from the runtime.
3. Generate full-vocabulary PyTorch Gemma FP32 and BF16 reference conditionings for ten fixed prompts. Create 20 FP32 upstream diffusion references at 1024x1024 with two steps and guidance 4.5, using the same saved initial and per-step noise. The reference diffusion backend (MPS if available, CPU otherwise) is recorded explicitly.
4. Numerically compare full-checkpoint Gemma MLX FP32 with its PyTorch FP32 conditioning outputs.
5. Compare unquantized MLX FP16 + Gemma BF16, DiT q4 + Gemma BF16, DiT q4 + Gemma q8/e8, and DiT q4 + Gemma q4/e4. All quantized variants use affine quantization, group size 64, and CPU conversion. Gemma retains all 256000 vocabulary entries.
6. Record conditioning, final latent, isolated decoder with identical upstream latent, decoded output, and final uint8 image errors. Pixel PSNR and embedding cosine measure divergence; neither proves prompt adherence or perceptual quality. The HTML image comparison gallery enables qualitative review without fetching a scoring model.
7. Record load duration, first prompt/image times, MLX allocator peak memory, and stage timings after two warmups over ten runs. Report mean, median, p95, and raw runs. First-run is process/graph cold, not an OS disk-cache-cold guarantee. No downloads are included in latency. Memory numbers are MLX allocator memory, not whole-system footprint. Denoising and decoding are evaluated and synchronized explicitly.

Run only with an approved external output location and Metal access:

```bash
.venv/bin/python scripts/sana_sprint/run_evaluation.py \
  --root /path/to/sana-sprint-0.6b \
  --reference-python /path/to/environment/with/torch/and/diffusers/bin/python
```

The runtime environment remains independent of PyTorch. The reference environment is used in separate subprocesses, offline, without modifying Floyd source.

## Completed run

The completed M4 Pro 48 GiB results are in `benchmarks/results/sana_sprint/evaluation-v1/summary.md`. The upstream BF16 pipeline was benchmarked separately after MLX evaluation, with synchronized stage timing. It retains the full VAE and uses different runtime precision, so the comparison describes the two actual pipelines rather than identical kernels.

Numerical fixtures and converted weights are reused only with an explicit `--reuse-validated` flag. Cached current-runtime numerical results require matching source hashes, library versions, recipe hash, and prompt hash. The evaluation step was restarted once to ensure benchmark closures release the previous model before the next variant's memory measurements. Final reports come from the corrected completed run.

For qualitative review, `plot_quality.py` creates four Matplotlib comparison panels from the 100 unmodified PNG outputs, and `qualitative_review.md` records observations and limits. PSNR values use a finite 99 dB marker for identical images.
