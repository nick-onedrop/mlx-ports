# Qualitative review

Reviewed all 20 prompt/seed rows across the upstream reference and four MLX variants in four comparison panels (100 generated images). Panels display downsampled images for layout review; full-resolution PNGs remain in the external HTML gallery. This is a qualitative review, not a perceptual-score or prompt-adherence benchmark.

- Unquantized DiT FP16 with Gemma BF16 remains visually close to upstream FP32 in these examples. Small details vary; the numerical FP32 porting tests are a separate comparison.
- DiT q4 already changes composition in several cases: seaside camera perspective, portrait orientation, fox placement, abstract layout, and watch gears. These changes precede Gemma quantization. The overall subject and style generally remain recognizable.
- Adding Gemma q8/e8 usually preserves the existing DiT q4 composition closely. Differences remain visible, including the anime seed-42 example (the worst extra pixel-PSNR case); q8 is not pixel-identical.
- Adding Gemma q4/e4 produces larger layout and pose changes: the anime seed-0 image changes from a distant back view to a closer side view, the abstract seed-42 geometry changes, and portraits and still-life object positions vary. The images remain coherent at panel scale; no uniform, corrupt, or collapsed output was observed in this suite.
- Instruction failures can be inherited from the original model. The cat-under-the-table prompt often places the cat on the table, and typography has misspellings in multiple variants, including the upstream reference. Some q4 examples happen to satisfy a detail better, so pixel similarity must not be presented as an absolute image-quality ranking.

For retaining the current DiT q4 model's behavior while reducing deployment size, **Gemma q8/e8 is the preferred tested candidate**. It reduces weights from 5.906 GB to 3.456 GB, with warm latency essentially unchanged. Gemma q4/e4 is a 2.149 GB low-memory alternative with greater output variation. No production default was changed automatically.

All Gemma artifacts retain 256000 vocabulary rows. Linear and embedding matrices use the stated bits, affine quantization, group size 64; normalization parameters remain BF16. DiT q4 targets transformer-block Linear layers; its remaining parameters and decoder remain FP16.

## Panels

- [Seed 0, first five prompts](panels/quality-seed-0-rows-0.png)
- [Seed 0, last five prompts](panels/quality-seed-0-rows-5.png)
- [Seed 42, first five prompts](panels/quality-seed-42-rows-0.png)
- [Seed 42, last five prompts](panels/quality-seed-42-rows-5.png)
