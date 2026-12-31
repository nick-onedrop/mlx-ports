---
base_model: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers
pipeline_tag: text-to-image
license: other
license_name: apache-2.0-and-gemma
license_link: LICENSE
tags:
  - mlx
  - apple-silicon
  - sana-sprint
  - quantized
  - 4bit
  - gemma
---
# SANA-Sprint 0.6B MLX — DiT 4bit / Gemma 8bit

An MLX conversion of SANA-Sprint 0.6B for local image generation on Apple Silicon.
This MLX port is maintained by Nick One-Drop. It originated in Floyd, a macOS music visualizer developed by monore.

- **Original project:** [SANA](https://github.com/NVlabs/Sana)
- **Original model weights:** [SANA-Sprint 0.6B Diffusers checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/tree/aa76e7f4f4928f378716b6716a2130fba3caf5b1)

## Install and generate

__INSTALLATION__

```python
from mlx_ports import load

pipe = load(
    "__REPO_ID__",
    revision="0d3262554a055081b0ff288bc2a387642a8028b1",
    cache_dir="/path/to/model-cache",
    verify_checksums=True,
)
image = pipe.generate("A red fox standing in snow beneath dark pine trees", num_inference_steps=2, seed=42)
image.save("output.png")
```

Python 3.12+, Apple Silicon and Metal are required. PyTorch is not a runtime dependency.
The loader fetches this release's files only, pins the resolved Hub commit, and reuses the cache.
For offline use pass `local_files_only=True`, or supply a local release directory.
Set `HF_HOME` and `HF_XET_CACHE` before starting Python if temporary/cache storage also needs a particular volume.

The verified weight snapshot is `0d3262554a055081b0ff288bc2a387642a8028b1`, with source runtime `fcbdac12c24394608b80402180cd83ce78ce1612`. Both repositories were private during the original validation. They are now public and can be downloaded without login. The release download is about 3.50 GB plus temporary/cache space. To use the validated source, run `git checkout fcbdac12c24394608b80402180cd83ce78ce1612` and `uv sync --locked` in the source checkout before running the example.

A separate non-editable installation downloaded and checksum-verified all 30 release files. Three online outputs and three outputs from a separate offline process matched the uploaded examples pixel for pixel. The offline process had no saved token, blocked socket connections and made zero connection attempts. This is a loader/install smoke test; the performance and quantization measurements below were not rerun.

If Xet downloads stop progressing, retry with the documented [HF Hub environment variable](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubdisablexet) before starting Python:

```bash
HF_HUB_DISABLE_XET=1 uv run python your_script.py
```

The clean-cache verification completed with this HTTP fallback after an interrupted Xet attempt. This observation is specific to that validation environment. For offline execution, keep the same repository ID, revision and cache directory, pass `local_files_only=True` to `load()`, and start with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Sample images

Examples are generated using this package's MLX RNG, seed 42, 1024x1024, two steps and guidance 4.5. Prompts and settings are saved in examples/settings.json.

![Seaside](examples/seaside.png)
![Fox](examples/fox.png)
![Library](examples/library.png)

## Precision and files

| Component | Stored precision |
|---|---|
| DiT transformer-block Linear layers | 4bit affine, group size 64 |
| Other DiT tensors and DC-AE decoder | FP16 |
| Gemma Linear and embedding matrices | 8bit affine, group size 64 |
| Other Gemma tensors | BF16 |

The 0.6B parameter designation refers to the DiT; Gemma is an additional component. This is a custom mlx_ports runtime bundle, not a Diffusers or hosted Inference API integration.

The entire **256000-token vocabulary** and tokenizer are retained. No Floyd vocabulary pruning or product head is included. Total weight files: about **3.456 GB**, excluding tokenizer and metadata. Gemma is an encoder, not an independently exposed chat model. Only the DC-AE decoder is included; no image-to-image encoder is provided.

## Measured results

M4 Pro, 48 GiB unified memory; MLX 0.32.5, Python 3.12.11, Transformers 5.24.1.
1024x1024, 2 steps, guidance 4.5; two warmups and ten measured warm runs on the first fixed prompt:

- Warm median prompt-to-image: **1.553 seconds**; p95 **1.602 seconds**.
- MLX allocator warm peak: **6.102 GiB** (not process RSS or whole-system memory).
- Original Diffusers BF16 MPS pipeline warm median: **2.411 seconds**. It retains the full VAE, uses different precision, and is a comparison of actual pipelines rather than identical kernels.

Unquantized FP32 component validation passed 53 comparisons. Final CPU-reference image PSNR was 85.23 dB, with maximum pixel difference 1. The current-runtime FP32 pipeline's two real-prompt reference comparisons had maximum pixel difference 1. These establish porting correctness separately from quantization fidelity.

Ten fixed prompts x two shared initial/per-step noise sequences were used for quantization comparison. Adding Gemma q8/e8 to DiT q4 gives image PSNR mean/min **29.43/18.61 dB** relative to DiT q4 + Gemma BF16; conditioning cosine mean/min **0.999817/0.999796**. This is divergence, not a perceptual-quality or prompt-adherence score. See benchmarks.json and the upstream code repository's detailed reports.

## Reproducibility and limitations

Source: `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers`, revision `aa76e7f4f4928f378716b6716a2130fba3caf5b1`. Weights are converted locally without PyTorch; affine quantization runs on CPU. Available conversion records, file hashes, runtime source snapshot hashes and the packaging source commit are included. The original conversion Git history is private and is not distributed.

The [pinned upstream Model Card](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/blob/aa76e7f4f4928f378716b6716a2130fba3caf5b1/README.md) describes research-oriented intended uses and the inherited model limitations.

The runtime uses eager Gemma attention with softcapping and the default SANA prompt instruction. The initial token window is limited to 4096; generation handles one image at a time. The renderer requires positive dimensions divisible by 32. The recorded quality/latency suite uses 1024x1024 only; other sizes are not benchmarked here. Matching seeds across Torch and MLX does not reproduce noise sequences.

Quantization can change composition, faces, poses and typography. Fine text and spatial relations can be incorrect even in the upstream model. No safety classifier or content filter is added by this port. Do not use outputs as verified factual information. Training-data details, intended uses and inherited biases are described in the upstream model cards; this port did not retrain the models. Use is subject to the component licenses and Gemma restrictions below.

## Licenses and credits

This bundle has **mixed component terms**. DiT/DC-AE conversion files follow the upstream Apache-2.0 terms. Gemma and its tokenizer remain subject to the Gemma Terms of Use and Prohibited Use Policy. The code license does not replace those terms. See LICENSE, NOTICE, licenses/gemma/terms.md, licenses/gemma/prohibited-use.md, and MODIFICATIONS.md. Use/distribution of Gemma components is governed by the restrictions incorporated in LICENSE.

Credit: SANA-Sprint authors, NVIDIA, MIT Han Lab/DC-AE authors, Google/Gemma authors, Hugging Face Diffusers and Transformers contributors, Apple MLX contributors, and monore's Floyd implementation. No endorsement by upstream authors is implied.

monore: https://playmonore.com
