# mlx-ports

Maintained by [Nick One-Drop](https://github.com/nick-onedrop).

MLX model ports for Apple Silicon. The first model is SANA-Sprint 0.6B, extracted from Floyd's existing Python implementation.

- **Original project:** [SANA](https://github.com/NVlabs/Sana)
- **Original model weights:** [SANA-Sprint 0.6B Diffusers checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/tree/aa76e7f4f4928f378716b6716a2130fba3caf5b1)

Local conversion, full-checkpoint numerical comparisons, and fixed-prompt quantization/performance evaluation are complete for the recorded M4 Pro setup. The runtime does not require PyTorch. The SANA-Sprint release is available on [Hugging Face](https://huggingface.co/Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit).

## Quick start

Requires Python 3.12+ and Apple Silicon with Metal. PyTorch is not required. Use the published, already converted model; no upstream download or conversion is needed. The first run downloads approximately **3.50 GB**, plus temporary/cache space. No Hugging Face login is required.

```bash
git clone https://github.com/nick-onedrop/mlx-ports.git
cd mlx-ports
uv sync --locked
```

Save the following as `example.py`:

```python
from pathlib import Path
from mlx_ports import load

pipe = load(
    "Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit",
    revision="v0.0.1",
    cache_dir=str(Path.home() / "mlx-ports-cache"),
    verify_checksums=True,
)
image = pipe.generate(
    "A red fox standing in snow beneath dark pine trees",
    num_inference_steps=2,
    seed=42,
)
image.save("output.png")
```

Run it from the project directory:

```bash
uv run python example.py
```

This creates a 1024x1024 image at guidance 4.5. Model files are cached in `~/mlx-ports-cache` and reused on subsequent runs. You can change `cache_dir` to another location with sufficient space.

If a download stops progressing, retry with `HF_HUB_DISABLE_XET=1 uv run python example.py`. See [offline use, CLI options and download troubleshooting](docs/hub_usage.md) for details.

## Measured precision comparison

See the [numerical and benchmark report](benchmarks/results/sana_sprint/evaluation-v1/summary.md) and [qualitative image review](benchmarks/results/sana_sprint/evaluation-v1/qualitative_review.md). The tested DiT q4 + full-vocabulary Gemma q8/e8 configuration uses about 3.46 GB of weights; its warm 1024px, 2-step generation median was 1.55 seconds on M4 Pro 48 GiB. These figures describe that test setup. Default model selection remains explicit.

## Developer workflows

To rebuild the model yourself, see [conversion and quantization](docs/conversion.md). That guide covers the original 7.70 GB checkpoint, component conversion, quantization and development-only local APIs. These steps are not required for the quick start.

## Validation and licensing

The model-specific layout is described in [docs/architecture.md](docs/architecture.md), and the fixed-input precision evaluation in [docs/evaluation.md](docs/evaluation.md). Scripts live under `scripts/sana_sprint/`, recipes under `recipes/sana_sprint/`, and small numerical results under `benchmarks/results/sana_sprint/`.

Validation results are recorded in the [evaluation report](benchmarks/results/sana_sprint/evaluation-v1/summary.md). Extraction provenance is recorded in [docs/extraction.md](docs/extraction.md).

Porting correctness, quantization quality, and generation quality are separate validation tasks. A smoke image is not a quality benchmark. Shared conditioning and noise are required for meaningful framework comparisons; matching integer seeds across different random number generators is insufficient.

The upstream repository includes Apache-2.0 licensing and additionally identifies Gemma Terms of Use and its Prohibited Use Policy. Project code uses Apache-2.0 with preserved source attribution. The weight bundle carries separate Apache/Gemma conditions; see the [component licensing review](licenses/model-license-review.md).

A clean non-editable installation passed pinned Hub download and checksum verification. Three online and three offline outputs matched the uploaded samples pixel for pixel; the offline process attempted zero network connections. See the [verification record](benchmarks/results/sana_sprint/hub_validation.json). These smoke checks do not rerun the numerical or performance benchmarks.
