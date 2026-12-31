# mlx-ports

Maintained by [Nick One-Drop](https://github.com/nick-onedrop).

MLX model ports for Apple Silicon. The first model is SANA-Sprint 0.6B, extracted from Floyd's existing Python implementation.

- **Original project:** [SANA](https://github.com/NVlabs/Sana)
- **Original model weights:** [SANA-Sprint 0.6B Diffusers checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/tree/aa76e7f4f4928f378716b6716a2130fba3caf5b1)

Local conversion, full-checkpoint numerical comparisons, and fixed-prompt quantization/performance evaluation are complete for the recorded M4 Pro setup. The runtime does not require PyTorch. The SANA-Sprint release is available on [Hugging Face](https://huggingface.co/Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit).

## Local setup

Python 3.12+ and Apple Silicon with Metal are required. Package dependencies are listed in `pyproject.toml` and pinned in `uv.lock`. A clean project environment has generated a 1024×1024 image without PyTorch or Floyd imports.

```bash
uv sync --locked
```

Model weights are kept outside this repository. The development source revision is `aa76e7f4f4928f378716b6716a2130fba3caf5b1` of `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers`.

The local downloader requires an explicit storage root. It downloads approximately 7.70 GB, including the complete Gemma 2 vocabulary and tokenizer. Run only after selecting a volume with sufficient space.

```bash
uv run python scripts/sana_sprint/download_upstream.py --root /path/to/sana-sprint-0.6b
uv run python scripts/sana_sprint/verify_upstream.py --root /path/to/sana-sprint-0.6b
```

Convert the DiT and DC-AE decoder without PyTorch. This creates a new output directory and refuses to overwrite nonempty outputs:

```bash
uv run python -m mlx_ports.models.sana_sprint.convert \
  --source /path/to/sana-sprint-0.6b/upstream \
  --output /path/to/sana-sprint-0.6b/mlx-fp16-dit-q4 \
  --bits 4
```

The DiT 4bit setting applies to Linear layers inside transformer blocks. Other DiT tensors and the DC-AE decoder remain FP16. Gemma supports original BF16 or preconverted 8bit/4bit Linear and embedding weights; all 256,000 vocabulary entries are retained.

```bash
uv run python -m mlx_ports.models.sana_sprint.convert_gemma \
  --source /path/to/sana-sprint-0.6b/upstream \
  --output /path/to/sana-sprint-0.6b/gemma-q8-e8 \
  --bits 8 --embed-bits 8 --group-size 64
```

Use `--bits 4 --embed-bits 4` with a separate output directory for q4. Pass that artifact directory as `text_encoder_directory` or CLI `--text-encoder`.

## Initial Python interface

```python
from mlx_ports.models.sana_sprint.pipeline import SanaPipeline

pipe = SanaPipeline(
    "/path/to/sana-sprint-0.6b/mlx-fp16-dit-q4",
    text_encoder_directory="/path/to/sana-sprint-0.6b/upstream",
)
image = pipe.generate(
    "A quiet seaside town at sunset",
    width=1024,
    height=1024,
    num_inference_steps=2,
    seed=42,
)
image.save("output.png")
```

This interface accepts local directories and generates one image at a time. It never downloads model files implicitly. Gemma uses eager attention with softcapping by default. The legacy Floyd SDPA behavior can be selected explicitly through `attention_impl="sdpa"`; results can differ between attention modes.

Prompt preprocessing follows the installed Diffusers SANA-Sprint implementation with `clean_caption=False`, including its default instruction. Padding tokens are removed from the selected conditioning before DiT cross attention. The initial token window is limited to 4096 tokens.

## Local CLI

```bash
uv run mlx-ports generate \
  --model /path/to/sana-sprint-0.6b/mlx-fp16-dit-q4 \
  --text-encoder /path/to/sana-sprint-0.6b/upstream \
  --prompt "A quiet seaside town at sunset" \
  --seed 42 --steps 2 \
  --output /path/to/sana-sprint-0.6b/outputs/example.png
```

## Validation and licensing

The model-specific layout is described in [docs/architecture.md](docs/architecture.md), and the fixed-input precision evaluation in [docs/evaluation.md](docs/evaluation.md). Scripts live under `scripts/sana_sprint/`, recipes under `recipes/sana_sprint/`, and small numerical results under `benchmarks/results/sana_sprint/`.

Validation results are recorded in the [evaluation report](benchmarks/results/sana_sprint/evaluation-v1/summary.md). Extraction provenance is recorded in [docs/extraction.md](docs/extraction.md).

Porting correctness, quantization quality, and generation quality are separate validation tasks. A smoke image is not a quality benchmark. Shared conditioning and noise are required for meaningful framework comparisons; matching integer seeds across different random number generators is insufficient.

The upstream repository includes Apache-2.0 licensing and additionally identifies Gemma Terms of Use and its Prohibited Use Policy. Project code uses Apache-2.0 with preserved source attribution. The weight bundle carries separate Apache/Gemma conditions; see the [component licensing review](licenses/model-license-review.md).

## Measured precision comparison

See the [numerical and benchmark report](benchmarks/results/sana_sprint/evaluation-v1/summary.md) and [qualitative image review](benchmarks/results/sana_sprint/evaluation-v1/qualitative_review.md). The tested DiT q4 + full-vocabulary Gemma q8/e8 configuration uses about 3.46 GB of weights; its warm 1024px, 2-step generation median was 1.55 seconds on M4 Pro 48 GiB. These figures describe that test setup. Default model selection remains explicit.

## Hub release loader

Use a local release directory or the verified Hub snapshot:

```python
from mlx_ports import load

pipe = load(
    "Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit",
    revision="0d3262554a055081b0ff288bc2a387642a8028b1",
    cache_dir="/path/to/model-cache",
    verify_checksums=True,
)
image = pipe.generate("A quiet seaside town at sunset", seed=42)
```

The download is about 3.50 GB plus temporary/cache space. Public downloads do not require login. Model weights are selected from that release's manifest only; the resolved Hub commit is pinned for the entire download. `verify_checksums=True` reads and verifies every file before loading. To use a local release, pass its directory instead of the repository ID.

The CLI accepts the release directory/repository ID as `--model`, without `--text-encoder`. That option remains available for separate development artifacts. A clean non-editable installation of source commit `fcbdac12c24394608b80402180cd83ce78ce1612` passed pinned Hub download and checksum verification. Three online and three offline images matched the uploaded samples pixel for pixel; the offline process attempted no network connections. This smoke test does not rerun the numerical or performance benchmarks. See [installation, offline use and HTTP download fallback](docs/hub_usage.md) and the [verification record](benchmarks/results/sana_sprint/hub_validation.json).

Project code is Apache-2.0 (LICENSE and NOTICE). Weight licenses are component-specific; the Gemma agreement and policy are included separately in release packages. See [licensing review](licenses/model-license-review.md).
