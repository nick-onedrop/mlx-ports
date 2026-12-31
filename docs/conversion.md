# Conversion and quantization

This developer workflow is optional. To generate images with the published model, follow the [README quick start](../README.md); no upstream download or conversion is needed.

The commands below rebuild artifacts from the original checkpoint. Allow room for the approximately 7.70 GB source download **and additional converted outputs**. Reuse existing source files rather than downloading them again. Choose explicit storage directories before running these commands.

## Download and convert original weights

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

## Local development API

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

## Development CLI

```bash
uv run mlx-ports generate \
  --model /path/to/sana-sprint-0.6b/mlx-fp16-dit-q4 \
  --text-encoder /path/to/sana-sprint-0.6b/upstream \
  --prompt "A quiet seaside town at sunset" \
  --seed 42 --steps 2 \
  --output /path/to/sana-sprint-0.6b/outputs/example.png
```
