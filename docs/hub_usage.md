# Installing and using the verified Hub snapshot

Python 3.12+, Apple Silicon and Metal are required. PyTorch is not a runtime dependency. The source and model repositories are public; cloning and model downloads do not require login.

## Validated revisions

| Material | Revision |
|---|---|
| Source: `https://github.com/nick-onedrop/mlx-ports.git` | `fcbdac12c24394608b80402180cd83ce78ce1612` |
| Model: `Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit` | `0d3262554a055081b0ff288bc2a387642a8028b1` |

Use the exact `Nick-OneDrop` spelling for the Hugging Face namespace. The lowercase namespace was rejected during repository creation; GitHub uses the separate `nick-onedrop` spelling shown above.

## Install

```bash
git clone https://github.com/nick-onedrop/mlx-ports.git
cd mlx-ports
git checkout fcbdac12c24394608b80402180cd83ce78ce1612
uv sync --locked
```

The clean validation installed an export of this exact source commit using `uv sync --locked --no-editable` in a separate environment. It did not test an unauthenticated GitHub clone while the source repository was private.

No Hugging Face token is required for this public model. If you also use private models, you can authenticate locally:

```bash
.venv/bin/hf auth login
.venv/bin/hf auth whoami
```

Choose a cache location with room for approximately 3.50 GB of release files plus temporary/cache space. Reuse that directory on subsequent runs. Set `HF_HOME` and `HF_XET_CACHE` before Python startup (and before login if used) if authentication data and auxiliary caches also need a chosen location. A `cache_dir` argument controls the model snapshot cache, not every auxiliary cache.

## Generate

Save this as `generate.py` and replace the cache placeholder with your chosen directory:

```python
from mlx_ports import load

pipe = load(
    "Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit",
    revision="0d3262554a055081b0ff288bc2a387642a8028b1",
    cache_dir="/path/to/model-cache",
    verify_checksums=True,
)
image = pipe.generate(
    "A red fox standing in snow beneath dark pine trees",
    width=1024,
    height=1024,
    num_inference_steps=2,
    guidance_scale=4.5,
    seed=42,
)
image.save("output.png")
```

```bash
uv run python generate.py
```

The CLI accepts the same repository ID, `--revision` and `--cache-dir`; use `uv run mlx-ports generate --help` for its options. Python's `verify_checksums=True` verifies the entire manifest before loading.

## HTTP fallback

If Xet downloads stop progressing, retry in a new process:

```bash
HF_HUB_DISABLE_XET=1 uv run python generate.py
```

This is the official [HF Hub switch for disabling Xet](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubdisablexet). Set it before importing the Hub library. The clean-cache validation completed with HTTP after interrupting an Xet attempt that showed no visible progress; it does not establish a general Xet failure or a transfer-speed comparison.

## Offline use

After the complete download, add `local_files_only=True` to the same `load()` call, keeping the repository ID, revision and cache directory unchanged. Then run:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python generate.py
```

No login is needed to use a complete local cache offline. Missing files must be downloaded while online first.

## Reproduced checks

The [verification record](../benchmarks/results/sana_sprint/hub_validation.json) records the tested revisions and package versions. All 30 release files passed checksum verification. Three online outputs and three outputs in a separate offline process matched the uploaded example pixels exactly at seed 42, 1024x1024, two steps and guidance 4.5. The offline process had no saved token, blocked socket connections and attempted zero connections. Ten unit tests passed in the independent installation, and its installed runtime source hashes matched the release provenance.

These are installation, integrity and inference smoke checks. Numerical comparisons and performance measurements remain the separate [historical evaluation](../benchmarks/results/sana_sprint/evaluation-v1/summary.md). Generated output remains subject to the model limitations and component terms described in the Model Card and [licensing review](../licenses/model-license-review.md).

For rebuilding or quantizing original checkpoints, see [conversion and quantization](conversion.md). That workflow is optional for inference.
