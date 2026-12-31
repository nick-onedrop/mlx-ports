# Architecture

Each model family owns its runtime, configuration, conversion, and command options under `src/mlx_ports/models/<family>/`.

- `src/mlx_ports/cli.py` dispatches to a model-specific CLI module. It does not import a model runtime for help output. Add a new family to `MODEL_COMMANDS`; each family registers its own commands and arguments.
- `models/sana_sprint/` owns the DiT, DC-AE decoder, SCM scheduler, full-vocabulary Gemma encoder, prompt preprocessing, pipeline, and conversion commands.
- `weights.py` performs strict SANA parameter key/shape checks for both conversion and loading. Runtime loaders do not import conversion commands.
- `scripts/sana_sprint/` contains SANA-specific acquisition and evaluation workflows. Other model families should have sibling directories.
- `recipes/sana_sprint/` stores reproducible evaluation settings in JSON. No implicit model downloads are part of evaluation.
- `benchmarks/prompts/` stores fixed input suites; `benchmarks/results/sana_sprint/` stores small numerical reports and logs. Large reference tensors, images, converted weights, and caches remain under the user-selected external root.

No common model superclass or general pipeline abstraction is introduced yet. Shared code will be extracted when another model demonstrates a real need. Image generation arguments and PIL outputs belong to SANA's model-specific interface, not every future model.

Gemma quantized artifacts retain config.json, gemma.json, model.safetensors, and the complete tokenizer. Every embedding row remains present. Linear and embedding quantization bits are explicit, and the loader rebuilds the quantized module structure before strictly loading weights.

## Release loading

`mlx_ports/loader.py` reads a small, versioned `mlx_ports_model.json`, validates a supported model type/layout and safe relative file names, resolves Hub branch names to one immutable cache snapshot, and retrieves only listed files. It constructs known local pipeline classes rather than importing classes specified by remote code. Local paths never fall back to Hub requests. New families require explicit format/dispatch support.

`scripts/sana_sprint/prepare_release.py` stages small metadata and links original weights, producing a separate private upload plan. The uploader is dry-run by default, verifies hashes on explicit upload, and enforces private visibility. A new cached download and clean inference test remain required after upload.
