# Extraction provenance

Source project: `${FLOYD_ROOT}`. Source files were read only.

SHA-256 at extraction:

- `sana_mac/dit_mlx.py`: `92088ce0dba3baf2eda2c99d7365b9b2da9bd38b6d5a1851d94a35f058a4c953`
- `sana_mac/dcae_mlx.py`: `dc76a482dd9080fdd865b13135b379547cdc50d5850f417a498b36e076a38b6a`
- `sana_mac/scheduler.py`: `9392f742233548b7bd2b5614ed041f5ce752fffd24e68b83e6dbe893a461e1f1`
- `viz_mac/gemma_mlx.py`: `abf567747390bfc84c4893eefb8cb0ed26d48d4161e88e4781744e584696a0fd`

DiT and scheduler were initially copied unchanged. Subsequent cleanup applies formatting/import organization and strict zip-length checks; model equations are preserved. DC-AE uses a package-relative DiT import. Gemma includes only config and neural-network classes, with unused imports removed; product loaders and compressed vocabulary processing were excluded.

Component licensing and inspected distribution notices are recorded in [the licensing review](../licenses/model-license-review.md). These extraction hashes record code provenance; they do not independently establish ownership or change any component's license.

Additional extracted/derived implementation:
- `convert.py`: reuses Floyd weight tensor mappings and key/shape validation; CLI is local-only with an explicit output, pinned manifest metadata, and output hashes.
- `renderer.py`: reuses Floyd's sampling/noise convention with strict loading and input validation.
- `text_encoder.py`: full-vocabulary loader added; product-specific token windows and compressed vocabulary code excluded.
- `prompt.py`: default instruction and preprocessing semantics derived from installed Diffusers SANA-Sprint pipeline (Apache-2.0); six offline tokenizer/mask comparisons pass.
- Gemma eager and legacy non-softcapped SDPA operations were compared against tiny Transformers models; max absolute errors were 1.0728836059570312e-06 and 9.5367431640625e-07 respectively.

Prompt reference source SHA-256 (installed Diffusers pipeline_sana_sprint.py): `b2386783bc5c46aa04f3fa086c1f4df5452d31de1c082c8cf09682c85a0aec08`.
