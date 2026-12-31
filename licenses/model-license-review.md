# Release licensing review — 2026-12-31

## Component mapping

| Material | Immediate source | Distribution terms |
|---|---|---|
| DiT q4 and DC-AE decoder FP16 | Pinned SANA-Sprint diffusers checkpoint | Upstream Apache-2.0 LICENSE, preserved notices and modification descriptions |
| Gemma q8/e8 and complete tokenizer | Same pinned checkpoint text_encoder/ and tokenizer/ | Gemma Terms of Use and Prohibited Use Policy; do not describe these as Apache-only |
| MLX adaptation and tools | Floyd extraction, with Diffusers/Transformers reference implementations | Apache-2.0 for project code; preserve third-party attribution |

Pinned checkpoint: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers at aa76e7f4f4928f378716b6716a2130fba3caf5b1. Its README explicitly adds Gemma conditions. It identifies Gemma-2-2B-IT lineage and DC-AE; this review does not assert independently downloaded Google/MIT checkpoint identity.

Sources:
- https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/blob/aa76e7f4f4928f378716b6716a2130fba3caf5b1/README.md
- https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/blob/aa76e7f4f4928f378716b6716a2130fba3caf5b1/LICENSE
- https://github.com/mit-han-lab/efficientvit/blob/master/LICENSE
- https://gemma.ai/resources/terms/
- https://gemma.ai/resources/prohibited-use/

Gemma's April 1, 2026 terms explicitly cover Gemma 2 in their appendix and permit distribution subject to section 3.1. Packaging must supply the agreement and policy, bind recipients to section 3.2 restrictions, preserve the required Notice, and identify changed files. The root model LICENSE applies these terms to Gemma and the tokenizer rather than relicensing them under the code license. Sidecar notices identify each modified binary.

Full legal documents are saved with retrieval URLs and SHA-256 in licenses/sources.json. Files are included as required distribution notices, not model weights. Code copyright notices were inspected in the existing Diffusers/Transformers installation and preserved in NOTICE and adaptation headers.

## Inspected release and provenance

Private bundle: `Nick-OneDrop/Sana-Sprint-0.6B-MLX-DiT4bit-Gemma8bit`, revision `0d3262554a055081b0ff288bc2a387642a8028b1`. Its manifest and installed runtime source hashes were verified during the [clean-cache test](../benchmarks/results/sana_sprint/hub_validation.json). That test establishes file/runtime identity, not legal ownership.

On 2026-12-31, the local upstream README, LICENSE and Gemma config were matched to the pinned Hub revision's file sizes and Git blob identities. SHA-256 values:

| Upstream file | SHA-256 |
|---|---|
| README.md | `1ad49511541957f0f70c7d0f863ae5b4a30d1465ee8f782dcfd3b61d0f065c0e` |
| LICENSE | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| text_encoder/config.json | `733f241a6692770dfba10383e2c5a56a4f88b320732d9ee8fa16118737eca84d` |

The upstream LICENSE is byte-identical to the Apache-2.0 text in the source repository. The upstream README adds Gemma conditions and describes research-oriented intended uses; those descriptions are retained separately from the licensing labels. The Gemma config identifies a 256000-entry Gemma 2 vocabulary.

The included Gemma agreement and policy were rechecked byte for byte against their official URLs on 2026-12-31; their recorded SHA-256 values in sources.json still match. The inspected bundle includes the composite root LICENSE, Apache text, both Gemma documents, root NOTICE, the required text_encoder/Notice, MODIFICATIONS.md and all three binary modification sidecars. The Model Card uses `license: other` for the mixed bundle. Source adaptation headers and NOTICE preserve third-party attribution.

## Scope

This review checks source evidence and distribution artifacts. It does not establish rights to the extracted Floyd code or replace the component agreements. The maintainer must confirm authority to distribute the original adaptations and acceptance of the applicable terms before public release. Gemma components remain governed by their agreement, not the source code's Apache-2.0 license.
